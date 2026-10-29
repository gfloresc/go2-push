# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a locomotion policy over a grid of fixed (h, pitch) postures.

For every reachable posture of the grid it runs ``--repeats`` robots standing still and the
same number walking forward (vx = 0.5 m/s, scaled by the posture slack as in training). The
command is held fixed for ``--duration`` seconds; tracking errors are averaged over the second
half, and any non-timeout termination counts as a fall.

.. code-block:: bash

    uv run --extra rsl-rl python scripts/eval_posture.py --checkpoint logs/rsl_rl/go2_loco_flat/<run>/model_1499.pt
"""

import argparse
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate posture tracking over a grid.")
parser.add_argument("--task", type=str, default="Go2Push-Loco-Flat-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--repeats", type=int, default=8)
parser.add_argument("--duration", type=float, default=10.0)
parser.add_argument("--forward_speed", type=float, default=0.5)
parser.add_argument("--out", type=str, default=None, help="Defaults to <checkpoint dir>/eval_posture.json")
add_launcher_args(parser)
args_cli = parser.parse_args()
# the task config resolver runs Hydra, which parses sys.argv again
sys.argv = sys.argv[:1]

import gymnasium as gym
import torch

import go2_push.tasks  # noqa: F401
from go2_push.tasks.locomotion.mdp import base_pitch, posture_slack
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config


def build_grid(cmd_cfg) -> torch.Tensor:
    """Rows of (vx, vy, wz, h, pitch) for every reachable grid posture, standing and walking."""
    hs = torch.arange(0.14, 0.381, 0.02)
    pitches = torch.deg2rad(torch.arange(-40.0, 40.1, 5.0))
    h, p = torch.meshgrid(hs, pitches, indexing="ij")
    h, p = h.flatten(), p.flatten()
    slack = posture_slack(h, p, cmd_cfg.limits)
    h, p, slack = h[slack >= 0], p[slack >= 0], slack[slack >= 0]
    scale = (slack / cmd_cfg.full_speed_slack).clamp(0.0, 1.0)
    rows = []
    for vx in (torch.zeros_like(h), args_cli.forward_speed * scale):
        rows.append(torch.stack([vx, torch.zeros_like(h), torch.zeros_like(h), h, p], dim=1))
    return torch.cat(rows).repeat_interleave(args_cli.repeats, dim=0)


def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    cmd_cfg = env_cfg.commands.base_velocity
    grid = build_grid(cmd_cfg)
    env_cfg.scene.num_envs = grid.shape[0]
    # hold the commands fixed for the whole evaluation
    cmd_cfg.resampling_time_range = (1.0e6, 1.0e6)
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.rel_nominal_posture_envs = 0.0
    cmd_cfg.debug_vis = False
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        base = env.unwrapped
        term = base.command_manager.get_term("base_velocity")
        robot = base.scene["robot"]
        target = grid.to(base.device)
        n, steps = target.shape[0], int(args_cli.duration / base.step_dt)
        fell = torch.zeros(n, dtype=torch.bool, device=base.device)
        fall_time = torch.full((n,), -1.0, device=base.device)
        err = {k: torch.zeros(n, device=base.device) for k in ["vx", "wz", "h", "pitch"]}
        count = 0

        term.command_b[:] = target
        obs = env.get_observations()
        with torch.inference_mode():
            for step in range(steps):
                obs, _, dones, _ = env.step(policy(obs))
                new_fall = base.termination_manager.terminated & ~fell
                fall_time[new_fall] = (step + 1) * base.step_dt
                fell |= new_fall
                term.command_b[:] = target
                if step >= steps // 2:
                    err["vx"] += (robot.data.root_lin_vel_b.torch[:, 0] - target[:, 0]).abs()
                    err["wz"] += (robot.data.root_ang_vel_b.torch[:, 2] - target[:, 2]).abs()
                    err["h"] += (robot.data.root_pos_w.torch[:, 2] - target[:, 3]).abs()
                    err["pitch"] += (base_pitch(robot) - target[:, 4]).abs()
                    count += 1

        rows = []
        for i in range(0, n, args_cli.repeats):
            sl = slice(i, i + args_cli.repeats)
            ok = ~fell[sl]
            row = {
                "mode": "walk" if i >= n // 2 else "stand",
                "vx_cmd": float(target[i, 0]),
                "h_cmd": float(target[i, 3]),
                "pitch_cmd": float(target[i, 4]),
                "fall_rate": float(fell[sl].float().mean()),
                "fall_times": [round(float(t), 2) for t in fall_time[sl][fell[sl]]],
            }
            for k, v in err.items():
                row[f"err_{k}"] = float((v[sl][ok] / count).mean()) if ok.any() else None
            rows.append(row)
        out = args_cli.out or os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "eval_posture.json")
        with open(out, "w") as f:
            json.dump({"checkpoint": args_cli.checkpoint, "rows": rows}, f, indent=1)

        def summary(sel):
            sel = [r for r in rows if sel(r)]
            mean = lambda k: sum(r[k] for r in sel if r[k] is not None) / max(1, sum(r[k] is not None for r in sel))
            return (
                f"{len(sel)} postures | falls {100 * sum(r['fall_rate'] for r in sel) / len(sel):.1f}% | "
                f"|e_h| {100 * mean('err_h'):.1f} cm | |e_pitch| {torch.rad2deg(torch.tensor(mean('err_pitch'))):.1f} deg | "
                f"|e_vx| {mean('err_vx'):.3f} m/s | |e_wz| {mean('err_wz'):.3f} rad/s"
            )

        print(f"[EVAL] standing: {summary(lambda r: r['mode'] == 'stand')}")
        print(f"[EVAL] walking : {summary(lambda r: r['mode'] == 'walk')}")
        times = fall_time[fell]
        print(f"[EVAL] falls: {len(times)} of {n} robots, {int((times < 2.0).sum())} within the first 2 s")
        print(f"[EVAL] saved {out}")
        env.close()


if __name__ == "__main__":
    main()
