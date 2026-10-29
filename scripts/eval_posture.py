# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a locomotion policy over a grid of fixed (h, pitch) postures.

For every reachable posture of the grid it runs ``--repeats`` robots standing still, walking
forward (vx = 0.5 m/s) and turning in place (wz = 0.8 rad/s), scaled by the posture slack as in
training. The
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
parser.add_argument("--turn_rate", type=float, default=0.8)
parser.add_argument("--no_disturbances", action="store_true", help="Disable pushes and head forces.")
parser.add_argument("--trace_out", type=str, default=None, help="Save per-step h, pitch, roll and base force.")
parser.add_argument("--out", type=str, default=None, help="Defaults to <checkpoint dir>/eval_posture.json")
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
# the task config resolver runs Hydra, which parses sys.argv again: pass it only the overrides
# (e.g. ``physics=ovphysx``)
sys.argv = sys.argv[:1] + hydra_args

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


MODES = ["stand", "walk", "turn"]


def build_grid(cmd_cfg) -> torch.Tensor:
    """Rows of (vx, vy, wz, h, pitch) for every reachable grid posture, standing and walking."""
    hs = torch.arange(0.14, 0.381, 0.02)
    pitches = torch.deg2rad(torch.arange(-40.0, 40.1, 5.0))
    h, p = torch.meshgrid(hs, pitches, indexing="ij")
    h, p = h.flatten(), p.flatten()
    slack = posture_slack(h, p, cmd_cfg.limits)
    h, p, slack = h[slack >= 0], p[slack >= 0], slack[slack >= 0]
    scale = (slack / cmd_cfg.full_speed_slack).clamp(0.0, 1.0)
    zero = torch.zeros_like(h)
    yaw = args_cli.turn_rate * (cmd_cfg.min_yaw_scale + (1.0 - cmd_cfg.min_yaw_scale) * scale)
    rows = [
        torch.stack([zero, zero, zero, h, p], dim=1),  # stand
        torch.stack([args_cli.forward_speed * scale, zero, zero, h, p], dim=1),  # walk forward
        torch.stack([zero, zero, yaw, h, p], dim=1),  # turn in place
    ]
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
    if args_cli.no_disturbances:
        for name in ("push_robot", "head_push_resistance"):
            if hasattr(env_cfg.events, name):
                setattr(env_cfg.events, name, None)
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
        print(f"[EVAL] joint order: {robot.joint_names}")
        target = grid.to(base.device)
        n, steps = target.shape[0], int(args_cli.duration / base.step_dt)
        fell = torch.zeros(n, dtype=torch.bool, device=base.device)
        fall_time = torch.full((n,), -1.0, device=base.device)
        # state one step before each fall (the env resets inside step())
        contacts = base.scene["contact_forces"]
        foot_mask = torch.tensor(["foot" in b for b in contacts.body_names], device=base.device)
        prev_gravity = robot.data.projected_gravity_b.torch.clone()
        prev_touch = torch.zeros(n, len(contacts.body_names), dtype=torch.bool, device=base.device)
        fall_info = {}
        trace = torch.zeros(steps, n, 4, device=base.device)  # h, pitch, roll, base contact force
        err = {k: torch.zeros(n, device=base.device) for k in ["vx", "wz", "h", "pitch"]}
        bias = {k: torch.zeros(n, device=base.device) for k in ["vx", "wz", "h", "pitch"]}
        count = 0

        term.command_b[:] = target
        obs = env.get_observations()
        with torch.inference_mode():
            for step in range(steps):
                obs, _, dones, _ = env.step(policy(obs))
                new_fall = base.termination_manager.terminated & ~fell
                fall_time[new_fall] = (step + 1) * base.step_dt
                for i in new_fall.nonzero().flatten().tolist():
                    g = prev_gravity[i]
                    fall_info[i] = {
                        "roll_deg": round(float(torch.rad2deg(torch.asin(-g[1].clamp(-1, 1)))), 1),
                        "pitch_deg": round(float(torch.rad2deg(torch.asin(g[0].clamp(-1, 1)))), 1),
                        "touching": [b for b, t in zip(contacts.body_names, prev_touch[i] & ~foot_mask) if t],
                    }
                fell |= new_fall
                term.command_b[:] = target
                prev_gravity = robot.data.projected_gravity_b.torch.clone()
                prev_touch = contacts.data.net_forces_w.torch.norm(dim=-1) > 1.0
                g = robot.data.projected_gravity_b.torch
                trace[step, :, 0] = robot.data.root_pos_w.torch[:, 2]
                trace[step, :, 1] = torch.asin(g[:, 0].clamp(-1, 1))
                trace[step, :, 2] = torch.asin(-g[:, 1].clamp(-1, 1))
                trace[step, :, 3] = contacts.data.net_forces_w.torch[:, contacts.body_names.index("base")].norm(dim=-1)
                if step >= steps // 2:
                    e = {
                        "vx": robot.data.root_lin_vel_b.torch[:, 0] - target[:, 0],
                        "wz": robot.data.root_ang_vel_b.torch[:, 2] - target[:, 2],
                        "h": robot.data.root_pos_w.torch[:, 2] - target[:, 3],
                        "pitch": base_pitch(robot) - target[:, 4],
                    }
                    for k in e:
                        err[k] += e[k].abs()
                        bias[k] += e[k]
                    count += 1

        rows = []
        for i in range(0, n, args_cli.repeats):
            sl = slice(i, i + args_cli.repeats)
            ok = ~fell[sl]
            row = {
                "mode": MODES[3 * i // n],
                "vx_cmd": float(target[i, 0]),
                "h_cmd": float(target[i, 3]),
                "pitch_cmd": float(target[i, 4]),
                "fall_rate": float(fell[sl].float().mean()),
                "fall_times": [round(float(t), 2) for t in fall_time[sl][fell[sl]]],
                "falls": [fall_info[j] for j in range(i, i + args_cli.repeats) if j in fall_info],
            }
            for k, v in err.items():
                row[f"err_{k}"] = float((v[sl][ok] / count).mean()) if ok.any() else None
                row[f"bias_{k}"] = float((bias[k][sl][ok] / count).mean()) if ok.any() else None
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

        for mode in MODES:
            print(f"[EVAL] {mode:5s} all       : {summary(lambda r, m=mode: r['mode'] == m)}")
            print(f"[EVAL] {mode:5s} nose-down : {summary(lambda r, m=mode: r['mode'] == m and r['pitch_cmd'] > 0.08)}")
        if args_cli.trace_out:
            torch.save({"trace": trace.cpu(), "fall_time": fall_time.cpu(), "target": target.cpu(), "dt": base.step_dt}, args_cli.trace_out)
        times = fall_time[fell]
        print(f"[EVAL] falls: {len(times)} of {n} robots, {int((times < 2.0).sum())} within the first 2 s")
        print(f"[EVAL] saved {out}")
        env.close()


if __name__ == "__main__":
    main()
