# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""What happens after the box reaches the goal: does it stay there once the robot stops and leaves?

Training ends the episode at the first frame inside the tolerance, so this was never seen. Here the success
termination is disabled, and from that frame on a scripted sequence (``push_finish.py``) replaces the policy.
Half of the size repetitions use each sequence, so both see the same boxes.

.. code-block:: bash

    uv run --extra rsl-rl python scripts/eval_push_finish.py --task Go2Push-PushWide-Flat-v0 --checkpoint <run>/model.pt
"""

import argparse
import json
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate the end of a push: stop, back off, stand up.")
parser.add_argument("--task", type=str, default="Go2Push-PushWide-Flat-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=960)
parser.add_argument("--yaw_threshold_deg", type=float, default=8.0)
parser.add_argument("--pos_threshold", type=float, default=0.10)
parser.add_argument("--back_speed", type=float, default=0.2)
parser.add_argument("--back_s", type=float, default=2.0)
parser.add_argument("--out", type=str, default=None)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = sys.argv[:1] + hydra_args

import gymnasium as gym
import torch

import go2_push.tasks  # noqa: F401
from go2_push.tasks.push.mdp import box_goal_distance, box_push_force, box_yaw_error
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config
import push_finish

push_finish.BACK_SPEED, push_finish.BACK_S = args_cli.back_speed, args_cli.back_s
push_finish.FINISH_S = push_finish.BRAKE_S + args_cli.back_s + push_finish.SETTLE_S
from push_finish import BRAKE_S, FINISH_S, MODES, finish_commands  # noqa: E402


def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.curriculum = None
    ev = env_cfg.events.reset_box_and_goal.params
    ev["goal_distance"], ev["rel_out_of_view"], ev["goal_yaw_offset"] = (0.8, 3.0), 0.2, (-math.pi, math.pi)
    # the policy has until the usual time limit; the extra time is only for the finish
    push_s = env_cfg.episode_length_s
    env_cfg.episode_length_s = push_s + FINISH_S + 1.0
    env_cfg.terminations.success.params.update(pos_threshold=-1.0, yaw_threshold=math.radians(args_cli.yaw_threshold_deg))
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base = env.unwrapped
        n, dev, dt = base.num_envs, base.device, base.step_dt
        robot, box = base.scene["robot"], base.scene["box"]
        term = base.termination_manager
        act = base.action_manager.get_term("joint_pos")
        sizes = base.command_manager.get_term("box_goal").box_size
        mass = box.data.body_mass.torch.reshape(n, -1)[:, 0].clone()
        mode = (torch.arange(n, device=dev) // len(set(map(tuple, sizes.tolist())))) % len(MODES)

        def box_xy():
            return box.data.root_pos_w.torch[:, :2].clone()

        def robot_xy():
            return robot.data.root_pos_w.torch[:, :2].clone()

        reached, gone = torch.zeros(n, dtype=torch.bool, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        finished = torch.zeros(n, dtype=torch.bool, device=dev)
        fell, tipped = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        t_reach, posture = torch.zeros(n, device=dev), torch.zeros(n, 2, device=dev)
        box0, robot0, speed0, vcmd0 = torch.zeros(n, 2, device=dev), torch.zeros(n, 2, device=dev), torch.zeros(n, device=dev), torch.zeros(n, device=dev)
        heading0, coast = torch.zeros(n, 2, device=dev), torch.full((n,), float("nan"), device=dev)
        moved_brake, end_dist, end_yaw, moved, retreat = (torch.full((n,), float("nan"), device=dev) for _ in range(5))
        contact_end = torch.zeros(n, device=dev)

        obs = env.get_observations()
        with torch.inference_mode():
            for step in range(int(base.max_episode_length)):
                now = step * dt
                actions = policy(obs)
                if reached.any():
                    cmd = finish_commands(now - t_reach, posture, mode)
                    actions[reached] = act.commands_to_actions(cmd)[reached]
                obs, _, dones, _ = env.step(actions)
                now = (step + 1) * dt
                ended = dones.bool()

                # a reset before the finish is over: failure after the goal, or the policy never got there
                bad_end = ended & ~gone & ~finished
                f = term.get_term("bad_orientation") | term.get_term("base_too_low")
                fell[bad_end & reached & f] = 1.0
                tipped[bad_end & reached & term.get_term("box_tipped")] = 1.0
                gone |= bad_end

                dist, yaw_err = box_goal_distance(base), box_yaw_error(base).abs()
                new = ~reached & ~gone & ~finished & (dist < args_cli.pos_threshold) & (yaw_err < math.radians(args_cli.yaw_threshold_deg)) & (now <= push_s)
                if new.any():
                    reached |= new
                    t_reach[new] = now
                    posture[new] = act.processed_actions[new, 3:]
                    box0[new], robot0[new] = box_xy()[new], robot_xy()[new]
                    yaw = robot.data.heading_w.torch[new]
                    heading0[new] = torch.stack((yaw.cos(), yaw.sin()), dim=1)
                    speed0[new] = box.data.root_lin_vel_w.torch[new, :2].norm(dim=1)
                    vcmd0[new] = act.processed_actions[new, 0]

                live = reached & ~gone & ~finished
                at_brake = live & (now - t_reach >= BRAKE_S) & moved_brake.isnan()
                moved_brake[at_brake] = (box_xy() - box0).norm(dim=1)[at_brake]
                coast[at_brake] = ((robot_xy() - robot0) * heading0).sum(dim=1)[at_brake]
                over = live & (now - t_reach >= FINISH_S)
                if over.any():
                    end_dist[over], end_yaw[over] = dist[over], yaw_err[over]
                    moved[over] = (box_xy() - box0).norm(dim=1)[over]
                    retreat[over] = -((robot_xy() - robot0) * heading0).sum(dim=1)[over]  # + = backwards along the initial heading
                    contact_end[over] = (box_push_force(base)[over] > 1.0).float()
                    finished |= over
                if bool((gone | finished).all()) or now > env_cfg.episode_length_s:
                    break

        tol_pos, tol_yaw = args_cli.pos_threshold, math.radians(args_cli.yaw_threshold_deg)
        kept = finished & (end_dist < tol_pos) & (end_yaw < tol_yaw)
        near = finished & (end_dist < tol_pos + 0.02) & (end_yaw < tol_yaw + math.radians(2.0))  # counted at the tolerance edge
        report = {}
        print(f"[FINISH] reached the goal: {100 * reached.float().mean():.1f}% of {n} | box speed then "
              f"{speed0[reached].mean():.2f} m/s (commanded vx {vcmd0[reached].mean():.2f} m/s)")
        for i, name in enumerate(MODES):
            sel = mode == i
            r = reached & sel
            f = finished & sel
            q = lambda x, p: float(torch.quantile(x[f], p))  # noqa: E731
            report[name] = dict(n=int(r.sum()), kept=float(kept[r].float().mean()), near=float(near[r].float().mean()), coast=float(coast[f].mean()), fell=float(fell[r].mean()), tipped=float(tipped[r].mean()),
                                moved_mean=float(moved[f].mean()), moved_p50=q(moved, 0.5), moved_p95=q(moved, 0.95), moved_brake_mean=float(moved_brake[f].mean()),
                                end_dist_mean=float(end_dist[f].mean()), end_yaw_deg_mean=math.degrees(float(end_yaw[f].mean())), retreat_mean=float(retreat[f].mean()),
                                still_touching=float(contact_end[f].mean()))
            s = report[name]
            print(f"[FINISH] {name:9s} n={s['n']:3d} | stays in tolerance {100 * s['kept']:5.1f}% (+2 cm/+2 deg: {100 * s['near']:.1f}%) | box moved {100 * s['moved_mean']:.1f} cm mean, "
                  f"{100 * s['moved_p50']:.1f} median, {100 * s['moved_p95']:.1f} p95 ({100 * s['moved_brake_mean']:.1f} in the first {BRAKE_S:.0f} s) | "
                  f"final error {100 * s['end_dist_mean']:.1f} cm, {s['end_yaw_deg_mean']:.1f} deg | robot coasted {100 * s['coast']:.0f} cm, then net backed off {100 * s['retreat_mean']:.0f} cm | "
                  f"head still on box {100 * s['still_touching']:.0f}% | falls {100 * s['fell']:.1f}% | tipped {100 * s['tipped']:.1f}%")
            for lo, hi in ((0.3, 2.0), (2.0, 5.01)):
                m = f & (mass >= lo) & (mass < hi)
                print(f"[FINISH]   mass {lo:.1f}-{hi:.1f} kg: box moved {100 * moved[m].mean():.1f} cm mean, stays {100 * kept[m].float().sum() / max(int((r & (mass >= lo) & (mass < hi)).sum()), 1):.1f}%")
        out = args_cli.out or os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "eval_finish.json")
        with open(out, "w") as fp:
            json.dump(report, fp, indent=1)
        env.close()


if __name__ == "__main__":
    main()
