# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a pushing policy: one episode per robot at the final curriculum difficulty.

Reports success, time to goal, final error, falls, tipped boxes and body contacts (trunk or front
legs touching the box), overall and
per box height and mass. ``--video`` records a follow-camera clip of env 0.

.. code-block:: bash

    uv run --extra rsl-rl python scripts/eval_push.py --checkpoint logs/rsl_rl/go2_push_flat/<run>/model_1499.pt
"""

import argparse
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Evaluate a pushing policy.")
parser.add_argument("--task", type=str, default="Go2Push-Push-Flat-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=540)
parser.add_argument("--yaw_threshold_deg", type=float, default=None, help="Also require the goal yaw (stage 3b).")
parser.add_argument("--seen_within", type=float, default=None, help="Success only if the box was seen within this time [s] (stage 3l); <0 disables it.")
parser.add_argument("--pos_threshold", type=float, default=None, help="Goal position tolerance [m] (with --yaw_threshold_deg).")
parser.add_argument("--max_vy", type=float, default=None, help="Limit the lateral speed the policy can command [m/s].")
parser.add_argument("--aligned_frac", type=float, default=None, help="Fraction of episodes with the box starting aligned (3j).")
parser.add_argument("--box_only", type=float, nargs=3, default=None, help="Only this box size (one of the training sizes) [m].")
parser.add_argument("--mass", type=float, nargs=2, default=None, help="Box mass range [kg].")
parser.add_argument("--video", type=str, default=None)
parser.add_argument("--out", type=str, default=None)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = sys.argv[:1] + hydra_args

import math

import gymnasium as gym
import numpy as np
import torch

import isaaclab.utils.math as math_utils

import go2_push.tasks  # noqa: F401
from go2_push.tasks.push.config.go2.push_env_cfg import REAL_BOX_SIZES
from go2_push.tasks.push.mdp import BOX_BODY_PARTS, box_body_contact, box_goal_distance, box_push_force, box_yaw_error
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config


def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    # final curriculum difficulty, fixed
    env_cfg.curriculum = None
    ev = env_cfg.events.reset_box_and_goal.params
    ev["goal_distance"], ev["rel_out_of_view"] = (0.8, 3.0), 0.2
    if args_cli.yaw_threshold_deg is not None:
        env_cfg.terminations.success.params["yaw_threshold"] = math.radians(args_cli.yaw_threshold_deg)
        if args_cli.pos_threshold is not None:
            env_cfg.terminations.success.params["pos_threshold"] = args_cli.pos_threshold
    if args_cli.seen_within is not None:
        env_cfg.terminations.success.params["seen_within"] = None if args_cli.seen_within < 0 else args_cli.seen_within
        ev["goal_yaw_offset"] = (-math.pi, math.pi)
    if args_cli.box_only is not None:
        only = [tuple(args_cli.box_only)]
        env_cfg.scene.box.spawn.assets_cfg = [a for a in env_cfg.scene.box.spawn.assets_cfg
                                              if max(abs(x - y) for x, y in zip(a.size, only[0])) < 1e-4]
        assert len(env_cfg.scene.box.spawn.assets_cfg) == 1, "--box_only must be one of the training sizes"
        for group in (env_cfg.observations.policy, env_cfg.observations.critic):
            group.box_size.params["sizes"] = only
            group.box.params["sizes"] = only
        env_cfg.commands.box_goal.sizes = only
        ev["sizes"] = only
    if args_cli.mass is not None:
        env_cfg.events.box_mass.params["mass_distribution_params"] = tuple(args_cli.mass)
    if args_cli.aligned_frac is not None:
        ev["aligned_frac"] = args_cli.aligned_frac
    if args_cli.video:
        from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLVisualizerCfg

        env_cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(headless=False, window_width=1280, window_height=720, focal_length=18.0)
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base = env.unwrapped
        n, dev = base.num_envs, base.device
        robot, box = base.scene["robot"], base.scene["box"]
        term = base.termination_manager
        sizes = base.command_manager.get_term("box_goal").box_size
        mass = box.data.body_mass.torch.reshape(n, -1)[:, 0].clone()
        start_dist = box_goal_distance(base).clone()
        start_yaw = box_yaw_error(base).abs().clone()  # yaw the box needs, with its symmetry
        box_yaw = lambda: math_utils.euler_xyz_from_quat(box.data.root_quat_w.torch)[2]  # noqa: E731
        prev_yaw, turn = box_yaw().clone(), torch.zeros(n, device=dev)  # total box rotation until the end

        done = torch.zeros(n, dtype=torch.bool, device=dev)
        res = {k: torch.zeros(n, device=dev) for k in ["success", "fell", "tipped", "time", "final_dist", "final_yaw", "body"]}
        frames, viz = [], None
        if args_cli.video:
            viz = next(v for v in base.sim.visualizers if hasattr(v, "render_rgb_array"))
            goal_term = base.command_manager.get_term("box_goal")

            def cam_target():
                # midpoint between the robot and the goal keeps robot, box and goal in view
                return 0.5 * (robot.data.root_pos_w.torch[0] + goal_term.goal_w[0]).cpu().numpy()

            cam = cam_target()
        act = base.action_manager.get_term("joint_pos")
        cmd_sum = torch.zeros(5, device=dev)
        cmd_sq = torch.zeros(5, device=dev)
        cmd_n = 0
        part_steps = None  # steps with each trunk/leg body touching the box
        covered_steps = torch.zeros(n, device=dev)  # blind camera: steps with the box covering the camera
        resights = torch.zeros(n, device=dev)  # ... and covered -> uncovered transitions (looks again)
        prev_cov = torch.zeros(n, device=dev)
        seen_steps = torch.zeros(n, device=dev)  # steps with a fresh box reading
        fast_steps = torch.zeros(n, device=dev)  # steps turning faster than 1 rad/s
        # bend the push needs: angle between robot->box and box->goal at the start
        rb = box.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        bg = base.command_manager.get_term("box_goal").goal_w[:, :2] - box.data.root_pos_w.torch[:, :2]
        bend = torch.atan2(rb[:, 0] * bg[:, 1] - rb[:, 1] * bg[:, 0], (rb * bg).sum(1)).abs()
        flips, flip_n, prev_act = torch.zeros(3, device=dev), 0, None  # sign flips of vx, vy, wz (both |a| > 0.3)
        obs = env.get_observations()
        with torch.inference_mode():
            for step in range(int(base.max_episode_length)):
                # metrics are read before the step so a reset does not overwrite them
                dist, yaw_err = box_goal_distance(base), box_yaw_error(base).abs()
                actions = policy(obs)
                if args_cli.max_vy is not None:  # the raw action maps to vy in (-0.3, 0.3)
                    actions = actions.clone()
                    actions[:, 1] = actions[:, 1].clamp(-args_cli.max_vy / 0.3, args_cli.max_vy / 0.3)
                a3 = actions[:, :3].clamp(-1.0, 1.0)
                if prev_act is not None:
                    big = (a3.abs() > 0.3) & (prev_act.abs() > 0.3)
                    flips += ((a3 * prev_act < 0) & big & ~done.unsqueeze(1)).float().sum(0)
                    flip_n += int((~done).sum())
                prev_act = a3.clone()
                obs, _, dones, _ = env.step(actions)
                yaw_now = box_yaw()
                d_yaw = (yaw_now - prev_yaw + math.pi) % (2 * math.pi) - math.pi
                turn += d_yaw.abs() * ~done * ~dones.bool()  # a reset moves the box: not a turn
                prev_yaw = yaw_now.clone()
                body = box_body_contact(base) > 0
                fb = base.scene["box_contact_body"].data.force_matrix_w.torch[:, 0].norm(dim=-1) > 1.0
                part_steps = (fb & ~done.unsqueeze(1)).sum(0) + (0 if part_steps is None else part_steps)
                pushing = ~done & (box_push_force(base) > 1.0)
                if pushing.any():
                    c = act.processed_actions[pushing]
                    cmd_sum += c.sum(0)
                    cmd_sq += (c * c).sum(0)
                    cmd_n += int(pushing.sum())
                cov = getattr(base, "box_camera_occluded", torch.zeros(n, device=dev))
                covered_steps += cov * ~done
                seen_steps += (getattr(base, "box_time_since_seen", torch.ones(n, device=dev)) == 0).float() * ~done
                fast_steps += (robot.data.root_ang_vel_b.torch[:, 2].abs() > 1.0).float() * ~done
                resights += ((prev_cov > 0) & (cov == 0) & ~done & ~dones.bool()).float()
                prev_cov = cov.clone()
                res["body"] = torch.where(done, res["body"], torch.maximum(res["body"], body.float()))
                ended = ~done & dones.bool()
                for k, name in (("success", "success"), ("tipped", "box_tipped")):
                    res[k] = torch.where(ended & term.get_term(name), torch.ones_like(dist), res[k])
                fell = term.get_term("bad_orientation") | term.get_term("base_too_low")
                res["fell"] = torch.where(ended & fell, torch.ones_like(dist), res["fell"])
                res["time"] = torch.where(ended, torch.full_like(dist, (step + 1) * base.step_dt), res["time"])
                res["final_dist"] = torch.where(ended, dist, res["final_dist"])
                res["final_yaw"] = torch.where(ended, yaw_err, res["final_yaw"])
                done |= ended
                if viz is not None:
                    cam = 0.95 * cam + 0.05 * cam_target()
                    look = cam * np.array([1.0, 1.0, 0.0]) + np.array([0.0, 0.0, 0.15])
                    base.sim.set_camera_view(tuple(look + np.array([-1.6, -2.6, 2.0])), tuple(look))
                    f = viz.render_rgb_array()
                    if f is not None:
                        frames.append(np.asarray(f)[..., :3])
                    if bool(done[0]) and step > 20:
                        viz = None
                if bool(done.all()):
                    break

        s = res["success"] > 0
        out = args_cli.out or os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "eval_push.json")
        res["covered_frac"] = covered_steps / (res["time"] / base.step_dt).clamp_min(1.0)
        res["resights"] = resights
        steps = (res["time"] / base.step_dt).clamp_min(1.0)
        res["seen_frac"], res["fast_frac"], res["bend"] = seen_steps / steps, fast_steps / steps, bend
        res["start_yaw"], res["turn"] = start_yaw, turn
        rows = [{"size": sizes[i].tolist(), "mass": float(mass[i]), "start_dist": float(start_dist[i]),
                 **{k: float(v[i]) for k, v in res.items()}} for i in range(n)]
        with open(out, "w") as f:
            json.dump(rows, f, indent=1)

        def line(sel, label):
            ss = s & sel
            speed = (start_dist[ss] / res["time"][ss]).mean() if ss.any() else float("nan")
            return (f"[EVAL] {label:18s} n={int(sel.sum()):4d} | success {100 * s[sel].float().mean():5.1f}% | "
                    f"time {res['time'][ss].mean():4.1f} s | box speed {speed:.2f} m/s | "
                    f"falls {100 * res['fell'][sel].mean():.1f}% | tipped {100 * res['tipped'][sel].mean():.1f}% | "
                    f"body contact {100 * res['body'][sel].mean():.1f}% | camera covered {100 * res['covered_frac'][sel].mean():.0f}% "
                    f"| looks again {res['resights'][sel].mean():.1f} | box turned {math.degrees(res['turn'][ss].mean()):.0f} deg "
                    f"(needed {math.degrees(res['start_yaw'][ss].mean()):.0f}) | box seen {100 * res['seen_frac'][sel].mean():.0f}% "
                    f"| turning >1 rad/s {100 * res['fast_frac'][sel].mean():.0f}%")

        print(line(torch.ones_like(s), "all"))
        for k, name in ((2, "height"), (1, "width"), (0, "depth")):
            vals = sorted(set(sizes[:, k].tolist()))
            if len(vals) <= 6:  # discrete box family (3a-3g)
                for v in vals:
                    print(line((sizes[:, k] - v).abs() < 1e-4, f"box {name} {v:.2f}"))
            else:  # random sizes (3h): bins
                edges = (0.08, 0.15, 0.25, 0.36) if k == 2 else (0.15, 0.30, 0.45, 0.61)
                for lo, hi in zip(edges[:-1], edges[1:]):
                    print(line((sizes[:, k] >= lo) & (sizes[:, k] < hi), f"box {name} {lo:.2f}-{hi:.2f}"))
        for real in REAL_BOX_SIZES:
            sel = (sizes - torch.tensor(real, device=dev)).abs().max(dim=1).values < 1e-4
            if sel.any():
                print(line(sel, "box " + "x".join(f"{100 * v:.0f}" for v in real)))
        top = max(3.01, float(mass.max()) + 0.01)
        for lo, hi in ((0.3, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, top)):
            if hi > lo:
                print(line((mass >= lo) & (mass < hi), f"mass {lo:.1f}-{hi:.1f} kg"))
        far = start_dist > 2.0
        print(line(far, "goal > 2 m"))
        print(line(start_yaw < math.radians(15.0), "starts aligned"))
        for lo, hi in ((0, 10), (10, 30), (30, 60), (60, 180)):
            print(line((bend >= math.radians(lo)) & (bend < math.radians(hi)), f"bend {lo}-{hi} deg"))
        fails = ~s & ~(res["fell"] > 0) & ~(res["tipped"] > 0)
        print(f"[EVAL] other failures (time out): {100 * fails.float().mean():.1f}%, their final box-goal distance "
              f"{res['final_dist'][fails].mean() if fails.any() else float('nan'):.2f} m")
        if cmd_n:
            m = cmd_sum / cmd_n
            sd = (cmd_sq / cmd_n - m * m).clamp_min(0).sqrt()
            print(f"[EVAL] commands while the head pushes the box (mean +- std): vx {m[0]:.2f}+-{sd[0]:.2f} m/s, "
                  f"vy {m[1]:+.2f}+-{sd[1]:.2f}, wz {m[2]:+.2f}+-{sd[2]:.2f} rad/s, h {m[3]:.3f}+-{sd[3]:.3f} m, "
                  f"pitch {math.degrees(m[4]):+.1f}+-{math.degrees(sd[4]):.1f} deg (nose down > 0)")
        if flip_n:
            fr = flips / (flip_n * base.step_dt)
            print(f"[EVAL] command sign flips per second: vx {fr[0]:.2f}, vy {fr[1]:.2f}, wz {fr[2]:.2f}")
        if part_steps is not None:
            # PhysX keeps the filter order; Newton orders the columns by body index
            names = BOX_BODY_PARTS if "physx" in " ".join(hydra_args) else [f"body{j}" for j in range(len(part_steps))]
            print("[EVAL] robot-steps with a trunk/leg body on the box: "
                  + ", ".join(f"{nm} {int(c)}" for nm, c in zip(names, part_steps.tolist())))
        if frames:
            import imageio.v2 as imageio

            imageio.mimwrite(args_cli.video, frames, fps=10, codec="libx264", quality=8, macro_block_size=8)
            print(f"[EVAL] video {args_cli.video} ({len(frames)} frames)")
        env.close()


if __name__ == "__main__":
    main()
