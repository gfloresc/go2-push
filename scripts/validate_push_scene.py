# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Validate the pushing scene with a hand-written controller (no learning).

Two phases per robot: (1) walk to a point behind the box, aligned with the goal; (2) lower the
body (8 deg nose down) so the head meets the box at 40% of its height, and push toward the goal
while correcting heading and lateral offset; return to (1) if the box escapes. Reports success,
falls, tipped boxes and which robot part touched the box (camera head, chin/LiDAR, or trunk/front legs). ``--video`` records a follow-camera
clip of env 0.

.. code-block:: bash

    uv run --extra rsl-rl --extra video python scripts/validate_push_scene.py --num_envs 108
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Validate the pushing scene with a scripted controller.")
parser.add_argument("--task", type=str, default="Go2Push-Push-Flat-v0")
parser.add_argument("--num_envs", type=int, default=108)
parser.add_argument("--duration", type=float, default=30.0)
parser.add_argument("--video", type=str, default=None, help="Output mp4 (follow camera on env 0).")
parser.add_argument("--out", type=str, default="logs/push_scene_validation.json")
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = sys.argv[:1] + hydra_args

import json

import gymnasium as gym
import numpy as np
import torch

import isaaclab.utils.math as math_utils

import go2_push.tasks  # noqa: F401
from go2_push.tasks.push.config.go2.push_env_cfg import BOX_SIZES
from go2_push.tasks.push.mdp import box_sizes
from isaaclab_tasks.utils import resolve_task_config

PUSH_PITCH = math.radians(8.0)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def push_height_for_box(box_h: torch.Tensor) -> torch.Tensor:
    """Base height that puts the head front center at 40% of the box height with 8 deg nose down.

    Head front center in the base frame is (0.34, -0.03): its height is h - 0.34 sin(p) - 0.03 cos(p).
    """
    offset = 0.34 * math.sin(PUSH_PITCH) + 0.03 * math.cos(PUSH_PITCH)
    return (0.4 * box_h + offset).clamp(0.21, 0.30)  # lower bases leave no speed (posture boundary)


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = args_cli.duration + 5.0
    if args_cli.video:
        from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLVisualizerCfg

        env_cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(
            headless=False, window_width=1280, window_height=720, focal_length=18.0
        )
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        base = env.unwrapped
        dev = base.device
        env.reset()
        robot, box = base.scene["robot"], base.scene["box"]
        act = base.action_manager.get_term("joint_pos")
        goal = base.command_manager.get_term("box_goal").goal_w
        sizes = box_sizes(base, BOX_SIZES)
        n = base.num_envs

        # sanity check: settled box height must match its assigned size (round-robin mapping)
        z_err = (box.data.root_pos_w.torch[:, 2] - base.scene.env_origins[:, 2] - 0.5 * sizes[:, 2]).abs().max()
        print(f"[VALID] box size mapping: max |z - h/2| after reset = {float(z_err) * 100:.1f} cm")

        phase = torch.zeros(n, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        result = {k: torch.zeros(n, device=dev) for k in ["success", "fell", "tipped", "time", "body_force", "camera_force", "chin_force"]}
        push_h = push_height_for_box(sizes[:, 2])
        viz = None
        frames = []
        if args_cli.video:
            viz = next(v for v in base.sim.visualizers if hasattr(v, "render_rgb_array"))
            cam = robot.data.root_pos_w.torch[0].cpu().numpy().copy()

        steps = int(args_cli.duration / base.step_dt)
        for step in range(steps):
            p = robot.data.root_pos_w.torch[:, :2]
            yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w.torch)[2]
            b = box.data.root_pos_w.torch[:, :2]
            g = goal[:, :2]
            dir_bg = g - b
            dir_bg = dir_bg / dir_bg.norm(dim=1, keepdim=True).clamp_min(1e-6)
            psi_bg = torch.atan2(dir_bg[:, 1], dir_bg[:, 0])
            reach = 0.5 * sizes[:, :2].max(dim=1).values
            pre = b - dir_bg * (reach + 0.55).unsqueeze(1)
            # box in robot yaw frame
            c, s = torch.cos(yaw), torch.sin(yaw)
            rel = b - p
            bx, by = c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]
            to_pre = pre - p
            d_pre = to_pre.norm(dim=1)

            # phase switching
            aligned = (d_pre < 0.15) & (wrap(psi_bg - yaw).abs() < math.radians(15))
            lost = (by.abs() > 0.22) | (bx < 0.1) | (bx > reach + 0.9)
            phase = torch.where((phase == 0) & aligned, torch.ones_like(phase), phase)
            phase = torch.where((phase == 1) & lost, torch.zeros_like(phase), phase)

            cmd = torch.zeros(n, 5, device=dev)
            # approach: face the pre-push point when far, the goal direction when close
            psi_des = torch.where(d_pre > 0.35, torch.atan2(to_pre[:, 1], to_pre[:, 0]), psi_bg)
            vx_a = (c * to_pre[:, 0] + s * to_pre[:, 1]).clamp(-0.3, 0.6)
            vy_a = (-s * to_pre[:, 0] + c * to_pre[:, 1]).clamp(-0.3, 0.3)
            wz_a = (1.5 * wrap(psi_des - yaw)).clamp(-1.0, 1.0)
            # push: slow forward, steer toward the goal and keep the box centered on the head
            wz_p = (1.2 * wrap(psi_bg - yaw) + 1.5 * by).clamp(-0.6, 0.6)
            vy_p = (1.0 * by).clamp(-0.15, 0.15)
            push = phase == 1
            cmd[:, 0] = torch.where(push, torch.full_like(vx_a, 0.3), vx_a)
            cmd[:, 1] = torch.where(push, vy_p, vy_a)
            cmd[:, 2] = torch.where(push, wz_p, wz_a)
            cmd[:, 3] = torch.where(push, push_h, torch.full_like(vx_a, 0.27))
            cmd[:, 4] = torch.where(push, torch.full_like(vx_a, PUSH_PITCH), torch.zeros_like(vx_a))
            cmd[done] = torch.tensor([0.0, 0.0, 0.0, 0.27, 0.0], device=dev)

            with torch.inference_mode():
                env.step(act.commands_to_actions(cmd))

            # bookkeeping (first episode of each env only)
            term = base.termination_manager
            # (Newton orders filter columns by body index: Head_upper comes before Head_lower)
            fh = base.scene["box_contact_head"].data.force_matrix_w.torch[:, 0].norm(dim=-1)
            fb = base.scene["box_contact_body"].data.force_matrix_w.torch[:, 0].norm(dim=-1)
            fm = torch.stack([fb.max(dim=1).values, fh[:, 0], fh[:, 1]], dim=1)
            for k, j in (("body_force", 0), ("camera_force", 1), ("chin_force", 2)):
                result[k] = torch.where(done, result[k], torch.maximum(result[k], fm[:, j]))
            up_z = math_utils.quat_apply(box.data.root_quat_w.torch, torch.tensor([[0.0, 0.0, 1.0]], device=dev).expand(n, 3))[:, 2]
            new_tip = ~done & (up_z.abs() < 0.8) & (up_z.abs() > 0.2)
            result["tipped"] = torch.where(new_tip, torch.ones_like(up_z), result["tipped"])
            ended = ~done & base.reset_buf.bool()
            succ = ended & term.get_term("success")
            fell = ended & (term.get_term("bad_orientation") | term.get_term("base_too_low"))
            result["success"] = torch.where(succ, torch.ones_like(up_z), result["success"])
            result["fell"] = torch.where(fell, torch.ones_like(up_z), result["fell"])
            result["time"] = torch.where(ended, torch.full_like(up_z, (step + 1) * base.step_dt), result["time"])
            done |= ended
            phase = torch.where(ended, torch.zeros_like(phase), phase)

            if viz is not None:
                pr = robot.data.root_pos_w.torch[0].cpu().numpy()
                cam = 0.92 * cam + 0.08 * pr
                look = cam + np.array([0.3, 0.0, -0.1])
                base.sim.set_camera_view(tuple(look + np.array([-1.2, -2.0, 1.1])), tuple(look))
                frame = viz.render_rgb_array()
                if frame is not None:
                    frames.append(np.asarray(frame)[..., :3])
            if bool(done.all()):
                break

        result["time"] = torch.where(done, result["time"], torch.full_like(result["time"], args_cli.duration))
        rows = []
        for i in range(n):
            rows.append({
                "size": [round(v, 3) for v in sizes[i].tolist()],
                **{k: float(v[i]) for k, v in result.items()},
            })
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
        with open(args_cli.out, "w") as f:
            json.dump(rows, f, indent=1)
        sr = result["success"].mean() * 100
        print(f"[VALID] robots {n} | success {sr:.0f}% | falls {result['fell'].mean() * 100:.0f}% | "
              f"tipped boxes {result['tipped'].mean() * 100:.0f}% | "
              f"box touched body {(result['body_force'] > 1.0).float().mean() * 100:.0f}% / camera {(result['camera_force'] > 1.0).float().mean() * 100:.0f}% / chin {(result['chin_force'] > 1.0).float().mean() * 100:.0f}% | "
              f"mean time to goal {result['time'][result['success'] > 0].mean():.1f} s")
        for hz in sorted({s[2] for s in BOX_SIZES}):
            sel = sizes[:, 2] == hz
            print(f"[VALID]   box height {hz:.2f} m: success {result['success'][sel].mean() * 100:.0f}% | "
                  f"tipped {result['tipped'][sel].mean() * 100:.0f}% | camera contact {(result['camera_force'][sel] > 1).float().mean() * 100:.0f}% | "
                  f"chin contact {(result['chin_force'][sel] > 1).float().mean() * 100:.0f}%")
        if frames:
            import imageio.v2 as imageio

            imageio.mimwrite(args_cli.video, frames, fps=round(1.0 / base.sim.get_physics_dt() / base.cfg.decimation),
                             codec="libx264", quality=8, macro_block_size=8)
            print(f"[VALID] video {args_cli.video} ({len(frames)} frames)")
        env.close()


if __name__ == "__main__":
    main()
