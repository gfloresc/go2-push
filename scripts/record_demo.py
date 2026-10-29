# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Record a presentation video of the locomotion policy with a scripted command sequence.

One robot, a camera that follows it, no debug markers, and the current command and measured
posture overlaid on the frames.

.. code-block:: bash

    uv run --extra rsl-rl --extra video python scripts/record_demo.py \
        --task Go2Push-Loco-Flat-Real-v0 --checkpoint logs/rsl_rl/go2_loco_flat_real/<run>/model_2999.pt
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Record a scripted demo video.")
parser.add_argument("--task", type=str, default="Go2Push-Loco-Flat-Real-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, default="videos/demo_locomotion.mp4")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = sys.argv[:1] + hydra_args

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import go2_push.tasks  # noqa: F401
from go2_push.tasks.locomotion.mdp import base_pitch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLVisualizerCfg

D = math.radians
# (duration [s], caption, (vx, vy, wz, h, pitch))
SEQUENCE = [
    (3.0, "Nominal stance", (0.0, 0.0, 0.0, 0.27, 0.0)),
    (3.5, "Crouch", (0.0, 0.0, 0.0, 0.16, 0.0)),
    (3.5, "Stand tall", (0.0, 0.0, 0.0, 0.36, 0.0)),
    (3.5, "Nose down", (0.0, 0.0, 0.0, 0.26, D(25))),
    (5.0, "Nose down, walking forward", (0.4, 0.0, 0.0, 0.26, D(20))),
    (5.0, "Nose down, turning in place", (0.0, 0.0, 0.8, 0.26, D(20))),
    (4.0, "Nose up, walking forward", (0.4, 0.0, 0.0, 0.26, D(-20))),
    (4.5, "Walking and turning", (0.6, 0.0, 0.5, 0.27, 0.0)),
    (3.0, "Nominal stance", (0.0, 0.0, 0.0, 0.27, 0.0)),
]


def overlay(frame: np.ndarray, caption: str, cmd, h: float, pitch: float, t: float) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        big = ImageFont.truetype("DejaVuSans.ttf", 30)
        small = ImageFont.truetype("DejaVuSansMono.ttf", 20)
    except OSError:
        big = small = ImageFont.load_default()
    vx, vy, wz, hc, pc = cmd
    lines = [
        f"command   vx {vx:+.2f} m/s   wz {wz:+.2f} rad/s   h {hc:.2f} m   pitch {math.degrees(pc):+5.1f} deg",
        f"measured                                 h {h:.2f} m   pitch {math.degrees(pitch):+5.1f} deg",
    ]
    draw.rectangle([0, 0, img.width, 118], fill=(255, 255, 255, 200))
    draw.text((24, 14), caption, fill=(30, 30, 30), font=big)
    for i, line in enumerate(lines):
        draw.text((24, 56 + 26 * i), line, fill=(60, 60, 60), font=small)
    draw.text((img.width - 120, 20), f"t = {t:4.1f} s", fill=(90, 90, 90), font=small)
    return np.asarray(img)


def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = 1
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.resampling_time_range = (1.0e6, 1.0e6)
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.debug_vis = False
    # clean demo: no pushes or head forces, robot spawned facing +x at the origin
    for name in ("push_robot", "head_push_resistance"):
        if hasattr(env_cfg.events, name):
            setattr(env_cfg.events, name, None)
    env_cfg.events.reset_base.params["pose_range"] = {}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(
        headless=False,
        window_width=args_cli.width,
        window_height=args_cli.height,
        background_color=(0.78, 0.84, 0.90),
        focal_length=20.0,
    )
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        base = env.unwrapped
        sim = base.sim
        viz = next(v for v in sim.visualizers if hasattr(v, "render_rgb_array"))
        term = base.command_manager.get_term("base_velocity")
        robot = base.scene["robot"]
        dt = base.step_dt

        frames, t = [], 0.0
        cam_target = robot.data.root_pos_w.torch[0].cpu().numpy().copy()
        obs = env.get_observations()
        with torch.inference_mode():
            for duration, caption, cmd in SEQUENCE:
                target = torch.tensor(cmd, device=base.device)
                for _ in range(int(round(duration / dt))):
                    term.command_b[0] = target
                    obs, _, _, _ = env.step(policy(obs))
                    term.command_b[0] = target
                    # camera follows the robot with a smoothed, fixed-orientation offset
                    p = robot.data.root_pos_w.torch[0].cpu().numpy()
                    cam_target = 0.9 * cam_target + 0.1 * p
                    look = cam_target + np.array([0.0, 0.0, -0.05])
                    sim.set_camera_view(tuple(look + np.array([0.5, -1.25, 0.42])), tuple(look))
                    frame = viz.render_rgb_array()
                    if frame is not None:
                        h = float(robot.data.root_pos_w.torch[0, 2])
                        pitch = float(base_pitch(robot)[0])
                        frames.append(overlay(np.asarray(frame)[..., :3], caption, cmd, h, pitch, t))
                    t += dt
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.out)), exist_ok=True)
        imageio.mimwrite(args_cli.out, frames, fps=round(1.0 / dt), codec="libx264", quality=8, macro_block_size=8)
        print(f"[DEMO] wrote {len(frames)} frames to {args_cli.out}")
        env.close()


if __name__ == "__main__":
    main()
