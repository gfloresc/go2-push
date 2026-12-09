# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Demo video: one pushing episode per selected box, back to back, with captions.

Env i gets the i-th size of the task's box list, so ``--boxes`` picks env indices (box sizes). Each round resets
all envs, follows the chosen env until its episode ends and holds the last frame.

.. code-block:: bash

    uv run --extra rsl-rl --extra video python scripts/demo_push_video.py \
        --task Go2Push-PushRobust-Flat-v0 --checkpoint <run>/model_7496.pt --video videos/demo.mp4
"""

import argparse
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Record a multi-box pushing demo.")
parser.add_argument("--task", type=str, default="Go2Push-PushRobust-Flat-v0")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--boxes", type=str, default="0,13,15,2,19,26", help="Env indices = indices in the task's box size list.")
parser.add_argument("--yaw_threshold_deg", type=float, default=8.0)
parser.add_argument("--pos_threshold", type=float, default=0.10)
parser.add_argument("--video", type=str, required=True)
parser.add_argument("--finish", action="store_true", help="After the goal: brake, back off and stand up (push_finish.py).")
parser.add_argument("--back_speed", type=float, default=0.3)
parser.add_argument("--back_s", type=float, default=1.6, help="0.3 m/s for 1.6 s backs off ~40 cm.")
parser.add_argument("--seed", type=int, default=None, help="Same seed = same episodes (box mass, start poses) for every policy.")
parser.add_argument("--box_only", type=float, nargs=3, default=None,
                    help="Only this box size (one of the training sizes) [m]. With several sizes the spawned box of an env "
                         "does not always match the size the task assigns to it.")
parser.add_argument("--mass", type=float, nargs=2, default=None, help="Box mass range [kg].")
parser.add_argument("--plain", action="store_true", help="No captions or title card; episode info goes to <video>.json.")
parser.add_argument("--title", type=str, default="Política jerárquica RL (empuje 10 Hz + locomoción 50 Hz), etapa 3e")
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = sys.argv[:1] + hydra_args

import math
import os

import gymnasium as gym
import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import go2_push.tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config
from go2_push.tasks.push.mdp import box_goal_distance, box_yaw_error
import push_finish

push_finish.BACK_SPEED, push_finish.BACK_S = args_cli.back_speed, args_cli.back_s
push_finish.FINISH_S = push_finish.BRAKE_S + args_cli.back_s + push_finish.SETTLE_S

FPS = 10  # one frame per policy step: real time
_TTF = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
FONT = ImageFont.truetype(os.path.join(_TTF, "STIXGeneral.ttf"), 30)
FONT_B = ImageFont.truetype(os.path.join(_TTF, "STIXGeneralBol.ttf"), 30)
FONT_T = ImageFont.truetype(os.path.join(_TTF, "STIXGeneralBol.ttf"), 46)


CAM_COLORS = {"ve la caja": (90, 170, 120), "tapada (estima)": (200, 80, 80), "fuera de vista": (150, 150, 160)}


def caption(img, top, bottom=None, cam=None):
    """Semi-transparent bands with the box description (top), the outcome (bottom) and the camera state."""
    if args_cli.plain:
        return img
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    w, h = im.size
    d.rectangle([0, 0, w, 52], fill=(20, 24, 32, 170))
    d.text((24, 9), top, font=FONT, fill=(240, 240, 240, 255))
    d.text((w - 70, 9), "1×", font=FONT, fill=(200, 200, 200, 255))
    if cam:
        txt = f"Cámara: {cam}"
        tw = d.textlength(txt, font=FONT)
        d.rectangle([w - tw - 60, 62, w - 16, 104], fill=(20, 24, 32, 170))
        d.ellipse([w - tw - 50, 74, w - tw - 32, 92], fill=CAM_COLORS[cam] + (255,))
        d.text((w - tw - 24, 66), txt, font=FONT, fill=(240, 240, 240, 255))
    if bottom:
        d.rectangle([0, h - 56, w, h], fill=(20, 24, 32, 170))
        d.text((24, h - 47), bottom, font=FONT_B, fill=(235, 235, 235, 255))
    return np.asarray(Image.alpha_composite(im, over).convert("RGB"))


def title_card(shape, lines):
    im = Image.new("RGB", (shape[1], shape[0]), (20, 24, 32))
    d = ImageDraw.Draw(im)
    y = shape[0] // 2 - 30 * len(lines)
    for i, (txt, font) in enumerate(lines):
        tw = d.textlength(txt, font=font)
        d.text(((shape[1] - tw) / 2, y), txt, font=font, fill=(240, 240, 240) if i == 0 else (190, 195, 205))
        y += 70 if i == 0 else 44
    return np.asarray(im)


def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
    boxes = [int(b) for b in args_cli.boxes.split(",")]
    env_cfg.scene.num_envs = max(27, max(boxes) + 1)
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    env_cfg.scene.env_spacing = 20.0  # keep neighbours out of the shot
    env_cfg.curriculum = None
    ev = env_cfg.events.reset_box_and_goal.params
    ev["goal_distance"], ev["rel_out_of_view"] = (1.5, 3.0), 0.0
    ev["goal_yaw_offset"] = (-math.pi, math.pi)
    if args_cli.box_only is not None:  # as in eval_push.py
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
    succ = env_cfg.terminations.success.params
    succ["yaw_threshold"], succ["pos_threshold"] = math.radians(args_cli.yaw_threshold_deg), args_cli.pos_threshold
    if args_cli.finish:  # the goal is detected here, so the episode goes on after it
        succ["pos_threshold"] = -1.0
        env_cfg.episode_length_s += push_finish.FINISH_S + 1.0
    from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLVisualizerCfg

    env_cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(headless=False, window_width=1280, window_height=720, focal_length=18.0,
                                                     visible_env_indices=boxes)
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        base = env.unwrapped
        robot, box = base.scene["robot"], base.scene["box"]
        term = base.termination_manager
        act = base.action_manager.get_term("joint_pos")
        goal_term = base.command_manager.get_term("box_goal")
        mass = box.data.body_mass.torch.reshape(base.num_envs, -1)[:, 0].cpu()
        viz = next(v for v in base.sim.visualizers if hasattr(v, "render_rgb_array"))

        frames, summary = [], []
        with torch.inference_mode():
            for r, k in enumerate(boxes):
                if args_cli.seed is not None:  # each round starts from the same random state whatever happened before
                    torch.manual_seed(args_cli.seed + r), np.random.seed(args_cli.seed + r)
                obs, _ = env.reset()
                sx, sy, sz = base.command_manager.get_term("box_goal").box_size[k].tolist()
                top = f"Caja {r + 1}/{len(boxes)}:  {100 * sx:.0f} × {100 * sy:.0f} × {100 * sz:.0f} cm,  {mass[k]:.1f} kg"

                def target():
                    rb, g = robot.data.root_pos_w.torch[k], goal_term.goal_w[k]
                    span = float((rb[:2] - g[:2]).norm())
                    return 0.5 * (rb + g).cpu().numpy(), span

                cam, span = target()
                last, outcome = None, "Tiempo agotado"
                t_goal, box0, stage = None, None, None
                posture = torch.zeros(base.num_envs, 2, device=base.device)
                back_mode = torch.full((base.num_envs,), push_finish.MODES.index("back"), device=base.device)
                for step in range(int(base.max_episode_length)):
                    actions = policy(obs)
                    if t_goal is not None:
                        t = torch.full((base.num_envs,), step * base.step_dt - t_goal, device=base.device)
                        actions[k] = act.commands_to_actions(push_finish.finish_commands(t, posture, back_mode))[k]
                    obs, _, dones, _ = env.step(actions)
                    if args_cli.finish:
                        now = (step + 1) * base.step_dt
                        if t_goal is None and float(box_goal_distance(base)[k]) < args_cli.pos_threshold and float(box_yaw_error(base).abs()[k]) < math.radians(args_cli.yaw_threshold_deg):
                            t_goal, box0 = now, box.data.root_pos_w.torch[k, :2].clone()
                            posture[k] = act.processed_actions[k, 3:]
                        if t_goal is not None:
                            el = now - t_goal
                            stage = "Caja en la meta: frena" if el < push_finish.BRAKE_S else ("Retrocede" if el < push_finish.BRAKE_S + push_finish.BACK_S else "Se levanta y se aleja")
                            if el >= push_finish.FINISH_S:
                                moved = 100 * float((box.data.root_pos_w.torch[k, :2] - box0).norm())
                                err = 100 * float(box_goal_distance(base)[k])
                                outcome = f"Llegó en {t_goal:.1f} s; al retirarse la caja se movió {moved:.1f} cm, error final {err:.1f} cm"
                                break
                    cam_state = None
                    if hasattr(base, "box_camera_occluded") and "Blind" in args_cli.task:
                        vis = bool(obs["policy"][k, 4] > 0.5)
                        cam_state = "ve la caja" if vis else ("tapada (estima)" if base.box_camera_occluded[k] > 0 else "fuera de vista")
                    if bool(dones[k]):
                        if term.get_term("success")[k]:
                            outcome = f"Éxito: caja en la meta (±{100 * args_cli.pos_threshold:.0f} cm, ±{args_cli.yaw_threshold_deg:.0f}°) en {(step + 1) * base.step_dt:.1f} s"
                        elif term.get_term("box_tipped")[k]:
                            outcome = "Falla: caja volcada"
                        elif term.get_term("bad_orientation")[k] or term.get_term("base_too_low")[k]:
                            outcome = "Falla: caída del robot"
                        break
                    c, s = target()
                    cam, span = 0.93 * cam + 0.07 * c, 0.93 * span + 0.07 * s
                    look = cam * np.array([1.0, 1.0, 0.0]) + np.array([0.0, 0.0, 0.15])
                    zoom = float(np.clip(0.45 + 0.28 * span, 0.6, 1.1))
                    base.sim.set_camera_view(tuple(look + zoom * np.array([-1.4, -2.3, 1.7])), tuple(look))
                    f = viz.render_rgb_array()
                    if f is not None:
                        last = np.asarray(f)[..., :3].copy()
                        frames.append(caption(last, top, stage, cam=cam_state))
                if last is not None:
                    frames += [caption(last, top, outcome)] * int(2.0 * FPS)
                summary.append(dict(start=summary[-1]["end"] if summary else 0, end=len(frames), box=[sx, sy, sz],
                                    mass=float(mass[k]), t_goal=t_goal, outcome=outcome))
                print(f"[DEMO] {top} -> {outcome}")

        shape = frames[0].shape
        intro = title_card(shape, [("Go2: empuje de cajas con la cabeza", FONT_T),
                                   (args_cli.title, FONT),
                                   (f"{len(boxes)} cajas de distintos tamaños y masas, meta con posición y orientación", FONT)])
        if args_cli.plain:
            import json

            with open(os.path.splitext(args_cli.video)[0] + ".json", "w") as fh:
                json.dump(dict(fps=FPS, episodes=summary), fh, indent=1)
        else:
            frames = [intro] * int(3.0 * FPS) + frames
        import imageio.v2 as imageio

        imageio.mimwrite(args_cli.video, frames, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
        print(f"[DEMO] video {args_cli.video} ({len(frames)} frames)")
        env.close()


if __name__ == "__main__":
    main()
