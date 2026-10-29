# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Extract the Go2 leg kinematics used to size the posture (h, pitch) command ranges.

Builds the locomotion task with a single environment, reads joint limits, link lengths and
hip positions in the base frame at the default pose, then holds the default pose on the
ground (zero actions) to measure the foot radius and nominal standing height.

.. code-block:: bash

    uv run --extra rsl-rl python scripts/tools/go2_kinematics.py
"""

import argparse
import json

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Extract Go2 kinematics.")
parser.add_argument("--task", type=str, default="Go2Push-Loco-Flat-v0")
parser.add_argument("--out", type=str, default="logs/go2_kinematics.json")
add_launcher_args(parser)
args_cli = parser.parse_args()

import gymnasium as gym
import torch

import isaaclab.utils.math as math_utils

import go2_push.tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

LEGS = ["FL", "FR", "RL", "RR"]


def to_base(robot, points_w: torch.Tensor) -> torch.Tensor:
    """Express world points (N, 3) of env 0 in its base frame."""
    rel = points_w - robot.data.root_link_pos_w.torch[0]
    quat = robot.data.root_link_quat_w.torch[0].expand(rel.shape[0], 4)
    return math_utils.quat_apply_inverse(quat, rel)


def main():
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    env_cfg.scene.num_envs = 1
    # nominal robot: no mass/CoM randomization, no reset perturbations
    env_cfg.events.add_base_mass = None
    env_cfg.events.base_com = None
    env_cfg.events.reset_base.params["velocity_range"] = {}
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    args_cli.device = env_cfg.sim.device

    with launch_simulation(env_cfg, args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()
        robot = env.unwrapped.scene["robot"]
        idx = {n: i for i, n in enumerate(robot.body_names)}

        body_b = to_base(robot, robot.data.body_link_pos_w.torch[0]).cpu()
        legs = {}
        for leg in LEGS:
            thigh, calf, foot = (body_b[idx[f"{leg}_{p}"]] for p in ["thigh", "calf", "foot"])
            legs[leg] = {
                "thigh_b": thigh.tolist(),
                "l_thigh": float((calf - thigh).norm()),
                "l_calf": float((foot - calf).norm()),
            }

        # hold the default pose (zero action = default joint targets) and let it settle
        zero = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        with torch.inference_mode():
            for _ in range(150):  # 3 s at 50 Hz
                env.step(zero)
        foot_ids = [idx[f"{leg}_foot"] for leg in LEGS]
        out = {
            "joint_names": robot.joint_names,
            "hard_limits": robot.data.joint_pos_limits.torch[0].cpu().tolist(),
            "soft_limits": robot.data.soft_joint_pos_limits.torch[0].cpu().tolist(),
            "default_joint_pos": robot.data.default_joint_pos.torch[0].cpu().tolist(),
            "effort_limits": robot.data.joint_effort_limits.torch[0].cpu().tolist(),
            "legs": legs,
            "foot_radius_est": float(robot.data.body_link_pos_w.torch[0, foot_ids, 2].mean()),
            "standing_base_z": float(robot.data.root_link_pos_w.torch[0, 2]),
            "standing_joint_pos": robot.data.joint_pos.torch[0].cpu().tolist(),
            "mass_total": float(robot.data.default_mass.torch[0].sum()),
        }
        with open(args_cli.out, "w") as f:
            json.dump(out, f, indent=1)
        print(json.dumps(out, indent=1))
        env.close()


if __name__ == "__main__":
    main()
