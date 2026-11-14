# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Box family, goal command, box/goal reset, observations and the basic progress reward."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def box_sizes(env: ManagerBasedEnv, sizes: Sequence[tuple[float, float, float]]) -> torch.Tensor:
    """Box size per env. Boxes are assigned round-robin (``random_choice=False``): env i gets sizes[i % N]."""
    table = torch.tensor(sizes, device=env.device)
    return table[torch.arange(env.num_envs, device=env.device) % len(sizes)]


# -- goal ------------------------------------------------------------------------------------------


class BoxGoalCommand(CommandTerm):
    """Goal pose (world position and yaw) for the box. It is written by :func:`reset_box_and_goal`."""

    cfg: BoxGoalCommandCfg

    def __init__(self, cfg: BoxGoalCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.goal_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.goal_yaw = torch.zeros(self.num_envs, device=self.device)
        self.box_size = box_sizes(env, cfg.sizes)
        self.metrics["box_goal_dist"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.goal_w

    def _update_metrics(self):
        box = self._env.scene[self.cfg.box_name]
        self.metrics["box_goal_dist"][:] = torch.linalg.norm(box.data.root_pos_w.torch[:, :2] - self.goal_w[:, :2], dim=1)

    def _resample_command(self, env_ids):
        pass  # set by the reset event

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                # goal pose as the box footprint on the floor (position and orientation)
                self.goal_visualizer = VisualizationMarkers(
                    VisualizationMarkersCfg(
                        prim_path="/Visuals/Command/box_goal",
                        markers={
                            "footprint": sim_utils.CuboidCfg(
                                size=(1.0, 1.0, 1.0),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.6, 0.35)),
                            )
                        },
                    )
                )
            self.goal_visualizer.set_visibility(True)
        elif hasattr(self, "goal_visualizer"):
            self.goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        pos = self.goal_w.clone()
        pos[:, 2] = 0.003
        quat = math_utils.quat_from_euler_xyz(torch.zeros_like(self.goal_yaw), torch.zeros_like(self.goal_yaw), self.goal_yaw)
        scales = self.box_size.clone()
        scales[:, 2] = 0.006
        self.goal_visualizer.visualize(translations=pos, orientations=quat, scales=scales)


@configclass
class BoxGoalCommandCfg(CommandTermCfg):
    class_type: type = BoxGoalCommand
    box_name: str = "box"
    sizes: tuple = MISSING
    """Box family, as in the scene (env i gets sizes[i % N])."""
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)


# -- reset -----------------------------------------------------------------------------------------


def reset_box_and_goal(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    sizes: Sequence[tuple[float, float, float]],
    box_distance: tuple[float, float],
    box_bearing: tuple[float, float],
    rel_out_of_view: float,
    goal_distance: tuple[float, float],
    goal_bearing: tuple[float, float],
    goal_yaw_offset: tuple[float, float] = (-math.pi, math.pi),
    aligned_frac: float = 0.0,
    aligned_range: float = math.radians(10.0),
    command_name: str = "box_goal",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    box_cfg: SceneEntityCfg = SceneEntityCfg("box"),
):
    """Place the box relative to the robot and the goal relative to the box.

    The box is at ``box_distance`` from the robot with a bearing in ``box_bearing`` (robot yaw
    frame); with probability ``rel_out_of_view`` the bearing is anywhere in [-pi, pi] so the
    policy must turn to find it. The goal is ``goal_distance`` beyond the box, with
    ``goal_bearing`` measured from the robot-to-box direction. The goal yaw is the box-to-goal
    direction plus ``goal_yaw_offset`` (a small offset means "arrive aligned with the push"). In a fraction
    ``aligned_frac`` of the episodes the goal yaw is instead the box yaw within ``aligned_range``, so the box
    starts (nearly) aligned and only has to be translated.
    """
    robot, box = env.scene[robot_cfg.name], env.scene[box_cfg.name]
    dev = env.device
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=dev)
    n = len(env_ids)
    u = lambda rng: torch.empty(n, device=dev).uniform_(*rng)  # noqa: E731

    root = robot.data.root_pos_w.torch[env_ids]
    yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w.torch[env_ids])[2]
    bearing = torch.where(torch.rand(n, device=dev) < rel_out_of_view, u((-math.pi, math.pi)), u(box_bearing))
    d = u(box_distance)
    ang = yaw + bearing
    box_xy = root[:, :2] + d.unsqueeze(1) * torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)
    half_h = 0.5 * box_sizes(env, sizes)[env_ids, 2]
    pos = torch.cat([box_xy, (env.scene.env_origins[env_ids, 2] + half_h + 0.002).unsqueeze(1)], dim=1)
    box_yaw = u((-math.pi, math.pi))
    quat = math_utils.quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), box_yaw)
    box.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1), env_ids=env_ids)
    box.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=env_ids)

    g_ang = ang + u(goal_bearing)
    g = u(goal_distance)
    goal_xy = box_xy + g.unsqueeze(1) * torch.stack([torch.cos(g_ang), torch.sin(g_ang)], dim=1)
    term = env.command_manager.get_term(command_name)
    term.goal_w[env_ids, :2] = goal_xy
    term.goal_w[env_ids, 2] = env.scene.env_origins[env_ids, 2] + 0.01
    goal_yaw = g_ang + u(goal_yaw_offset)
    if aligned_frac > 0.0:
        aligned = torch.rand(n, device=dev) < aligned_frac
        goal_yaw = torch.where(aligned, box_yaw + u((-aligned_range, aligned_range)), goal_yaw)
    term.goal_yaw[env_ids] = goal_yaw


# -- observations ----------------------------------------------------------------------------------


def _yaw_frame(robot):
    pos = robot.data.root_pos_w.torch
    yaw_q = math_utils.yaw_quat(robot.data.root_quat_w.torch)
    return pos, yaw_q


def box_pose_in_robot_frame(env: ManagerBasedEnv, robot_cfg=SceneEntityCfg("robot"), box_cfg=SceneEntityCfg("box")):
    """Box ``(x, y, cos dyaw, sin dyaw)`` in the robot's gravity-aligned frame."""
    robot, box = env.scene[robot_cfg.name], env.scene[box_cfg.name]
    pos, yaw_q = _yaw_frame(robot)
    rel = math_utils.quat_apply_inverse(yaw_q, box.data.root_pos_w.torch - pos)
    dyaw = math_utils.euler_xyz_from_quat(math_utils.quat_mul(math_utils.quat_inv(yaw_q), box.data.root_quat_w.torch))[2]
    return torch.stack([rel[:, 0], rel[:, 1], torch.cos(dyaw), torch.sin(dyaw)], dim=1)


def goal_in_robot_frame(env: ManagerBasedEnv, command_name: str = "box_goal", robot_cfg=SceneEntityCfg("robot")):
    """Goal ``(x, y)`` in the robot's gravity-aligned frame."""
    robot = env.scene[robot_cfg.name]
    pos, yaw_q = _yaw_frame(robot)
    goal = env.command_manager.get_command(command_name)
    return math_utils.quat_apply_inverse(yaw_q, goal - pos)[:, :2]


def box_size_obs(env: ManagerBasedEnv, sizes: Sequence[tuple[float, float, float]]):
    return box_sizes(env, sizes)


# -- rewards / terminations ------------------------------------------------------------------------


def box_goal_distance(env: ManagerBasedRLEnv, command_name: str = "box_goal", box_cfg=SceneEntityCfg("box")):
    box = env.scene[box_cfg.name]
    goal = env.command_manager.get_command(command_name)
    return torch.linalg.norm(box.data.root_pos_w.torch[:, :2] - goal[:, :2], dim=1)


def box_reached_goal(env: ManagerBasedRLEnv, threshold: float, command_name: str = "box_goal"):
    return box_goal_distance(env, command_name) < threshold
