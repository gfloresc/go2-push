# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Posture-tracking reward terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .commands import base_pitch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_base_height_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of the base height command (flat ground) with an exponential kernel."""
    asset = env.scene[asset_cfg.name]
    error = env.command_manager.get_command(command_name)[:, 3] - asset.data.root_pos_w.torch[:, 2]
    return torch.exp(-torch.square(error) / std**2)


def track_base_pitch_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of the base pitch command with an exponential kernel."""
    asset = env.scene[asset_cfg.name]
    error = env.command_manager.get_command(command_name)[:, 4] - base_pitch(asset)
    return torch.exp(-torch.square(error) / std**2)


def base_roll_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize base roll (lateral component of the projected gravity); pitch is commanded."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.projected_gravity_b.torch[:, 1])


def _feet_in_yaw_frame(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Feet relative to the base in the yaw-aligned frame (body tilt does not move them), shape (n, feet, 3)."""
    asset = env.scene[asset_cfg.name]
    rel = asset.data.body_pos_w.torch[:, asset_cfg.body_ids] - asset.data.root_pos_w.torch.unsqueeze(1)
    q = yaw_quat(asset.data.root_quat_w.torch).unsqueeze(1).expand(-1, rel.shape[1], -1)
    return quat_apply_inverse(q.reshape(-1, 4), rel.reshape(-1, 3)).reshape(rel.shape)


def feet_lateral_stance(env: ManagerBasedRLEnv, sep_range: tuple[float, float], asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Distance [m] by which the left-right separation of the front and rear feet leaves ``sep_range``.

    ``asset_cfg`` lists the feet in the order FL, FR, RL, RR. The real robot fell with the front feet crossed and
    the rear feet wide open; a one-sided limit made the policy open the front feet too much and close the rear ones.
    """
    y = _feet_in_yaw_frame(env, asset_cfg)[..., 1]
    sep = torch.stack((y[:, 0] - y[:, 1], y[:, 2] - y[:, 3]), dim=1)
    return ((sep_range[0] - sep).clamp_min(0.0) + (sep - sep_range[1]).clamp_min(0.0)).sum(dim=1)


def stance_center_x(
    env: ManagerBasedRLEnv, command_name: str, nominal_x: float, tolerance: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Distance [m] of the mean foot position from the nominal one along x, in the nominal posture only.

    Without it the policy leans forward over feet tucked under the body. Pushing postures are left free, since
    leaning into the object is useful there.
    """
    center = _feet_in_yaw_frame(env, asset_cfg)[..., 0].mean(dim=1)
    pitch_cmd = env.command_manager.get_command(command_name)[:, 4]
    return ((center - nominal_x).abs() - tolerance).clamp_min(0.0) * (pitch_cmd.abs() < 0.1)


def feet_air_when_still(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float = 0.05
) -> torch.Tensor:
    """Penalize feet off the ground while the velocity command is (near) zero.

    Without it the policy keeps trotting in place, which is where it loses its lateral balance.
    Posture changes are still possible with all feet on the ground.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    in_air = forces.norm(dim=-1).max(dim=1)[0] < 1.0
    command = env.command_manager.get_command(command_name)
    still = (torch.linalg.norm(command[:, :2], dim=1) < threshold) & (command[:, 2].abs() < threshold)
    return in_air.float().sum(dim=1) * still
