# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Posture-tracking reward terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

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
