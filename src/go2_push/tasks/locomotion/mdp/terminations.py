# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Geometric ground checks for bodies that share the base with the push plate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _points_height(env: ManagerBasedRLEnv, points_b: torch.Tensor, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Height above the (flat) ground of base-frame points. Shape (num_envs, num_points)."""
    asset = env.scene[asset_cfg.name]
    n, p = env.num_envs, points_b.shape[0]
    quat = asset.data.root_quat_w.torch.unsqueeze(1).expand(n, p, 4).reshape(-1, 4)
    pts = math_utils.quat_apply(quat, points_b.unsqueeze(0).expand(n, p, 3).reshape(-1, 3)).reshape(n, p, 3)
    ground = env.scene.env_origins[:, 2].unsqueeze(1)
    return asset.data.root_pos_w.torch[:, 2].unsqueeze(1) + pts[..., 2] - ground


def trunk_touches_ground(
    env: ManagerBasedRLEnv,
    half_extents: tuple[float, float, float],
    tolerance: float = 0.005,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """True when a bottom corner of the trunk box reaches the ground (a fall).

    Replaces the base contact sensor, which cannot tell the trunk from the push plate
    attached to the same body.
    """
    hx, hy, hz = half_extents
    corners = torch.tensor([[sx * hx, sy * hy, -hz] for sx in (-1, 1) for sy in (-1, 1)], device=env.device)
    return (_points_height(env, corners, asset_cfg) < tolerance).any(dim=1)


def points_near_ground(
    env: ManagerBasedRLEnv,
    points: tuple[tuple[float, float, float], ...],
    clearance: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Number of base-frame points (e.g. the plate's bottom corners) closer than ``clearance`` to the ground."""
    pts = torch.tensor(points, device=env.device)
    return (_points_height(env, pts, asset_cfg) < clearance).float().sum(dim=1)
