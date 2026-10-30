# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Disturbances that prepare the locomotion policy for pushing objects with its head."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def head_push_resistance(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    force_range: tuple[float, float],
    lateral_ratio: float,
    contact_x: float,
    contact_z_range: tuple[float, float],
    active_prob_nose_down: float,
    active_prob_other: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base"),
):
    """Hold a sustained resistive force on the head, as a pushed object would.

    Body frame (reaction against the head front, plus friction and a lateral part):
    ``Fx = -U(force_range)``, ``Fy = U(-lateral_ratio, lateral_ratio) * |Fx|``, applied at
    ``(contact_x, 0, U(contact_z_range))`` from the base CoM. The force stays until the next call
    (interval event). It is active more often for nose-down (pushing) commands.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=asset.device)
    n = len(env_ids)
    pitch_cmd = env.command_manager.get_command(command_name)[env_ids, 4]
    prob = torch.where(pitch_cmd > 0.08, active_prob_nose_down, active_prob_other)
    active = torch.rand(n, device=asset.device) < prob

    fx = -torch.empty(n, device=asset.device).uniform_(*force_range) * active
    fy = torch.empty(n, device=asset.device).uniform_(-lateral_ratio, lateral_ratio) * fx.abs()
    forces = torch.stack([fx, fy, torch.zeros_like(fx)], dim=1).unsqueeze(1)
    positions = torch.zeros(n, 1, 3, device=asset.device)
    positions[:, 0, 0] = contact_x
    positions[:, 0, 2] = torch.empty(n, device=asset.device).uniform_(*contact_z_range)
    asset.permanent_wrench_composer.set_forces_and_torques_index(
        forces=forces,
        torques=torch.zeros_like(forces),
        positions=positions,
        body_ids=asset_cfg.body_ids,
        env_ids=env_ids,
        is_global=False,
    )


def clear_head_force_when_backing(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base"),
):
    """Remove the head resistance while the command walks backward: an object never pulls the head."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=asset.device)
    backing = env.command_manager.get_command(command_name)[env_ids, 0] < 0.0
    ids = env_ids[backing]
    if len(ids) == 0:
        return
    zeros = torch.zeros(len(ids), 1, 3, device=asset.device)
    asset.permanent_wrench_composer.set_forces_and_torques_index(
        forces=zeros, torques=zeros, positions=zeros, body_ids=asset_cfg.body_ids, env_ids=ids, is_global=False
    )


def randomize_joint_friction_armature(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    friction_range: tuple[float, float],
    armature_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Sample dry joint friction [N m] and armature [kg m^2] per joint (startup).

    Newton applies the friction as an absolute torque (MuJoCo ``frictionloss``); unlike
    ``randomize_joint_parameters`` this leaves the viscous friction untouched. PhysX reads the same
    value as a unitless coefficient, so disable this term for PhysX checks.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=asset.device)
    shape = (len(env_ids), asset.num_joints)
    friction = torch.empty(shape, device=asset.device).uniform_(*friction_range)
    armature = torch.empty(shape, device=asset.device).uniform_(*armature_range)
    asset.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=friction, env_ids=env_ids)
    asset.write_joint_armature_to_sim_index(armature=armature, env_ids=env_ids)
