# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""High-level action: body commands executed by the frozen locomotion policy."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg, ObservationGroupCfg, ObservationManager
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.assets import check_file_path, read_file

from go2_push.tasks.locomotion.mdp import PostureLimitsCfg, posture_slack

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def clip_to_reachable(cmd: torch.Tensor, cfg: LocomotionPolicyActionCfg) -> torch.Tensor:
    """Clip ``(vx, vy, wz, h, pitch)`` to what the locomotion policy was trained on.

    The posture is pulled toward level until it is reachable (pitch shrinks first, then the
    height is clamped), and the velocities are limited with the same slack rule used in training.
    """
    out = cmd.clone()
    out[:, 3] = out[:, 3].clamp(*cfg.height_range)
    # shrink |pitch| until reachable (bisection on the pitch scale)
    lo = torch.zeros_like(out[:, 4])
    hi = torch.ones_like(out[:, 4])
    ok_full = posture_slack(out[:, 3], out[:, 4], cfg.limits) >= 0.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        ok = posture_slack(out[:, 3], mid * out[:, 4], cfg.limits) >= 0.0
        lo = torch.where(ok, mid, lo)
        hi = torch.where(ok, hi, mid)
    out[:, 4] = torch.where(ok_full, out[:, 4], lo * out[:, 4])
    scale = (posture_slack(out[:, 3], out[:, 4], cfg.limits) / cfg.full_speed_slack).clamp(0.0, 1.0)
    for i, (rng, s) in enumerate(((cfg.lin_vel_x, scale), (cfg.lin_vel_y, scale))):
        out[:, i] = torch.maximum(torch.minimum(out[:, i], rng[1] * s), rng[0] * s)
    yaw_scale = cfg.min_yaw_scale + (1.0 - cfg.min_yaw_scale) * scale
    out[:, 2] = torch.maximum(torch.minimum(out[:, 2], cfg.ang_vel_z[1] * yaw_scale), cfg.ang_vel_z[0] * yaw_scale)
    return out


class LocomotionPolicyAction(ActionTerm):
    """Body commands ``(vx, vy, wz, h, pitch)`` tracked by a frozen locomotion policy.

    The raw action is in ``[-1, 1]^5`` and is mapped affinely to :attr:`LocomotionPolicyActionCfg.action_ranges`,
    then clipped to the reachable set. The locomotion policy runs every ``low_level_decimation``
    physics steps (50 Hz) and drives the joint action term it was trained with.
    """

    cfg: LocomotionPolicyActionCfg

    def __init__(self, cfg: LocomotionPolicyActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        if not check_file_path(cfg.policy_path):
            raise FileNotFoundError(f"Policy file '{cfg.policy_path}' does not exist.")
        self.policy = torch.jit.load(read_file(cfg.policy_path)).to(env.device).eval()
        self._raw_actions = torch.zeros(self.num_envs, 5, device=self.device)
        self._commands = torch.zeros(self.num_envs, 5, device=self.device)
        rng = torch.tensor(cfg.action_ranges, device=self.device)
        self._lo, self._hi = rng[:, 0], rng[:, 1]
        self._low_level_action_term: ActionTerm = instantiate(cfg.low_level_actions, env)
        self.low_level_actions = torch.zeros(self.num_envs, self._low_level_action_term.action_dim, device=self.device)

        def last_action():
            if hasattr(env, "episode_length_buf"):
                self.low_level_actions[env.episode_length_buf == 0, :] = 0
            return self.low_level_actions

        obs_cfg = cfg.low_level_observations
        obs_cfg.actions.func = lambda dummy_env: last_action()
        obs_cfg.actions.params = dict()
        obs_cfg.velocity_commands.func = lambda dummy_env: self._commands
        obs_cfg.velocity_commands.params = dict()
        self._low_level_obs_manager = ObservationManager({"ll_policy": obs_cfg}, env)
        self._counter = 0

    @property
    def action_dim(self) -> int:
        return 5

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Body commands after mapping and clipping, ``(vx, vy, wz, h, pitch)``."""
        return self._commands

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        cmd = self._lo + 0.5 * (actions.clamp(-1.0, 1.0) + 1.0) * (self._hi - self._lo)
        self._commands[:] = clip_to_reachable(cmd, self.cfg)

    def apply_actions(self):
        if self._counter % self.cfg.low_level_decimation == 0:
            obs = self._low_level_obs_manager.compute_group("ll_policy")
            with torch.inference_mode():
                self.low_level_actions[:] = self.policy(obs)
            self._low_level_action_term.process_actions(self.low_level_actions)
            self._counter = 0
        self._low_level_action_term.apply_actions()
        self._counter += 1

    def reset(self, env_ids=None) -> None:
        self._low_level_action_term.reset(env_ids)

    def commands_to_actions(self, cmd: torch.Tensor) -> torch.Tensor:
        """Inverse of the affine map, for scripted controllers that think in body commands."""
        return (2.0 * (cmd - self._lo) / (self._hi - self._lo) - 1.0).clamp(-1.0, 1.0)


@configclass
class LocomotionPolicyActionCfg(ActionTermCfg):
    """Configuration for :class:`LocomotionPolicyAction`."""

    class_type: type = LocomotionPolicyAction
    asset_name: str = "robot"
    policy_path: str = MISSING
    """Exported TorchScript locomotion policy (``exported/policy.pt``)."""
    low_level_decimation: int = 4
    low_level_actions: ActionTermCfg = MISSING
    low_level_observations: ObservationGroupCfg = MISSING
    action_ranges: tuple = MISSING
    """``((vx_min, vx_max), (vy..), (wz..), (h..), (pitch..))`` mapped from ``[-1, 1]``."""
    # training distribution of the locomotion policy (used for clipping)
    limits: PostureLimitsCfg = MISSING
    height_range: tuple[float, float] = MISSING
    lin_vel_x: tuple[float, float] = MISSING
    lin_vel_y: tuple[float, float] = MISSING
    ang_vel_z: tuple[float, float] = MISSING
    full_speed_slack: float = 0.025
    min_yaw_scale: float = 0.3
