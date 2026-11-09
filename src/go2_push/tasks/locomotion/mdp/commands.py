# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Body command (vx, vy, wz, h, pitch) for the locomotion policy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass, index_fill_

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@configclass
class PostureLimitsCfg:
    """Sagittal-plane model of the reachable body posture (feet under the hips, flat ground).

    Each hip-to-foot leg length must stay inside ``[leg_min, leg_max]`` and the trunk box must
    stay above the ground by ``ground_clearance``. The margins are already included in the
    values given here.
    """

    hip_x: float = MISSING
    """Longitudinal hip offset from the base origin [m]."""
    hip_z: float = MISSING
    """Vertical hip offset from the base origin [m]."""
    foot_radius: float = MISSING
    """Foot sphere radius [m]."""
    leg_min: float = MISSING
    """Shortest allowed hip-to-foot-center distance [m]."""
    leg_max: float = MISSING
    """Longest allowed hip-to-foot-center distance [m]."""
    trunk_half_length: float = MISSING
    """Half length of the trunk collision box [m]."""
    trunk_half_height: float = MISSING
    """Half height of the trunk collision box [m]."""
    ground_clearance: float = MISSING
    """Minimum trunk-to-ground distance [m]."""
    head_points: tuple[tuple[float, float, float], ...] = ()
    """Low points of the head, ``(x, z, radius)`` in the base frame [m]."""
    head_clearance: float = 0.0
    """Minimum distance [m] from the head points to the ground (protects the LiDAR)."""


def posture_slack(h: torch.Tensor, pitch: torch.Tensor, limits: PostureLimitsCfg) -> torch.Tensor:
    """Distance [m] from a posture (base height, pitch) to the reachable-set boundary.

    Negative values are unreachable. Pitch is positive nose-down.
    """
    s, c = torch.sin(pitch), torch.cos(pitch)
    slack = []
    for x in (limits.hip_x, -limits.hip_x):
        leg = h - x * s + limits.hip_z * c - limits.foot_radius
        slack += [leg - limits.leg_min, limits.leg_max - leg]
    for x in (limits.trunk_half_length, -limits.trunk_half_length):
        slack.append(h - x * s - limits.trunk_half_height * c - limits.ground_clearance)
    for x, z, r in limits.head_points:
        slack.append(h - x * s + z * c - r - limits.head_clearance)
    return torch.stack(slack, dim=-1).min(dim=-1).values


class PostureVelocityCommand(UniformVelocityCommand):
    """Velocity command extended with a body posture: ``(vx, vy, wz, h, pitch)`` in the base frame.

    The posture is sampled uniformly over the reachable set described by
    :class:`PostureLimitsCfg`. Near the boundary the legs have no travel left to step, so the
    sampled velocities are scaled down with the posture slack.
    """

    cfg: PostureVelocityCommandCfg

    def __init__(self, cfg: PostureVelocityCommandCfg, env: ManagerBasedEnv):
        cfg.element_names = cfg.element_names or ["lin_vel_x", "lin_vel_y", "ang_vel_z", "base_height", "base_pitch"]
        super().__init__(cfg, env)
        self.command_b = torch.zeros(self.num_envs, 5, device=self.device)
        # the parent class writes velocities through this view
        self.vel_command_b = self.command_b[:, :3]
        self.command_b[:, 3] = cfg.nominal_height
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_pitch"] = torch.zeros(self.num_envs, device=self.device)
        self._error_h_sum = torch.zeros(self.num_envs, device=self.device)
        self._error_pitch_sum = torch.zeros(self.num_envs, device=self.device)
        self._reversal = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._reversal_sign = torch.ones(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """The desired ``(vx, vy, wz, h, pitch)`` command. Shape is (num_envs, 5)."""
        return self.command_b

    def _update_metrics(self):
        super()._update_metrics()
        self._error_h_sum += torch.abs(self.command_b[:, 3] - self.robot.data.root_pos_w.torch[:, 2])
        self._error_pitch_sum += torch.abs(self.command_b[:, 4] - base_pitch(self.robot))

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        ids = slice(None) if env_ids is None else env_ids
        denom = self._step_count[ids].clamp_min(1.0)
        self.metrics["error_height"][ids] = self._error_h_sum[ids] / denom
        self.metrics["error_pitch"][ids] = self._error_pitch_sum[ids] / denom
        index_fill_(self._error_h_sum, ids, 0.0)
        index_fill_(self._error_pitch_sum, ids, 0.0)
        self._reversal[ids] = torch.rand_like(self._reversal[ids], dtype=torch.float) < self.cfg.rel_lateral_reversal_envs
        return super().reset(env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        n = self.command_b[env_ids].shape[0]
        h_rng, p_rng = self.cfg.ranges.base_height, self.cfg.ranges.base_pitch
        h = torch.full((n,), self.cfg.nominal_height, device=self.device)
        pitch = torch.zeros(n, device=self.device)
        # pushing commands: nose-down posture with forward motion or turning in place
        push = torch.rand(n, device=self.device) < self.cfg.rel_push_envs
        p_lo = torch.where(push, self.cfg.push_ranges.base_pitch[0], p_rng[0])
        p_hi = torch.where(push, self.cfg.push_ranges.base_pitch[1], p_rng[1])
        # rejection sampling: uniform over the reachable set
        pending = torch.ones(n, dtype=torch.bool, device=self.device)
        for _ in range(self.cfg.max_sampling_tries):
            h_try = torch.empty(n, device=self.device).uniform_(*h_rng)
            p_try = p_lo + (p_hi - p_lo) * torch.rand(n, device=self.device)
            ok = pending & (posture_slack(h_try, p_try, self.cfg.limits) >= 0.0)
            h = torch.where(ok, h_try, h)
            pitch = torch.where(ok, p_try, pitch)
            pending &= ~ok
        # a fraction of the other commands keep the nominal posture
        nominal = ~push & (torch.rand(n, device=self.device) < self.cfg.rel_nominal_posture_envs)
        h = torch.where(nominal, torch.full_like(h, self.cfg.nominal_height), h)
        pitch = torch.where(nominal, torch.zeros_like(pitch), pitch)
        vel = self.command_b[env_ids, :3]
        pr = self.cfg.push_ranges
        push_vel = torch.stack(
            [
                torch.empty(n, device=self.device).uniform_(*pr.lin_vel_x),
                torch.empty(n, device=self.device).uniform_(*pr.lin_vel_y),
                torch.empty(n, device=self.device).uniform_(*pr.ang_vel_z),
            ],
            dim=1,
        )
        turn_in_place = torch.rand(n, device=self.device) < self.cfg.rel_turn_in_place
        push_vel[:, :2] *= (~turn_in_place).unsqueeze(1)
        vel = torch.where(push.unsqueeze(1), push_vel, vel)
        # slow commands (short steps), otherwise rare once scaled by the posture slack
        slow = ~push & (torch.rand(n, device=self.device) < self.cfg.rel_slow_envs)
        slow_scale = torch.empty(n, device=self.device).uniform_(*self.cfg.slow_scale_range)
        vel = torch.where(slow.unsqueeze(1), vel * slow_scale.unsqueeze(1), vel)
        # lateral reversals: these envs swap sides at every resample, half of them in the nominal posture and the
        # rest in the sampled one (the pushing policy moves sideways while crouched), some with a forward component
        rev = self._reversal[env_ids]
        if rev.any():
            self._reversal_sign[env_ids] = -self._reversal_sign[env_ids]
            keep_nominal = rev & (torch.rand(n, device=self.device) < 0.5)
            h = torch.where(keep_nominal, torch.full_like(h, self.cfg.nominal_height), h)
            pitch = torch.where(keep_nominal, torch.zeros_like(pitch), pitch)
            vy = self._reversal_sign[env_ids] * torch.empty(n, device=self.device).uniform_(*self.cfg.reversal_speed_range)
            vx = torch.empty(n, device=self.device).uniform_(0.0, 0.6) * (torch.rand(n, device=self.device) < 0.5)
            vel = torch.where(rev.unsqueeze(1), torch.stack([vx, vy, torch.zeros_like(vx)], dim=1), vel)
            period = torch.empty(n, device=self.device).uniform_(*self.cfg.reversal_period_range)
            self.time_left[env_ids] = torch.where(rev, period, self.time_left[env_ids])
        # scale velocities down near the boundary of the reachable set
        scale = (posture_slack(h, pitch, self.cfg.limits) / self.cfg.full_speed_slack).clamp(0.0, 1.0)
        vel[:, :2] *= scale.unsqueeze(1)
        vel[:, 2] *= self.cfg.min_yaw_scale + (1.0 - self.cfg.min_yaw_scale) * scale
        self.command_b[env_ids, :3] = vel
        self.command_b[env_ids, 3] = h
        self.command_b[env_ids, 4] = pitch


def base_pitch(robot) -> torch.Tensor:
    """Base pitch [rad] from the projected gravity, positive nose-down (as an IMU would report)."""
    return torch.asin(robot.data.projected_gravity_b.torch[:, 0].clamp(-1.0, 1.0))


@configclass
class PostureVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for :class:`PostureVelocityCommand`."""

    class_type: type = PostureVelocityCommand

    @configclass
    class Ranges(UniformVelocityCommandCfg.Ranges):
        """Sampling bounds. The posture is further restricted to the reachable set."""

        base_height: tuple[float, float] = MISSING
        """Bounding range for the base height command [m]."""
        base_pitch: tuple[float, float] = MISSING
        """Bounding range for the pitch command [rad], positive nose-down."""

    @configclass
    class PushRanges:
        """Command ranges used for pushing (nose-down) commands."""

        lin_vel_x: tuple[float, float] = MISSING
        lin_vel_y: tuple[float, float] = MISSING
        ang_vel_z: tuple[float, float] = MISSING
        base_pitch: tuple[float, float] = MISSING
        """Pitch range [rad], positive nose-down; height is sampled over the reachable set."""

    ranges: Ranges = MISSING
    push_ranges: PushRanges = MISSING
    rel_push_envs: float = 0.4
    """Probability of a pushing command (nose-down posture, forward motion or turning)."""
    rel_turn_in_place: float = 0.3
    """Within pushing commands, probability of turning in place (zero linear velocity)."""
    limits: PostureLimitsCfg = MISSING
    nominal_height: float = MISSING
    """Base height of the nominal standing posture [m]."""
    rel_nominal_posture_envs: float = 0.15
    """Probability of commanding the nominal posture."""
    rel_slow_envs: float = 0.0
    """Fraction of non-pushing envs whose velocities are scaled by :attr:`slow_scale_range`."""
    slow_scale_range: tuple[float, float] = (0.1, 0.5)
    """Scale range for slow commands."""
    rel_lateral_reversal_envs: float = 0.0
    """Fraction of episodes that keep swapping the lateral direction."""
    reversal_period_range: tuple[float, float] = (1.0, 2.0)
    """Time between side swaps [s]."""
    reversal_speed_range: tuple[float, float] = (0.2, 0.5)
    """Lateral speed of the side swaps [m/s]."""
    full_speed_slack: float = 0.025
    """Posture slack [m] above which the full velocity range is allowed."""
    min_yaw_scale: float = 0.3
    """Fraction of the yaw-rate range kept at the reachable-set boundary."""
    max_sampling_tries: int = 20
