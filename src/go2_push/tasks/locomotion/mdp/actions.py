# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Joint position action with a randomized command delay."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    """Joint position targets that reach the PD controllers a few physics steps late.

    Each environment draws a delay, in physics steps, at every reset. During the first ``delay``
    physics steps after a new policy action, the previous target is still applied. This models
    the latency between the policy and the motors on the real robot (communication, inference)
    independently of the physics backend.
    """

    cfg: DelayedJointPositionActionCfg

    def __init__(self, cfg: DelayedJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._substep = 0
        self._prev_target = self._offset.clone()

    def process_actions(self, actions: torch.Tensor):
        self._prev_target = self.processed_actions.clone()
        super().process_actions(actions)
        self._substep = 0

    def apply_actions(self):
        late = (self._substep < self._delay).unsqueeze(1)
        target = torch.where(late, self._prev_target, self.processed_actions)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        # the first delayed substeps of a new episode hold the zero-action target, not the last one
        self._processed_actions[ids] = self._offset[ids]
        n = self._delay[ids].shape[0]
        self._delay[ids] = torch.randint(
            self.cfg.min_delay, self.cfg.max_delay + 1, (n,), dtype=torch.long, device=self.device
        )


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for :class:`DelayedJointPositionAction`."""

    class_type: type = DelayedJointPositionAction
    min_delay: int = 0
    """Minimum delay [physics steps]."""
    max_delay: int = 0
    """Maximum delay [physics steps]."""
