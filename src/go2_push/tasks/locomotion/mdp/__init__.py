# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the locomotion task."""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from isaaclab_tasks.core.velocity.mdp import feet_air_time, feet_slide  # noqa: F401

from .actions import DelayedJointPositionAction, DelayedJointPositionActionCfg  # noqa: F401
from .events import clear_head_force_when_backing, head_push_resistance, randomize_joint_friction_armature  # noqa: F401
from .commands import PostureLimitsCfg, PostureVelocityCommand, PostureVelocityCommandCfg, base_pitch, posture_slack  # noqa: F401
from .rewards import (  # noqa: F401
    base_roll_l2,
    feet_air_when_still,
    feet_lateral_stance,
    stance_center_x,
    track_base_height_exp,
    track_base_pitch_exp,
)
from .terminations import points_near_ground, trunk_touches_ground  # noqa: F401
