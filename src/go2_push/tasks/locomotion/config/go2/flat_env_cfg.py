# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 flat-ground locomotion environment tracking (vx, vy, wz, h, pitch).

Built on Isaac Lab's ``Isaac-Velocity-Flat-UnitreeGo2`` (stage 1a baseline). Stage 1b adds the
posture command over the full reachable set of the robot.
"""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

from ... import mdp

# Leg kinematics measured in sim with scripts/tools/go2_kinematics.py (thigh = calf = 0.213 m,
# soft knee limits [-2.63, -0.93] rad -> hip-to-foot length 0.108..0.381 m). Margins: 1.5 cm of
# leg travel at each end and 2 cm between trunk and ground.
GO2_POSTURE_LIMITS = mdp.PostureLimitsCfg(
    hip_x=0.1934,
    hip_z=0.0095,
    foot_radius=0.0228,
    leg_min=0.108 + 0.015,
    leg_max=0.381 - 0.015,
    trunk_half_length=0.3762 / 2,
    trunk_half_height=0.114 / 2,
    ground_clearance=0.02,
)
# Base height of the default joint pose under Kp = 25, Kd = 0.5 (measured).
GO2_NOMINAL_HEIGHT = 0.27


@configclass
class Go2LocoFlatEnvCfg(UnitreeGo2FlatEnvCfg):
    """Go2 flat-ground locomotion environment with posture commands."""

    def __post_init__(self):
        super().__post_init__()

        # commands: (vx, vy, wz, h, pitch); yaw rate is commanded directly (no heading control)
        self.commands.base_velocity = mdp.PostureVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(4.0, 8.0),
            rel_standing_envs=0.1,
            heading_command=False,
            debug_vis=True,
            ranges=mdp.PostureVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.5, 1.0),
                lin_vel_y=(-0.5, 0.5),
                ang_vel_z=(-1.0, 1.0),
                base_height=(0.10, 0.40),
                base_pitch=(-0.8, 0.8),
            ),
            limits=GO2_POSTURE_LIMITS,
            nominal_height=GO2_NOMINAL_HEIGHT,
        )

        # rewards: posture tracking replaces the fixed-height and level-body terms
        self.rewards.base_height_l2 = None
        self.rewards.flat_orientation_l2 = None
        self.rewards.track_base_height_exp = RewTerm(
            func=mdp.track_base_height_exp, weight=1.0, params={"command_name": "base_velocity", "std": 0.04}
        )
        self.rewards.track_base_pitch_exp = RewTerm(
            func=mdp.track_base_pitch_exp, weight=1.0, params={"command_name": "base_velocity", "std": math.radians(6)}
        )
        self.rewards.base_roll_l2 = RewTerm(func=mdp.base_roll_l2, weight=-2.5)
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_(hip|thigh|calf)"), "threshold": 1.0},
        )
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.1,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )
