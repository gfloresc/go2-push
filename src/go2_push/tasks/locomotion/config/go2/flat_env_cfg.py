# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 flat-ground locomotion environment tracking (vx, vy, wz, h, pitch).

Built on Isaac Lab's ``Isaac-Velocity-Flat-UnitreeGo2`` (stage 1a baseline). Stage 1b adds the
posture command over the full reachable set of the robot; stage 1c reinforces nose-down
(pushing) commands and adds :class:`Go2LocoFlatRealEnvCfg`, the sim-to-real variant. Since
stage 1g the robot pushes with its bare head (no plate or other tool on the robot).
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

from ... import mdp

# Leg kinematics measured in sim with scripts/tools/go2_kinematics.py (thigh = calf = 0.213 m,
# soft knee limits [-2.63, -0.93] rad -> hip-to-foot length 0.108..0.381 m). Margins: 1.5 cm of
# leg travel at each end, 2 cm between trunk and ground, and 2 cm between the chin and the ground.
GO2_POSTURE_LIMITS = mdp.PostureLimitsCfg(
    hip_x=0.1934,
    hip_z=0.0095,
    foot_radius=0.0228,
    leg_min=0.108 + 0.015,
    leg_max=0.381 - 0.015,
    trunk_half_length=0.3762 / 2,
    trunk_half_height=0.114 / 2,
    ground_clearance=0.02,
    head_points=(
        (0.293, -0.060, 0.047),  # chin (LiDAR) sphere
    ),
    head_clearance=0.02,
)
# Base height of the default joint pose under Kp = 25, Kd = 0.5 (measured).
GO2_NOMINAL_HEIGHT = 0.27
# Head collision shapes of the Go2 model in the base frame: camera head (vertical cylinder, radius
# 0.05 m at x 0.285, z -0.035..0.055) and chin with the LiDAR (sphere, radius 0.047 m at x 0.293,
# z -0.06). Front of the head and height span of the region that touches a pushed object.
HEAD_FRONT_X = 0.34
HEAD_Z_RANGE = (-0.10, 0.04)

# Joint order of the policy inputs/outputs (per leg). Fixed explicitly because each physics
# backend orders the articulation differently (Newton per leg, PhysX per joint type); the
# deployment bridge maps this order to the unitree_sdk2 motor indices.
GO2_JOINT_ORDER = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf")]
GO2_JOINTS = SceneEntityCfg("robot", joint_names=GO2_JOINT_ORDER, preserve_order=True)


@configclass
class Go2LocoFlatEnvCfg(UnitreeGo2FlatEnvCfg):
    """Go2 flat-ground locomotion environment with posture commands."""

    def __post_init__(self):
        super().__post_init__()

        # fixed joint order for actions and joint observations
        self.actions.joint_pos.joint_names = GO2_JOINT_ORDER
        self.actions.joint_pos.preserve_order = True
        self.observations.policy.joint_pos.params["asset_cfg"] = GO2_JOINTS
        self.observations.policy.joint_vel.params["asset_cfg"] = GO2_JOINTS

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
            # pushing: nose-down (the head goes down to the object), walk forward or turn
            push_ranges=mdp.PostureVelocityCommandCfg.PushRanges(
                lin_vel_x=(0.0, 0.6),
                lin_vel_y=(-0.2, 0.2),
                ang_vel_z=(-1.0, 1.0),
                base_pitch=(math.radians(3), math.radians(32)),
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
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_(hip|thigh|calf)", "Head_.*"]), "threshold": 1.0},
        )
        # falls: an explicit penalty, and no stepping in place when asked to stand still
        self.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
        self.rewards.feet_air_when_still = RewTerm(
            func=mdp.feet_air_when_still,
            weight=-0.5,
            params={"command_name": "base_velocity", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide,
            weight=-0.1,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )


@configclass
class CriticObsCfg(ObsGroup):
    """Privileged critic observations: noiseless, with the base velocity and height.

    The actor only gets what the Go2 EDU measures in low-level mode (IMU, joint encoders).
    """

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": GO2_JOINTS})
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": GO2_JOINTS})
    actions = ObsTerm(func=mdp.last_action)
    base_height = ObsTerm(func=mdp.base_pos_z)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class Go2LocoFlatRealEnvCfg(Go2LocoFlatEnvCfg):
    """Sim-to-real variant: measurable actor observations, randomized dynamics, delay, pushes and
    a sustained head force that emulates the resistance of a pushed object."""

    def __post_init__(self):
        super().__post_init__()

        # falls: trunk-ground contact checked geometrically (the chin near the ground is kept out by
        # the posture limits and penalized as an undesired head contact, not a fall)
        self.terminations.base_contact = None
        self.terminations.trunk_on_ground = DoneTerm(
            func=mdp.trunk_touches_ground,
            params={"half_extents": (GO2_POSTURE_LIMITS.trunk_half_length, 0.0468, GO2_POSTURE_LIMITS.trunk_half_height)},
        )
        self.terminations.bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70)})
        # Isaac Lab's DC motor model instead of Newton-native actuators: native actuators let the
        # physics run all substeps in one call, so actions are applied once per policy step and the
        # per-substep command delay below would not work (the pushing env needs the same for its
        # 50 Hz low-level loop)
        self.sim.use_newton_actuators = False

        # observations: no base linear velocity for the actor (not measured on the EDU)
        self.observations.policy.base_lin_vel = None
        self.observations.critic = CriticObsCfg()

        # actions: 0-20 ms command latency (0-4 physics steps of 5 ms)
        self.actions.joint_pos = mdp.DelayedJointPositionActionCfg(
            asset_name="robot",
            joint_names=GO2_JOINT_ORDER,
            preserve_order=True,
            scale=0.25,
            use_default_offset=True,
            min_delay=0,
            max_delay=4,
        )

        # dynamics randomization
        # stage 1i: lower floor friction (a front foot slipped into a split in MuJoCo at 0.4)
        self.events.physics_material.params["static_friction_range"] = (0.2, 1.25)
        self.events.physics_material.params["dynamic_friction_range"] = (0.15, 1.0)
        # stage 1i: motor dry friction and rotor inertia (unitree_mujoco: 0.2 N m, 0.01 kg m^2)
        self.events.joint_friction = EventTerm(
            func=mdp.randomize_joint_friction_armature,
            mode="startup",
            params={"friction_range": (0.0, 0.3), "armature_range": (0.005, 0.02), "asset_cfg": SceneEntityCfg("robot")},
        )
        self.events.add_base_mass.params = {
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 2.5),
            "operation": "add",
        }
        self.events.actuator_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "stiffness_distribution_params": (0.8, 1.2),
                "damping_distribution_params": (0.8, 1.2),
                "operation": "scale",
            },
        )
        # resistance of a pushed object on the head (up to a 3 kg box with friction 0.6); the head is
        # rounded, so the reaction has a larger lateral part than on a flat surface
        self.events.head_push_resistance = EventTerm(
            func=mdp.head_push_resistance,
            mode="interval",
            interval_range_s=(2.0, 5.0),
            params={
                "command_name": "base_velocity",
                "force_range": (0.0, 20.0),
                "lateral_ratio": 0.4,
                "contact_x": HEAD_FRONT_X,
                "contact_z_range": HEAD_Z_RANGE,
                "active_prob_nose_down": 0.7,
                "active_prob_other": 0.25,
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            },
        )
        self.events.clear_head_force = EventTerm(
            func=mdp.clear_head_force_when_backing,
            mode="interval",
            interval_range_s=(0.1, 0.1),
            params={"command_name": "base_velocity", "asset_cfg": SceneEntityCfg("robot", body_names="base")},
        )
        # stage 1h: tighter velocity tracking (slow and backward commands were ignored, turning was weak)
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.35
        self.rewards.track_ang_vel_z_exp.params["std"] = 0.35
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        # stage 1i: slow commands so the policy also takes short steps
        self.commands.base_velocity.rel_slow_envs = 0.25
        # pushes every 5-10 s
        self.events.push_robot = EventTerm(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(5.0, 10.0),
            params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
        )


# Foot x in the base frame of the default joint pose: (0.178 - 0.271) / 2 (front and rear legs)
GO2_NOMINAL_STANCE_X = -0.0465
GO2_FEET = SceneEntityCfg("robot", body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)


@configclass
class Go2LocoFlatStanceEnvCfg(Go2LocoFlatRealEnvCfg):
    """Stage 1j: the stance of 1i is corrected after two sideways falls on the real robot.

    On the robot 1i walks with the front feet 18-21 cm apart (nominal 34.5 cm), the rear feet 41-43 cm apart and
    the weight forward; a side swap crossed the front feet. The legs now collide with each other, the stance is
    penalized, and part of the episodes keep swapping the lateral direction.
    """

    def __post_init__(self):
        super().__post_init__()
        # legs collide with each other; more contacts per world than the 35 of the base configuration
        for props in self.scene.robot.spawn.articulation_props:
            if hasattr(props, "self_collision_enabled"):
                props.self_collision_enabled = True
            if hasattr(props, "enabled_self_collisions"):
                props.enabled_self_collisions = True
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 70
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 130
        self.rewards.feet_lateral_stance = RewTerm(
            func=mdp.feet_lateral_stance, weight=-3.0, params={"sep_range": (0.30, 0.38), "asset_cfg": GO2_FEET}
        )
        self.rewards.stance_center_x = RewTerm(
            func=mdp.stance_center_x,
            weight=-4.0,
            params={"command_name": "base_velocity", "nominal_x": GO2_NOMINAL_STANCE_X, "tolerance": 0.01, "asset_cfg": GO2_FEET},
        )
        self.commands.base_velocity.rel_lateral_reversal_envs = 0.25
