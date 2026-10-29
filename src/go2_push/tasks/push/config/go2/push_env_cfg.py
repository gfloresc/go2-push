# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 pushing a box to a goal with a plate on its head.

The high-level policy (10 Hz) outputs body commands ``(vx, vy, wz, h, pitch)`` that the frozen
locomotion policy of stage 1 tracks at 50 Hz. Robot dynamics randomization is inherited from
the sim-to-real locomotion environment.
"""

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import MultiAssetSpawnerCfg
from isaaclab.utils import configclass

from go2_push.tasks.locomotion.config.go2.flat_env_cfg import (  # noqa: F401
    GO2_POSTURE_LIMITS,
    PLATE_FRONT_X,
    PLATE_Z_RANGE,
    Go2LocoFlatRealEnvCfg,
)

from ... import mdp

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
# frozen locomotion policy (stage 1, retrained with the chin plate)
LOCOMOTION_POLICY = os.path.join(PROJECT_ROOT, os.environ.get("GO2_LOCO_POLICY", "policies/locomotion/policy.pt"))

# Box family (depth x, width y, height z) [m]; env i gets BOX_SIZES[i % len]
BOX_SIZES = [(dx, dy, dz) for dx in (0.15, 0.25, 0.35) for dy in (0.15, 0.25, 0.40) for dz in (0.10, 0.20, 0.30)]


@configclass
class PushObsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Only quantities measurable on the real robot (the box/goal poses come from perception)."""

        box_pose = ObsTerm(func=mdp.box_pose_in_robot_frame)
        goal = ObsTerm(func=mdp.goal_in_robot_frame)
        box_size = ObsTerm(func=mdp.box_size_obs, params={"sizes": BOX_SIZES})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        last_command = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class PushRewardsCfg:
    """Placeholder for stage 2 (scene validation); the pushing reward is designed in stage 3."""

    box_goal_distance = RewTerm(func=mdp.box_goal_distance, weight=-0.1)


@configclass
class PushTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # contact-based termination would fire on plate-box contacts: use orientation and height
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70)})
    base_too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.09})
    success = DoneTerm(func=mdp.box_reached_goal, params={"threshold": 0.15})


@configclass
class Go2PushFlatEnvCfg(Go2LocoFlatRealEnvCfg):
    """Box pushing on flat ground."""

    def __post_init__(self):
        super().__post_init__()
        loco = Go2LocoFlatRealEnvCfg()
        # replace the locomotion MDP (after the inherited post-init, which edits its terms)
        self.observations = PushObsCfg()
        self.rewards = PushRewardsCfg()
        self.terminations = PushTerminationsCfg()

        # timing: physics 200 Hz, locomotion 50 Hz, pushing policy 10 Hz (the inherited Isaac Lab
        # DC motor model applies actions every physics step, which the 50 Hz low-level loop needs)
        self.decimation = 20
        self.sim.render_interval = 4
        self.episode_length_s = 30.0
        self.scene.env_spacing = 8.0
        self.scene.num_envs = 1024

        # scene: the head plate comes from the locomotion env; add a box
        self.scene.box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            spawn=MultiAssetSpawnerCfg(
                assets_cfg=[
                    sim_utils.CuboidCfg(
                        size=s,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.66, 0.5, 0.32)),
                    )
                    for s in BOX_SIZES
                ],
                random_choice=False,
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.2)),
        )

        # contact forces on the box per robot part: plate (base body), camera head, chin (LiDAR)
        self.scene.box_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            filter_prim_paths_expr=[
                "{ENV_REGEX_NS}/Robot/base",
                "{ENV_REGEX_NS}/Robot/Head_upper",
                "{ENV_REGEX_NS}/Robot/Head_lower",
            ],
            history_length=1,
        )

        # actions: body commands tracked by the frozen locomotion policy
        self.actions.joint_pos = mdp.LocomotionPolicyActionCfg(
            asset_name="robot",
            policy_path=LOCOMOTION_POLICY,
            low_level_decimation=4,
            low_level_actions=loco.actions.joint_pos,
            low_level_observations=loco.observations.policy,
            action_ranges=((-0.3, 0.6), (-0.3, 0.3), (-1.0, 1.0), (0.14, 0.38), (-0.2, 0.6)),
            limits=GO2_POSTURE_LIMITS,
            height_range=(0.136, 0.379),
            lin_vel_x=loco.commands.base_velocity.ranges.lin_vel_x,
            lin_vel_y=loco.commands.base_velocity.ranges.lin_vel_y,
            ang_vel_z=loco.commands.base_velocity.ranges.ang_vel_z,
        )

        # commands: only the box goal (the locomotion command is the action)
        self.commands.base_velocity = None
        self.commands.box_goal = mdp.BoxGoalCommandCfg(debug_vis=True)

        # events: locomotion-specific disturbances off; box randomization and placement
        self.events.head_push_resistance = None
        self.events.push_robot = None
        self.events.reset_base.params["pose_range"] = {"yaw": (-math.pi, math.pi)}
        self.events.box_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("box"), "mass_distribution_params": (0.3, 3.0), "operation": "abs"},
        )
        self.events.box_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("box"),
                "static_friction_range": (0.3, 0.8),
                "dynamic_friction_range": (0.25, 0.7),
                "restitution_range": (0.0, 0.0),
                "num_buckets": 32,
            },
        )
        self.events.reset_box_and_goal = EventTerm(
            func=mdp.reset_box_and_goal,
            mode="reset",
            params={
                "sizes": BOX_SIZES,
                "box_distance": (0.7, 1.5),
                "box_bearing": (-math.radians(30), math.radians(30)),
                "rel_out_of_view": 0.2,
                "goal_distance": (1.0, 3.0),
                "goal_bearing": (-math.radians(60), math.radians(60)),
            },
        )
        self.curriculum.terrain_levels = None
