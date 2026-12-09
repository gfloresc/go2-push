# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 pushing a box to a goal with its bare head (camera head and chin).

The high-level policy (10 Hz) outputs body commands ``(vx, vy, wz, h, pitch)`` that the frozen
locomotion policy of stage 1 tracks at 50 Hz. Robot dynamics randomization is inherited from
the sim-to-real locomotion environment.
"""

import math
import os
import random

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import MultiAssetSpawnerCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from go2_push.tasks.locomotion.config.go2.flat_env_cfg import (  # noqa: F401
    GO2_POSTURE_LIMITS,
    HEAD_FRONT_X,
    Go2LocoFlatRealEnvCfg,
)

from ... import mdp

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 6))
# frozen locomotion policy (stage 1, bare head)
LOCOMOTION_POLICY = os.path.join(PROJECT_ROOT, os.environ.get("GO2_LOCO_POLICY", "policies/locomotion/policy.pt"))

# Box family (depth x, width y, height z) [m]; env i gets BOX_SIZES[i % len]
BOX_SIZES = [(dx, dy, dz) for dx in (0.15, 0.25, 0.35) for dy in (0.15, 0.25, 0.40) for dz in (0.10, 0.20, 0.30)]
# Stage 3h: the boxes at hand (52x31x21 pushed on its 31 cm face, 23x23x9) plus 94 random sizes, fixed seed
REAL_BOX_SIZES = [(0.52, 0.31, 0.21), (0.23, 0.23, 0.09)]
_rng = random.Random(0)
BOX_SIZES_WIDE = REAL_BOX_SIZES + [
    (round(_rng.uniform(0.15, 0.60), 3), round(_rng.uniform(0.15, 0.60), 3), round(_rng.uniform(0.08, 0.35), 3)) for _ in range(94)
]
# RealSense on the Mid-360 cage (measured 2026-11-08): lens 12.7 cm behind the nose, 0.51 m above the floor
# with the trunk at ~0.33 m (factory stand), tilted 32 deg down from the trunk
REALSENSE_X, REALSENSE_Z = HEAD_FRONT_X - 0.127, 0.18


@configclass
class PushObsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Only what the real robot would have: the box from the camera (noise, delay, field of view),
        the goal from the map and odometry, and proprioception. No box mass or friction."""

        box = ObsTerm(func=mdp.perceived_box_pose)
        goal = ObsTerm(func=mdp.goal_pose_in_robot_frame)
        box_size = ObsTerm(func=mdp.box_size_obs, params={"sizes": BOX_SIZES})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.03, n_max=0.03))
        last_command = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged: the true box state (pose, velocity, mass, head force) plus the policy inputs."""

        box_true = ObsTerm(func=mdp.box_state_privileged)
        box = ObsTerm(func=mdp.perceived_box_pose)
        goal = ObsTerm(func=mdp.goal_pose_in_robot_frame)
        box_size = ObsTerm(func=mdp.box_size_obs, params={"sizes": BOX_SIZES})
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        last_command = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class PushRewardsCfg:
    """Bring the box to the goal as fast as possible without losing it, tipping it or falling."""

    # task
    box_progress = RewTerm(func=mdp.box_progress, weight=4.0)
    success = RewTerm(func=mdp.success_bonus, weight=10.0, params={"time_bonus": 1.0})
    time = RewTerm(func=mdp.is_alive, weight=-0.5)
    # shaping
    approach = RewTerm(func=mdp.robot_box_approach, weight=1.0, params={"head_x": HEAD_FRONT_X})
    centered = RewTerm(func=mdp.box_centered_on_head, weight=0.5, params={"head_x": HEAD_FRONT_X})
    # penalties
    failure = RewTerm(
        func=mdp.is_terminated_term, weight=-200.0, params={"term_keys": ["bad_orientation", "base_too_low", "box_tipped"]}
    )
    # push with the head only: no trunk or front-leg contacts with the box
    body_contact = RewTerm(func=mdp.box_body_contact, weight=-2.0)
    command_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.05)


@configclass
class PushTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # falls from orientation and height (the base contact sensor is not used)
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70)})
    base_too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.09})
    box_tipped = DoneTerm(func=mdp.box_tipped)
    # stage 3a: position only; stage 3b adds yaw_threshold
    success = DoneTerm(func=mdp.box_at_goal, params={"pos_threshold": 0.15})


@configclass
class PushCurriculumCfg:
    goal_distance = CurrTerm(func=mdp.goal_distance_curriculum)


def round_robin_clones(weights, num_clones):
    """Env i gets box asset i % N, as the task assumes (mdp.box_sizes). The Isaac Lab default (``sequential``) gives
    contiguous blocks (env i gets floor(i N / num_envs)), so with several sizes the spawned box of most envs was not
    the size used for the observations, the simulated tags and the goal (found 2026-12-09, stages 3h-3q)."""
    import numpy as np

    return np.arange(num_clones) % len(weights)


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
        self.curriculum = PushCurriculumCfg()

        # timing: physics 200 Hz, locomotion 50 Hz, pushing policy 10 Hz (the inherited Isaac Lab
        # DC motor model applies actions every physics step, which the 50 Hz low-level loop needs)
        self.decimation = 20
        self.sim.render_interval = 4
        self.episode_length_s = 30.0
        self.scene.env_spacing = 8.0
        self.scene.num_envs = 1024
        self.scene.clone_cfg.clone_strategy = round_robin_clones

        # scene: add a box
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

        # contact forces on the box from the head (allowed) and from the trunk and front legs
        # (penalized), one sensor per group: Newton orders the filter columns by body index, not by
        # the order of the expressions, so only sums or maxima over a sensor are backend-independent
        self.scene.box_contact_head = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{b}" for b in mdp.BOX_PUSH_PARTS],
            history_length=1,
        )
        self.scene.box_contact_body = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{b}" for b in mdp.BOX_BODY_PARTS],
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
        self.commands.box_goal = mdp.BoxGoalCommandCfg(sizes=BOX_SIZES, debug_vis=True)

        # events: locomotion-specific disturbances off; box randomization and placement
        self.events.head_push_resistance = None
        self.events.push_robot = None
        self.events.clear_head_force = None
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
                "rel_out_of_view": 0.0,  # grown by the curriculum up to 0.2
                "goal_distance": (0.8, 1.2),  # upper bound grown by the curriculum up to 3 m
                "goal_bearing": (-math.radians(60), math.radians(60)),
            },
        )


@configclass
class Go2PushPoseFlatEnvCfg(Go2PushFlatEnvCfg):
    """Stage 3b: box to a goal position AND orientation, preferring a comfortable body height.

    Starts from the stage-3a policy (same observations and actions) at the final goal-distance
    difficulty; a curriculum tightens the yaw tolerance (45 -> 15 deg) and widens the goal yaw.
    """

    def __post_init__(self):
        super().__post_init__()
        ev = self.events.reset_box_and_goal.params
        ev["goal_distance"], ev["rel_out_of_view"] = (0.8, 3.0), 0.2
        self.curriculum = PushPoseCurriculumCfg()
        self.terminations.success.params["yaw_threshold"] = math.radians(45.0)
        self.rewards.yaw_progress = RewTerm(func=mdp.box_yaw_progress, weight=1.0)
        self.rewards.low_posture = RewTerm(func=mdp.low_posture_cost, weight=-300.0, params={"h_ref": 0.22})
        self.episode_length_s = 40.0


@configclass
class PushPoseCurriculumCfg:
    goal_yaw = CurrTerm(func=mdp.goal_yaw_curriculum)


@configclass
class Go2PushPreciseFlatEnvCfg(Go2PushPoseFlatEnvCfg):
    """Stage 3c: pushing with the bare head, tighter goal tolerances and a stronger push for speed.

    Starts from the stage-3b policy (same observations and actions) with the goal yaw already
    in +-180 deg; the curriculum tightens the tolerances from 15 cm / 15 deg to 10 cm / 8 deg.
    """

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.goal_yaw.params = {
            "start_tol_deg": 15.0,
            "end_tol_deg": 8.0,
            "start_offset_deg": 180.0,
            "end_offset_deg": 180.0,
            "start_pos_tol": 0.15,
            "end_pos_tol": 0.10,
        }
        # faster: a larger cost per second and a larger bonus for the time left
        self.rewards.time.weight = -1.0
        self.rewards.success.params["time_bonus"] = 2.0


@configclass
class Go2PushRobustFlatEnvCfg(Go2PushPreciseFlatEnvCfg):
    """Stage 3d: fewer tipped boxes, head-only contact and finer final orientation.

    Starts from the stage-3c policy at its final tolerances (10 cm / 8 deg).
    """

    def __post_init__(self):
        super().__post_init__()
        cur = self.curriculum.goal_yaw.params
        cur["start_tol_deg"], cur["start_pos_tol"] = cur["end_tol_deg"], cur["end_pos_tol"]
        # tilt of the box before it tips over, and a stronger push for head-only contact
        self.rewards.box_tilt = RewTerm(func=mdp.box_tilt_cost, weight=-50.0)
        self.rewards.body_contact.weight = -10.0
        # fine orientation near the goal, with more time for it
        self.rewards.yaw_near_goal = RewTerm(func=mdp.box_yaw_near_goal, weight=1.0)
        self.episode_length_s = 50.0


@configclass
class Go2PushBlindFlatEnvCfg(Go2PushRobustFlatEnvCfg):
    """Stage 3f-A (experiment): the front camera is blind while the box covers it.

    Same observations as stage 3e; the box pose of a box covering the camera is carried with the
    head (see :class:`perceived_box_pose`). Blind distance 0.12-0.30 m (camera to box footprint).
    """

    def __post_init__(self):
        super().__post_init__()
        for group in (self.observations.policy, self.observations.critic):
            group.box.params = {"blind_dist_range": (0.12, 0.30), "sizes": BOX_SIZES}


@configclass
class Go2PushBlindHistFlatEnvCfg(Go2PushBlindFlatEnvCfg):
    """Stage 3f-B (experiment): blind camera plus a camera-covered flag and 0.5 s of proprioceptive history.

    The new policy inputs are appended after the stage-3e ones (27 + 56), so the 3e weights carry
    over with zero weights on the new inputs (``scripts/expand_obs_checkpoint.py``).
    """

    def __post_init__(self):
        super().__post_init__()
        pol = self.observations.policy
        pol.camera_occluded = ObsTerm(func=mdp.box_camera_occluded)
        pol.lin_vel_hist = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1), history_length=5)
        pol.ang_vel_hist = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.1, n_max=0.1), history_length=5)
        pol.command_hist = ObsTerm(func=mdp.last_action, history_length=5)


@configclass
class Go2PushBlindTopFlatEnvCfg(Go2PushBlindHistFlatEnvCfg):
    """Stage 3g (experiment): 3f-B plus a tag on the box top and a tilt cost while pushing blind.

    A close box whose top is at least 4 cm below the camera (camera at x 0.33, z 0.02 in the base
    frame, to be checked on the robot) is measured from its top tag with 1.5x the noise. In the push
    posture the camera is ~0.16 m high: 10 cm boxes stay visible, taller ones only if the robot
    stands taller. Continued from 3f-B (same observations).
    """

    def __post_init__(self):
        super().__post_init__()
        for group in (self.observations.policy, self.observations.critic):
            group.box.params["top_view_margin"] = 0.04
        self.rewards.box_tilt_blind = RewTerm(func=mdp.box_tilt_cost_blind, weight=-50.0)


@configclass
class Go2PushWideFlatEnvCfg(Go2PushBlindTopFlatEnvCfg):
    """Stage 3h: many box sizes and heavier boxes, camera at the real RealSense pose.

    96 sizes (depth and width 0.15-0.60 m, height 0.08-0.35 m, including the boxes at hand) instead of 27,
    mass 0.3-5 kg (the locomotion policy was trained to resist up to 20 N on the head, ~5 kg on cardboard).
    The top-view camera of 3g is moved to the RealSense on the cage, so a close box stays visible unless its
    top is within 4 cm of the camera height. Boxes start farther (0.9-1.7 m) so the largest ones do not
    overlap the robot. Continued from 3g (same observations).
    """

    def __post_init__(self):
        super().__post_init__()
        sizes = BOX_SIZES_WIDE
        self.scene.box.spawn.assets_cfg = [
            sim_utils.CuboidCfg(
                size=sz,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.66, 0.5, 0.32)),
            )
            for sz in sizes
        ]
        for group in (self.observations.policy, self.observations.critic):
            group.box_size.params["sizes"] = sizes
            group.box.params.update(sizes=sizes, camera_x=REALSENSE_X, camera_z=REALSENSE_Z)
        self.commands.box_goal.sizes = sizes
        ev = self.events.reset_box_and_goal.params
        ev["sizes"], ev["box_distance"] = sizes, (0.9, 1.7)
        self.events.box_mass.params["mass_distribution_params"] = (0.3, 5.0)


@configclass
class Go2PushPostureFlatEnvCfg(Go2PushWideFlatEnvCfg):
    """Stage 3i: over locomotion 1j, walks at the normal height and crouches only by the box, as much as the box needs.

    3h went crouched from 1.1 m away and used the same posture for 9 and 21 cm boxes. Continued from 3h (same
    observations and actions).
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.policy_path = os.path.join(PROJECT_ROOT, "policies/locomotion_1j/policy.pt")
        # as in the 1j training: the legs collide with each other; room for those contacts and the box
        for props in self.scene.robot.spawn.articulation_props:
            if hasattr(props, "self_collision_enabled"):
                props.self_collision_enabled = True
            if hasattr(props, "enabled_self_collisions"):
                props.enabled_self_collisions = True
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 90
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 170
        self.rewards.low_posture = None
        self.rewards.posture_for_box = RewTerm(func=mdp.posture_for_box, weight=-200.0, params={"head_x": HEAD_FRONT_X})


@configclass
class Go2PushNoSpinFlatEnvCfg(Go2PushPostureFlatEnvCfg):
    """Stage 3j: no needless turning of the box.

    3h and 3i turned every box by about half a turn clockwise, also when it started aligned (MuJoCo: 146-204 deg
    for the 52x31 box whatever the goal side, friction or mass); success came when position and yaw happened to
    match, always at +7 to +8 deg. Each step the box yaw error grows is now penalized, and 25% of the episodes
    start with the box within 10 deg of the goal yaw. Continued from 3i (same observations and actions).
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_box_and_goal.params["aligned_frac"] = 0.25
        self.rewards.yaw_regress = RewTerm(func=mdp.box_yaw_regress, weight=-3.0)


@configclass
class Go2PushRealCamFlatEnvCfg(Go2PushNoSpinFlatEnvCfg):
    """Stage 3k: the box is seen only as the RealSense would read its lid tag.

    The camera-in-the-loop MuJoCo test (deploy/sim/mujoco_sim.py --tags) showed that while pushing the lid tag leaves
    the bottom of the 69 x 42 deg image and the head hides it: 3i saw the box 10-21% of the time and timed out. The
    training camera had no vertical field of view. Now the tag corners must project inside the real image (tilt
    32.2 deg +- 3 deg per env, head region excluded, up to 1.7 m), and a box at the head that is not seen travels with
    it (covered). Continued from 3j (same observations and actions).
    """

    def __post_init__(self):
        super().__post_init__()
        for group in (self.observations.policy, self.observations.critic):
            group.box.params.update(cam_tilt=math.radians(32.2), top_view_margin=None)


@configclass
class Go2PushSeeDoneFlatEnvCfg(Go2PushRealCamFlatEnvCfg):
    """Stage 3l: success only on a fresh reading of the lid tag, and more weight on the final box yaw.

    3k with push-and-look in MuJoCo (deploy/run_push.py --tags): the looks measure the box well, but the policy does not
    straighten it afterwards (final true errors 4.5-6.4 cm with +15 to +33 deg); it learned to finish blind, where the
    real robot cannot tell that it has finished. The episode now succeeds only if the camera read the box within the
    last 0.2 s, and the yaw reward near the goal reaches farther (0.35 m) with three times the weight. Continued from 3k
    (same observations and actions).
    """

    def __post_init__(self):
        super().__post_init__()
        self.terminations.success.params["seen_within"] = 0.2
        self.rewards.yaw_near_goal.weight = 3.0
        self.rewards.yaw_near_goal.params["near"] = 0.35


@configclass
class Go2PushCornerTagsFlatEnvCfg(Go2PushSeeDoneFlatEnvCfg):
    """Stage 3m: four 8 cm lid tags, one per corner, instead of one 12 cm tag at the centre.

    While pushing, the head hides the centre tag and the covered box turns under the head unseen (MuJoCo: up to 40 deg),
    so 3k and 3l could not straighten it. With a tag in each lid corner (deploy/go2_deploy/tags.py ``lid_tags``) one of
    the far corners stays in view 73-77% of that time (9-19% before). The 8 cm tags are read up to ~1.4 m (MuJoCo
    render + detector), so the range drops from 1.7 to 1.5 m. Continued from 3l (same observations and actions).
    """

    def __post_init__(self):
        super().__post_init__()
        for group in (self.observations.policy, self.observations.critic):
            group.box.params.update(tag_half=0.04, tag_inset=0.052, max_tag_dist=1.5)


@configclass
class Go2PushNoBackFlatEnvCfg(Go2PushCornerTagsFlatEnvCfg):
    """Stage 3n: fewer back-offs to look at the box.

    3m straightens the box (MuJoCo, 8 deg: 5 of 6 vs 2 of 6 for 3l) but still backs off 2-29 times per push, which makes
    small boxes slow (up to 45 s). Backing up faster than 0.05 m/s now costs 2 per m/s (the time cost is 1 per second).
    Continued from 3m (same observations and actions).
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.backward = RewTerm(func=mdp.backward_speed, weight=-2.0)


@configclass
class Go2PushGuessGoalFlatEnvCfg(Go2PushNoBackFlatEnvCfg):
    """Stage 3o: the goal is a guess (up to 0.4 m off) until the robot comes near it, then the true goal.

    Real tests (2026-12-07) with the goal placed by eye: the robot pushes to where it was told the goal is, and its
    camera reads the goal sign only at the end (up to ~1.7 m, and while pushing hardly past the box). In MuJoCo with
    deploy/run_push.py --goal_from_tag the sign fixes the goal estimate, but 3n then leaves the box 10-18 cm off: it
    never practised correcting a box that is already near the goal. In 70% of the episodes the policy's goal is now
    off by up to 0.4 m until the robot base is within 0.4-0.7 m of the true goal (box at the goal: base ~0.5 m from it) (:class:`guessed_goal_pose`); the
    critic keeps the true goal. Continued from 3n (same observations and actions).
    """

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.goal = ObsTerm(
            func=mdp.guessed_goal_pose, params={"guess_frac": 0.7, "guess_radius": 0.4, "reveal_dist_range": (0.4, 0.7)})


@configclass
class Go2PushDetFailFlatEnvCfg(Go2PushNoBackFlatEnvCfg):
    """Stage 3p: the lid tags are read with the failure rates measured on the real robot.

    Real pushes (2026-12-08) to goals 9-15 deg to the side failed: 3n turns and strafes at full command, the camera
    loses the box (real robot sees it in 58% of the policy steps, 14-20% while turning faster than 1 rad/s; MuJoCo
    82-100%) and the box estimate kept at the head is wrong once the box slides sideways. Recorded camera frames gave
    the read rate of a tag inside the image: lower near the border, for close (large) tags and with the yaw rate
    (motion blur, 10 ms exposure); see :class:`perceived_box_pose` ``det_fail``. Continued from 3n.
    """

    def __post_init__(self):
        super().__post_init__()
        for group in (self.observations.policy, self.observations.critic):
            group.box.params["det_fail"] = {"base": 0.95, "edge": (0.4, 200.0),
                                            "size": ((110.0, 1.0), (140.0, 0.65), (200.0, 0.6), (260.0, 0.1)),
                                            "motion_w0": (0.9, 2.0), "focal": 920.0}


@configclass
class Go2PushSmoothFlatEnvCfg(Go2PushDetFailFlatEnvCfg):
    """Stage 3q: smooth commands, and light boxes with an off-centre mass.

    Real logs (2026-12-08): 3n switched its commands between their limits every 0.1-0.3 s (also in the good pushes); in
    the failed ones the body turned at 2-7 rad/s with 20-27 deg of roll or pitch, and the camera showed the 23x23x9 box
    tipped on its side next to the head. The real box holds ~10 loose stones (~1-1.5 kg, centre of mass anywhere);
    the empty one was lighter than 0.3 kg. The command-rate cost goes from 0.05 to 0.3, sign flips of vx, vy and wz cost
    0.2 each (:func:`command_sign_flip`), the box mass starts at 0.15 kg and its centre of mass is moved by up to
    +-4 cm (x, y) and +-1.5 cm (z). Continued from 3p.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.command_rate.weight = -0.3
        self.rewards.command_flip = RewTerm(func=mdp.command_sign_flip, weight=-0.2)
        self.events.box_mass.params["mass_distribution_params"] = (0.15, 5.0)
        self.events.box_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("box"), "com_range": {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "z": (-0.015, 0.015)}},
        )
