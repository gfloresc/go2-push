# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for the box-pushing task."""

from isaaclab.envs.mdp import *  # noqa: F401, F403

from .actions import LocomotionPolicyAction, LocomotionPolicyActionCfg, clip_to_reachable  # noqa: F401
from .scene_terms import (  # noqa: F401
    BoxGoalCommand,
    BoxGoalCommandCfg,
    box_goal_distance,
    box_pose_in_robot_frame,
    box_reached_goal,
    box_size_obs,
    box_sizes,
    goal_in_robot_frame,
    reset_box_and_goal,
)
from .pushing import (  # noqa: F401
    BOX_BODY_PARTS,
    BOX_PUSH_PARTS,
    backward_speed,
    box_at_goal,
    head_box_distance,
    posture_for_box,
    box_body_contact,
    box_camera_occluded,
    box_centered_on_head,
    box_push_force,
    box_progress,
    box_state_privileged,
    box_tilt_cost,
    box_tilt_cost_blind,
    box_tipped,
    box_yaw_error,
    box_yaw_near_goal,
    box_yaw_progress,
    box_yaw_regress,
    command_sign_flip,
    goal_distance_curriculum,
    goal_yaw_curriculum,
    low_posture_cost,
    goal_pose_in_robot_frame,
    guessed_goal_pose,
    perceived_box_pose,
    robot_box_approach,
    success_bonus,
)
