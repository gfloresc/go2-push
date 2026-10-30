# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the project's task registrations."""

import gymnasium as gym

import go2_push.tasks  # noqa: F401

PROJECT_TASKS = ["Go2Push-Loco-Flat-v0", "Go2Push-Loco-Flat-Real-v0", "Go2Push-Push-Flat-v0", "Go2Push-PushPose-Flat-v0",
                 "Go2Push-PushPrecise-Flat-v0", "Go2Push-PushRobust-Flat-v0"]


def test_task_registrations():
    """The project tasks must be registered with environment and agent entry points."""
    for task in PROJECT_TASKS:
        spec = gym.spec(task)
        assert str(spec.kwargs["env_cfg_entry_point"]).startswith("go2_push.tasks")
        assert "rsl_rl_cfg_entry_point" in spec.kwargs
