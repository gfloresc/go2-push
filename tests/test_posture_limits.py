# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Go2 reachable-posture model."""

import math

import torch

from go2_push.tasks.locomotion.config.go2.flat_env_cfg import GO2_NOMINAL_HEIGHT, GO2_POSTURE_LIMITS
from go2_push.tasks.locomotion.mdp import posture_slack


def _slack(h: float, pitch_deg: float) -> float:
    return float(posture_slack(torch.tensor([h]), torch.tensor([math.radians(pitch_deg)]), GO2_POSTURE_LIMITS))


def test_nominal_posture_is_reachable():
    assert _slack(GO2_NOMINAL_HEIGHT, 0.0) > 0.04


def test_height_range_with_margins():
    # with margins the level-body height range is 0.136..0.379 m
    assert _slack(0.138, 0.0) > 0.0 > _slack(0.134, 0.0)
    assert _slack(0.377, 0.0) > 0.0 > _slack(0.381, 0.0)


def test_pitch_range_is_coupled_to_height():
    # nose up reaches about 38 deg mid-range; nothing near the height limits
    assert _slack(0.26, -38.0) > 0.0 and _slack(0.26, -42.0) < 0.0
    assert _slack(0.15, 15.0) < 0.0 and _slack(0.36, 15.0) < 0.0


def test_nose_down_limited_by_chin_and_plate():
    # the chin (LiDAR) and the push plate must stay 2 cm above the ground: about 26 deg nose down
    assert max(_slack(h / 1000, 25.0) for h in range(130, 390)) > 0.0
    assert max(_slack(h / 1000, 28.0) for h in range(130, 390)) < 0.0
