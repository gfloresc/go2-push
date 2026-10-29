# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go2 with the push plate in front of its chin (LiDAR), below the camera.

The plate is a collider added under the ``base`` prim while the robot is spawned, so it belongs
to the base body and is cloned with the robot by any physics backend.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils.prims import clone
from isaaclab.utils import replace

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

# Plate geometry in the base frame (from the Go2 model: the chin spans x 0.246..0.340,
# z -0.107..-0.013; the upper head with the camera spans z -0.04..0.06)
PLATE_FRONT_X = 0.38
PLATE_THICKNESS = 0.012
PLATE_WIDTH = 0.22
PLATE_Z_RANGE = (-0.115, -0.015)
PLATE_CENTER = (PLATE_FRONT_X - PLATE_THICKNESS / 2, 0.0, sum(PLATE_Z_RANGE) / 2)

PLATE_CFG = sim_utils.CuboidCfg(
    size=(PLATE_THICKNESS, PLATE_WIDTH, PLATE_Z_RANGE[1] - PLATE_Z_RANGE[0]),
    collision_props=sim_utils.CollisionPropertiesCfg(),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.2, 0.24)),
)


@clone
def spawn_go2_with_plate(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the Go2 USD and add the plate collider under its base prim."""
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    PLATE_CFG.func(f"{prim_path}/base/push_plate", PLATE_CFG, translation=PLATE_CENTER)
    return prim


UNITREE_GO2_PLATE_CFG = replace(UNITREE_GO2_CFG, spawn=replace(UNITREE_GO2_CFG.spawn, func=spawn_go2_with_plate))
