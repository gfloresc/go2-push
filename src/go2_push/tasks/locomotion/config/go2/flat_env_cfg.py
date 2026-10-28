# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Go2 flat-ground locomotion environment.

Stage 1a: identical to Isaac Lab's Isaac-Velocity-Flat-UnitreeGo2 so we have a reference
before adding posture commands (h, pitch) and sim-to-real hardening.
"""

from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg


@configclass
class Go2LocoFlatEnvCfg(UnitreeGo2FlatEnvCfg):
    """Go2 flat-ground locomotion environment."""
