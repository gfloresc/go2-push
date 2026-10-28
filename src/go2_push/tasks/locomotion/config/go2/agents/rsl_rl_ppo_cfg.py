# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for the Go2 locomotion task."""

from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg


@configclass
class Go2LocoFlatPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """PPO runner for the Go2 locomotion task."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "go2_loco_flat"
