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
        # posture commands make the task harder than plain velocity tracking
        self.max_iterations = 1500
        self.actor.hidden_dims = [256, 256, 128]
        self.critic.hidden_dims = [256, 256, 128]


@configclass
class Go2LocoFlatRealPPORunnerCfg(Go2LocoFlatPPORunnerCfg):
    """PPO runner for the sim-to-real variant (asymmetric actor-critic)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "go2_loco_flat_real"
        self.max_iterations = 3000
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
