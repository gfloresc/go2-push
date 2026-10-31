# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL PPO configuration for the Go2 pushing task (tuned in stage 3)."""

from isaaclab.utils import configclass

from go2_push.tasks.locomotion.config.go2.agents.rsl_rl_ppo_cfg import Go2LocoFlatPPORunnerCfg


@configclass
class Go2PushFlatPPORunnerCfg(Go2LocoFlatPPORunnerCfg):
    """PPO runner for the pushing task."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "go2_push_flat"
        self.num_steps_per_env = 32
        self.max_iterations = 1500
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        # 10 Hz decisions over 30 s episodes: longer horizon than locomotion
        self.algorithm.gamma = 0.995
        self.algorithm.entropy_coef = 0.005


@configclass
class Go2PushPoseFlatPPORunnerCfg(Go2PushFlatPPORunnerCfg):
    """Stage 3b: continued from the stage-3a policy (pass its checkpoint with --checkpoint)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "go2_push_pose_flat"
        self.max_iterations = 2000


@configclass
class Go2PushPreciseFlatPPORunnerCfg(Go2PushFlatPPORunnerCfg):
    """Stage 3c: continued from the stage-3b policy (pass its checkpoint with --checkpoint)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "go2_push_precise_flat"
        self.max_iterations = 2000


@configclass
class Go2PushRobustFlatPPORunnerCfg(Go2PushFlatPPORunnerCfg):
    """Stage 3d: continued from the stage-3c policy (pass its checkpoint with --checkpoint)."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "go2_push_robust_flat"
        self.max_iterations = 2000


@configclass
class Go2PushBlindFlatPPORunnerCfg(Go2PushFlatPPORunnerCfg):
    """Stage 3f (experiment, blind camera in contact): continued from the stage-3e policy."""

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "go2_push_blind_flat"
        self.max_iterations = 1500
