# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""What the robot does after the box reaches the goal: scripted body commands, not part of the RL policy.

``rise``: go straight to the nominal standing command (what ``deploy/run_push.py`` did so far).
``back``: stop keeping the pushing posture, walk backwards in it, then stand up.
``rise_back``: stop keeping the pushing posture, then stand up and walk backwards. The locomotion policy was
trained to walk only forwards (or turn) while crouched for pushing; backwards it was trained at free postures.
"""

import torch

NOMINAL_HEIGHT = 0.27
BRAKE_S, BACK_S, SETTLE_S = 1.0, 2.0, 2.0
BACK_SPEED = 0.2  # m/s: 0.4 m in BACK_S
FINISH_S = BRAKE_S + BACK_S + SETTLE_S
MODES = ("rise", "back", "rise_back")


def finish_commands(t: torch.Tensor, posture: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
    """Body commands ``(vx, vy, wz, h, pitch)``.

    Args:
        t: Seconds since the box reached the goal (N).
        posture: ``(h, pitch)`` commanded when it did (N, 2).
        mode: Index in :data:`MODES` for each robot (N).
    """
    cmd = torch.zeros(t.shape[0], 5, device=t.device)
    cmd[:, 3] = NOMINAL_HEIGHT
    back, rise_back = mode == 1, mode == 2
    keep = (back & (t < BRAKE_S + BACK_S)) | (rise_back & (t < BRAKE_S))
    cmd[keep, 3:] = posture[keep]
    cmd[(back | rise_back) & (t >= BRAKE_S) & (t < BRAKE_S + BACK_S), 0] = -BACK_SPEED
    return cmd
