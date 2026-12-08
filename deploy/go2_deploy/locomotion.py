"""Locomotion policy: observation, inference and command clipping (numpy port of the training code)."""

import math

import numpy as np
import onnxruntime as ort

from . import config as C


def projected_gravity(quat_wxyz):
    """Gravity direction in the body frame, R^T [0, 0, -1]."""
    w, x, y, z = quat_wxyz
    return np.array([2 * (w * y - x * z), -2 * (w * x + y * z), -(1 - 2 * (x * x + y * y))])


def posture_slack(h, pitch, lim=C.LIMITS):
    """Distance [m] to the reachable-set boundary (``posture_slack`` in locomotion/mdp/commands.py)."""
    s, c = math.sin(pitch), math.cos(pitch)
    slack = []
    for x in (lim["hip_x"], -lim["hip_x"]):
        leg = h - x * s + lim["hip_z"] * c - lim["foot_radius"]
        slack += [leg - lim["leg_min"], lim["leg_max"] - leg]
    for x in (lim["trunk_half_length"], -lim["trunk_half_length"]):
        slack.append(h - x * s - lim["trunk_half_height"] * c - lim["ground_clearance"])
    for x, z, r in lim["head_points"]:
        slack.append(h - x * s + z * c - r - lim["head_clearance"])
    return min(slack)


def clip_command(cmd):
    """Clip (vx, vy, wz, h, pitch) to the trained set (``clip_to_reachable`` in push/mdp/actions.py)."""
    vx, vy, wz, h, p = (float(v) for v in cmd)
    h = min(max(h, C.HEIGHT_RANGE[0]), C.HEIGHT_RANGE[1])
    if posture_slack(h, p) < 0.0:
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if posture_slack(h, mid * p) >= 0.0 else (lo, mid)
        p *= lo
    scale = min(max(posture_slack(h, p) / C.FULL_SPEED_SLACK, 0.0), 1.0)
    vx = min(max(vx, C.LIN_VEL_X[0] * scale), C.LIN_VEL_X[1] * scale)
    vy = min(max(vy, C.LIN_VEL_Y[0] * scale), C.LIN_VEL_Y[1] * scale)
    ys = C.MIN_YAW_SCALE + (1.0 - C.MIN_YAW_SCALE) * scale
    wz = min(max(wz, C.ANG_VEL_Z[0] * ys), C.ANG_VEL_Z[1] * ys)
    return np.array([vx, vy, wz, h, p])


class LocomotionPolicy:
    """Frozen 50 Hz policy: 47 observations -> 12 joint targets (SDK order)."""

    def __init__(self, onnx_path):
        self.session = ort.InferenceSession(onnx_path, C.ort_options(), providers=["CPUExecutionProvider"])
        self.last_action = np.zeros(12, dtype=np.float32)

    def reset(self):
        self.last_action[:] = 0.0

    def observation(self, gyro, quat_wxyz, command, q_sdk, dq_sdk):
        q, dq = np.asarray(q_sdk)[C.SDK_TO_POLICY], np.asarray(dq_sdk)[C.SDK_TO_POLICY]
        return np.concatenate([gyro, projected_gravity(quat_wxyz), command, q - C.Q_DEFAULT, dq,
                               self.last_action]).astype(np.float32)

    def __call__(self, obs):
        a = self.session.run(None, {"obs": obs[None]})[0][0]
        self.last_action = a.astype(np.float32)
        q_des = C.Q_DEFAULT + C.ACTION_SCALE * a
        return np.clip(q_des, C.Q_LIMITS[:, 0], C.Q_LIMITS[:, 1])[C.POLICY_TO_SDK]
