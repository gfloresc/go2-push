"""Pushing policy: observation, inference and action mapping (numpy port of push/config/go2)."""

import math

import numpy as np
import onnxruntime as ort

from . import config as C


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q_wxyz):
    w, x, y, z = q_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def to_yaw_frame(xy, robot_xy, robot_yaw):
    """World (x, y) -> robot yaw frame."""
    dx, dy = xy[0] - robot_xy[0], xy[1] - robot_xy[1]
    c, s = math.cos(robot_yaw), math.sin(robot_yaw)
    return c * dx + s * dy, -s * dx + c * dy


def box_yaw_error(box_yaw, goal_yaw, size):
    """Yaw error with the box symmetry: 180 deg, 90 deg for square footprints (``box_yaw_error``)."""
    period = math.pi / 2 if abs(size[0] - size[1]) < 1e-3 else math.pi
    return (wrap(box_yaw - goal_yaw) + period / 2) % period - period / 2


class PushPolicy:
    """10 Hz policy: 27 observations -> body command (vx, vy, wz, h, pitch).

    Observations: box (x, y, cos, sin dyaw, visible, time since seen / 3 s) in the robot yaw frame,
    goal (x, y, cos, sin dyaw), box size (3), base linear velocity (body frame), gyro, projected
    gravity and the previous raw action. The box pose is only updated inside the camera field of
    view used in training; outside it the last seen pose is kept, as in ``perceived_box_pose``.
    """

    def __init__(self, onnx_path, box_size, goal_xy_yaw):
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.box_size = np.asarray(box_size, dtype=np.float32)
        self.goal = np.asarray(goal_xy_yaw, dtype=np.float64)
        self.reset()

    def reset(self):
        self.last_action = np.zeros(5, dtype=np.float32)
        self.last_seen = None  # world (x, y, yaw) of the box
        self.time_since_seen = C.MAX_UNSEEN_TIME

    def observation(self, robot_xy, robot_yaw, box_xy_yaw, lin_vel_b, gyro, gravity):
        bx, by = to_yaw_frame(box_xy_yaw[:2], robot_xy, robot_yaw)
        visible = bx > 0.0 and abs(math.atan2(by, bx)) < C.CAM_HALF_FOV and math.hypot(bx, by) < C.CAM_RANGE
        if self.last_seen is None or visible:
            self.last_seen = np.array(box_xy_yaw, dtype=np.float64)
        self.time_since_seen = 0.0 if visible else min(self.time_since_seen + C.PUSH_DT, C.MAX_UNSEEN_TIME)
        sx, sy = to_yaw_frame(self.last_seen[:2], robot_xy, robot_yaw)
        sd = wrap(self.last_seen[2] - robot_yaw)
        gx, gy = to_yaw_frame(self.goal[:2], robot_xy, robot_yaw)
        gd = wrap(self.goal[2] - robot_yaw)
        box = [sx, sy, math.cos(sd), math.sin(sd), float(visible), self.time_since_seen / C.MAX_UNSEEN_TIME]
        goal = [gx, gy, math.cos(gd), math.sin(gd)]
        return np.concatenate([box, goal, self.box_size, lin_vel_b, gyro, gravity, self.last_action]).astype(np.float32)

    def __call__(self, obs):
        """Raw action -> body command (before the reachable-set clipping done by the controller)."""
        a = self.session.run(None, {"obs": obs[None]})[0][0]
        self.last_action = a.astype(np.float32)
        lo, hi = C.PUSH_ACTION_RANGES[:, 0], C.PUSH_ACTION_RANGES[:, 1]
        return lo + 0.5 * (np.clip(a, -1.0, 1.0) + 1.0) * (hi - lo)
