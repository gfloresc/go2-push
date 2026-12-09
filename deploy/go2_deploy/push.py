"""Pushing policy: observation, inference and action mapping (numpy port of push/config/go2, stage 3h)."""

from collections import deque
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


def camera_model(robot_xy, robot_yaw, cam_z, box_xyz, box_yaw, size, top_view=True):
    """Training's camera (``perceived_box_pose``, stage 3h): ``(visible, covered)`` for a known box pose.

    Used to simulate the perception in sim2sim; on the robot the detector says what is visible. ``top_view=False``:
    the 3k camera, where a box at the head is covered unless its tag is read (``covered and not detected``).
    """
    bx, by = to_yaw_frame(box_xyz[:2], robot_xy, robot_yaw)
    in_view = bx > 0.0 and abs(math.atan2(by, bx)) < C.CAM_HALF_FOV and math.hypot(bx, by) < C.CAM_RANGE
    # distance from the camera to the box footprint, in the box frame
    d = wrap(box_yaw - robot_yaw)
    cx, cy = C.CAM_X - bx, -by
    c, s = math.cos(d), math.sin(d)
    px = abs(c * cx + s * cy) - 0.5 * size[0]
    py = abs(-s * cx + c * cy) - 0.5 * size[1]
    near = math.hypot(max(px, 0.0), max(py, 0.0)) < C.CAM_BLIND_DIST and bx > C.CAM_X
    seen_from_top = top_view and near and cam_z - (box_xyz[2] + 0.5 * size[2]) > C.CAM_TOP_MARGIN
    covered = near and not seen_from_top
    return in_view and not covered, covered


class PushPolicy:
    """10 Hz policy: 83 observations -> body command (vx, vy, wz, h, pitch).

    Observations: box (x, y, cos, sin dyaw, visible, time since seen / 3 s) in the robot yaw frame, goal
    (x, y, cos, sin dyaw), box size (3), base linear velocity, gyro, projected gravity, previous raw action,
    camera-covered flag, then 0.5 s of history (oldest first) of linear velocity, gyro and raw action. A box that
    covers the camera is assumed to travel with the head until it is seen again, as in training.
    """

    def __init__(self, onnx_path, box_size, goal_xy_yaw):
        self.session = ort.InferenceSession(onnx_path, C.ort_options(), providers=["CPUExecutionProvider"])
        self.box_size = np.asarray(box_size, dtype=np.float32)
        self.goal = np.asarray(goal_xy_yaw, dtype=np.float64)
        self.reset()

    def reset(self):
        self.last_action = np.zeros(5, dtype=np.float32)
        self.last_seen = None  # world (x, y, yaw) of the box
        # the policy always chases a goal yaw (trained from stage 3b with 8 deg); True sets it to the box's own yaw
        # every step so it only pushes to the position. Real runs: near the goal it turned hard both ways to rotate
        # the box although --yaw_tol 180 ignores the yaw, lost the box under its head and tipped
        self.keep_box_yaw = False
        self.time_since_seen = C.MAX_UNSEEN_TIME
        self.attached, self.attached_rel = False, None
        self.hist = None

    def observation(self, robot_xy, robot_yaw, box_meas, covered, lin_vel_b, gyro, gravity):
        """``box_meas``: measured world (x, y, yaw), or None if not seen. The first call needs a measurement."""
        visible = box_meas is not None
        if visible:
            self.last_seen = np.array(box_meas, dtype=np.float64)
        elif self.last_seen is None:
            raise ValueError("the box must be seen once before starting")
        # a box lost right in front of the camera travels with the head
        if covered and not self.attached:
            rx, ry = to_yaw_frame(self.last_seen[:2], robot_xy, robot_yaw)
            self.attached_rel = (rx, ry, wrap(self.last_seen[2] - robot_yaw))
        self.attached = (self.attached or covered) and not visible
        if self.attached:
            rx, ry, rd = self.attached_rel
            c, s = math.cos(robot_yaw), math.sin(robot_yaw)
            self.last_seen = np.array([robot_xy[0] + c * rx - s * ry, robot_xy[1] + s * rx + c * ry, wrap(robot_yaw + rd)])
        self.time_since_seen = 0.0 if visible else min(self.time_since_seen + C.PUSH_DT, C.MAX_UNSEEN_TIME)
        if self.keep_box_yaw:  # position only: the box already has the yaw asked for, nothing to turn
            self.goal[2] = self.last_seen[2]
        sx, sy = to_yaw_frame(self.last_seen[:2], robot_xy, robot_yaw)
        sd = wrap(self.last_seen[2] - robot_yaw)
        gx, gy = to_yaw_frame(self.goal[:2], robot_xy, robot_yaw)
        gd = wrap(self.goal[2] - robot_yaw)
        box = [sx, sy, math.cos(sd), math.sin(sd), float(visible), self.time_since_seen / C.MAX_UNSEEN_TIME]
        goal = [gx, gy, math.cos(gd), math.sin(gd)]
        now = (np.array(lin_vel_b, dtype=np.float32), np.array(gyro, dtype=np.float32), self.last_action.copy())
        if self.hist is None:  # Isaac Lab fills the history with the first sample
            self.hist = tuple(deque([x] * C.PUSH_HIST, maxlen=C.PUSH_HIST) for x in now)
        else:
            for h, x in zip(self.hist, now):
                h.append(x)
        return np.concatenate([box, goal, self.box_size, lin_vel_b, gyro, gravity, self.last_action, [float(covered)],
                               *[np.concatenate(list(h)) for h in self.hist]]).astype(np.float32)

    def __call__(self, obs):
        """Raw action -> body command (before the reachable-set clipping done by the controller)."""
        a = self.session.run(None, {"obs": obs[None]})[0][0]
        self.last_action = a.astype(np.float32)
        lo, hi = C.PUSH_ACTION_RANGES[:, 0], C.PUSH_ACTION_RANGES[:, 1]
        return lo + 0.5 * (np.clip(a, -1.0, 1.0) + 1.0) * (hi - lo)


class FinishSequence:
    """After the goal: stop keeping the pushing posture, walk backwards, then stand up (``scripts/push_finish.py``).

    The retreat is closed on the measured distance, with a time limit. -0.3 m/s because -0.2 m/s barely moved the
    robot in simulation. Standing up ramps the height and pitch over ``FINISH_RISE_S`` and the sequence ends shortly
    after (the controller then holds the standing pose and lies down): on the real robot the locomotion policy shook
    the legs (steps in place, joint targets jumping ~0.15 rad every 20 ms) after a step from the pushing height to the
    nominal one and while standing still with a zero command.
    """

    def __init__(self, posture, robot_xy):
        self.h, self.pitch = float(posture[0]), float(posture[1])
        self.start_xy = np.array(robot_xy, dtype=float)
        self.t, self.phase = 0.0, "brake"

    def step(self, dt, robot_xy):
        """Returns the body command, or None when the sequence is over."""
        self.t += dt
        if self.phase == "brake" and self.t >= C.FINISH_BRAKE_S:
            self.phase, self.t = "back", 0.0
            self.start_xy = np.array(robot_xy, dtype=float)
        elif self.phase == "back":
            moved = float(np.linalg.norm(np.asarray(robot_xy) - self.start_xy))
            if moved >= C.FINISH_BACK_DIST or self.t >= C.FINISH_BACK_MAX_S:
                self.phase, self.t = "settle", 0.0
        elif self.phase == "settle" and self.t >= C.FINISH_RISE_S + C.FINISH_SETTLE_S:
            return None
        if self.phase == "settle":
            a = 0.5 - 0.5 * math.cos(math.pi * min(self.t / C.FINISH_RISE_S, 1.0))
            return np.array([0.0, 0.0, 0.0, self.h + a * (C.NOMINAL_HEIGHT - self.h), (1.0 - a) * self.pitch])
        return np.array([-C.FINISH_BACK_SPEED if self.phase == "back" else 0.0, 0.0, 0.0, self.h, self.pitch])
