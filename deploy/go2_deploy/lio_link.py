"""LiDAR odometry (FAST-LIO2 on the Livox Mid-360) over UDP: planar robot pose relative to where the push starts.

``deploy/lidar/lio_bridge.py`` (Jetson, ROS2) sends one JSON packet per /Odometry message: {"t", "p": [x, y, z],
"q": [x, y, z, w]}, the pose of the LiDAR IMU frame in the FAST-LIO world frame (the LiDAR IMU frame at its start,
not levelled). ``LioReceiver.robot_pose`` turns it into the pose of the robot body with the measured mount
(``deploy/lidar/mount.json``), and relative to the body pose stored by ``reset()`` (the robot when pushing starts,
standing nearly level): planar x, y and yaw in that frame, which is the goal frame of run_push.py.
"""

import json
import math
import os
import socket
import threading
import time

import numpy as np

MOUNT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lidar", "mount.json")


def quat_to_R(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mount_transform(pos_b=None, tilt_deg=None, roll_deg=None):
    """LiDAR frame in the body frame (x forward, y left, z up): R_bl, p_bl. Tilt > 0: LiDAR x points down."""
    m = json.load(open(MOUNT_FILE))
    pos_b = np.array(m["pos_from_centre_m"] if pos_b is None else pos_b, dtype=float)
    a = math.radians(m["tilt_forward_deg"] if tilt_deg is None else tilt_deg)
    r = math.radians(m.get("roll_deg", 0.0) if roll_deg is None else roll_deg)
    ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return ry @ rx, pos_b


def body_pose_map(R_mw, p_mw, R_wl, p_wl, mount=None):
    """Planar pose (x, y, yaw) in the room map of the robot body, from the LiDAR pose in the FAST-LIO world."""
    R_bl, p_bl = mount if mount is not None else mount_transform()
    R_wb = R_wl @ R_bl.T
    p_wb = p_wl - R_wb @ p_bl
    R_mb, p_mb = R_mw @ R_wb, R_mw @ p_wb + p_mw
    return np.array([p_mb[0], p_mb[1], math.atan2(R_mb[1, 0], R_mb[0, 0])])


def map_goal_to_frame(goal_map, body_map):
    """A goal (x, y, yaw) in the room map, in the frame of the body pose body_map (x forward, y left)."""
    dx, dy = goal_map[0] - body_map[0], goal_map[1] - body_map[1]
    c, s = math.cos(body_map[2]), math.sin(body_map[2])
    yaw = (goal_map[2] - body_map[2] + math.pi) % (2 * math.pi) - math.pi
    return np.array([c * dx + s * dy, -s * dx + c * dy, yaw])


class LioReceiver:
    def __init__(self, port, pos_b=None, tilt_deg=None, roll_deg=None):
        self.R_bl, self.p_bl = mount_transform(pos_b, tilt_deg, roll_deg)
        self.R_lb, self.p_lb = self.R_bl.T, -self.R_bl.T @ self.p_bl  # body in the LiDAR frame
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.port = port
        self.reloc_asked, self.reloc_answer = False, None
        self.lock = threading.Lock()
        self.count, self.stamp, self.R_wl, self.p_wl = 0, None, None, None
        self.R0, self.p0 = None, None  # body pose (world) when reset() was called
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            data, _ = self.sock.recvfrom(4096)
            try:
                msg = json.loads(data)
                R, p = quat_to_R(msg["q"]), np.array(msg["p"], dtype=float)
            except (ValueError, KeyError):
                continue
            with self.lock:
                self.R_wl, self.p_wl, self.stamp = R, p, time.monotonic()
                self.count += 1

    def age(self):
        with self.lock:
            return 1e9 if self.stamp is None else time.monotonic() - self.stamp

    def _body_world(self):
        with self.lock:
            if self.R_wl is None:
                return None
            R_wl, p_wl = self.R_wl.copy(), self.p_wl.copy()
        return R_wl @ self.R_lb, R_wl @ self.p_lb + p_wl

    def request_reloc(self, timeout=8.0):
        """Ask lio_bridge.py (PORT + 1) to relocalize in the room map; the answer arrives in a thread (reloc())."""
        self.reloc_asked, self.reloc_answer = True, None

        def ask():
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(timeout)
            try:
                s.sendto(b"reloc", ("127.0.0.1", self.port + 1))
                self.reloc_answer = json.loads(s.recvfrom(65536)[0])
            except (OSError, ValueError) as e:
                self.reloc_answer = {"error": str(e)}
        threading.Thread(target=ask, daemon=True).start()

    def reloc(self):
        """None while waiting; then the bridge answer: {R_mw, p_mw, score, ...} or {error}."""
        return self.reloc_answer

    def body_map_pose(self, ans):
        """Planar map pose of the body now, with a relocalization answer."""
        with self.lock:
            R_wl, p_wl = self.R_wl.copy(), self.p_wl.copy()
        return body_pose_map(np.array(ans["R_mw"]), np.array(ans["p_mw"]), R_wl, p_wl, (self.R_bl, self.p_bl))

    def reset(self):
        """The current body pose becomes the origin (x forward, y left). Returns False without data."""
        b = self._body_world()
        if b is None:
            return False
        self.R0, self.p0 = b
        return True

    def robot_pose(self):
        """(xy, yaw) of the body relative to the reset pose, or None (no data or no reset)."""
        b = self._body_world()
        if b is None or self.R0 is None:
            return None
        R, p = b
        R_rel, p_rel = self.R0.T @ R, self.R0.T @ (p - self.p0)
        return p_rel[:2].copy(), math.atan2(R_rel[1, 0], R_rel[0, 0])
