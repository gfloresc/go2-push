"""Robot and box poses from motion capture over UDP (the MuJoCo sim sends the same packets).

Packet: 15 little-endian doubles: t, robot (x, y, z, qw, qx, qy, qz), box (x, y, z, qw, qx, qy, qz).
An OptiTrack/Vicon bridge only has to send the rigid-body poses of the robot base and the box in
this format. The robot linear velocity is estimated by differentiating the pose.
"""

import socket
import struct
import threading
import time

import numpy as np

FMT = "<15d"


class MocapReceiver:
    def __init__(self, port=9870, vel_tau=0.05):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.vel_tau = vel_tau
        self.lock = threading.Lock()
        self.robot = self.box = None
        self.vel_w = np.zeros(3)
        self.stamp = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        prev = None
        while True:
            v = struct.unpack(FMT, self.sock.recv(struct.calcsize(FMT)))
            t, robot, box = v[0], np.array(v[1:8]), np.array(v[8:15])
            with self.lock:
                if prev is not None and t > prev[0]:
                    dt = t - prev[0]
                    a = dt / (self.vel_tau + dt)  # first-order low-pass on the finite difference
                    self.vel_w = (1 - a) * self.vel_w + a * (robot[:3] - prev[1][:3]) / dt
                prev = (t, robot)
                self.robot, self.box, self.stamp = robot, box, time.monotonic()

    def get(self):
        """(robot pose [7], box pose [7], robot world velocity [3], age [s]) or None before the first packet."""
        with self.lock:
            if self.robot is None:
                return None
            return self.robot.copy(), self.box.copy(), self.vel_w.copy(), time.monotonic() - self.stamp


def send(sock, addr, t, robot_pose, box_pose):
    sock.sendto(struct.pack(FMT, t, *robot_pose, *box_pose), addr)
