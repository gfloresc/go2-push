"""AprilTag detections over UDP: the Jetson (or the MuJoCo sim) detects, the controller turns them into poses.

One JSON packet per camera frame: {"t": capture time [s], "tags": [{"id", "R", "t", "err", "corners"}]}, with the
tag pose in the camera optical frame (``go2_deploy.tags.Tag``). The controller adds the IMU attitude and the
odometry, so the camera side needs no robot state.
"""

import json
import socket
import threading
import time

import numpy as np

from .tags import Tag


def send(sock, addr, t, tags):
    msg = {"t": float(t), "tags": [{"id": tg.id, "R": tg.R_ct.ravel().tolist(), "t": tg.t_ct.tolist(), "err": tg.err_px,
                                    "corners": tg.corners.ravel().tolist()} for tg in tags]}
    sock.sendto(json.dumps(msg).encode(), addr)


class TagReceiver:
    def __init__(self, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.lock = threading.Lock()
        self.seq, self.stamp, self.tags = 0, None, []
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            msg = json.loads(self.sock.recv(65536).decode())
            tags = [Tag(int(d["id"]), np.array(d["R"]).reshape(3, 3), np.array(d["t"]), float(d["err"]),
                        np.array(d["corners"]).reshape(4, 2)) for d in msg["tags"]]
            with self.lock:
                self.seq += 1
                self.stamp, self.tags = time.monotonic(), tags

    def get(self):
        """(packet count, age [s], tags) or None before the first packet."""
        with self.lock:
            if self.stamp is None:
                return None
            return self.seq, time.monotonic() - self.stamp, list(self.tags)
