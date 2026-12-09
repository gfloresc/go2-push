"""Jetson, ROS2 (system python3 with /opt/ros/foxy): FAST-LIO /Odometry -> UDP JSON for run_push.py --lio PORT.

With --map (a room map from room_map.py build), it also keeps the last scans (/cloud_registered_body) and answers
relocalization requests on PORT + 1 ("reloc" -> JSON with R_mw, p_mw: FAST-LIO world -> room map, and the score).

    python3 lio_bridge.py [PORT] [--map MAP.npz]   (inside lio.sh's ROS environment: ROS_DOMAIN_ID=77, ROS_LOCALHOST_ONLY=1)
"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import room_map  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("port", type=int, nargs="?", default=9873)
ap.add_argument("--map", default=None)
args = ap.parse_args()
PORT = args.port
sock, addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), ("127.0.0.1", PORT)
rclpy.init()
node = rclpy.create_node("lio_bridge")
n = [0]
poses = {}  # header stamp -> (R_wl, p_wl), to pair each scan with its odometry
reloc = room_map.Relocalizer(args.map) if args.map else None


def stamp(m):
    return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec


def cb(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    sock.sendto(json.dumps({"t": time.time(), "p": [p.x, p.y, p.z], "q": [q.x, q.y, q.z, q.w]}).encode(), addr)
    if reloc is not None:
        poses[round(stamp(m), 4)] = (room_map.quat_R([q.x, q.y, q.z, q.w]), np.array([p.x, p.y, p.z]))
        while len(poses) > 100:
            poses.pop(next(iter(poses)))
    n[0] += 1
    if n[0] % 100 == 1:
        print(f"[LIO] {n[0]} poses, last ({p.x:.2f}, {p.y:.2f}, {p.z:.2f})", flush=True)


def cb_scan(m):
    pose = poses.get(round(stamp(m), 4))
    if pose is None:
        return
    off = {f.name: f.offset for f in m.fields}
    a = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(-1, m.point_step)
    pts = np.stack([a[:, off[c]:off[c] + 4].copy().view(np.float32)[:, 0] for c in "xyz"], 1)
    reloc.add(stamp(m), pts, *pose)


node.create_subscription(Odometry, "/Odometry", cb, 50)
if reloc is not None:
    # scans are taken only on request (2.2 s), not all the time: parsing them continuously took the Jetson CPU the
    # 50 Hz control loop needs (LowState went 100+ ms stale)
    req = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    req.bind(("127.0.0.1", PORT + 1))
    req.setblocking(False)
    pending = {"who": None, "t0": 0.0, "sub": None}

    def serve():
        if pending["who"] is None:
            try:
                _, who = req.recvfrom(64)
            except BlockingIOError:
                return
            reloc.scans.clear()
            pending.update(who=who, t0=time.time(), sub=node.create_subscription(PointCloud2, "/cloud_registered_body", cb_scan, 20))
            return
        if time.time() - pending["t0"] < 2.2:
            return
        node.destroy_subscription(pending["sub"])
        t0 = time.time()
        try:
            ans = reloc.relocalize()
            ans = ans if ans is not None else {"error": "no scans"}
        except Exception as e:  # noqa: BLE001  (answer instead of leaving run_push waiting)
            ans = {"error": repr(e)}
        ans["compute_s"] = time.time() - t0
        req.sendto(json.dumps(ans).encode(), pending["who"])
        pending["who"] = None
        print(f"[RELOC] {json.dumps({k: v for k, v in ans.items() if k not in ('R_mw',)})}", flush=True)

    node.create_timer(0.05, serve)
    print(f"[RELOC] map {args.map}, requests on port {PORT + 1}", flush=True)
rclpy.spin(node)
