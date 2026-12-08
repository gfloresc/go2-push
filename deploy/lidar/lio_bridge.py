"""Jetson, ROS2 (system python3 with /opt/ros/foxy): FAST-LIO /Odometry -> UDP JSON for run_push.py --lio PORT.

    python3 lio_bridge.py [PORT]      (run inside lio.sh's ROS environment: ROS_DOMAIN_ID=77, ROS_LOCALHOST_ONLY=1)
"""
import json
import socket
import sys
import time

import rclpy
from nav_msgs.msg import Odometry

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 9873
sock, addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), ("127.0.0.1", PORT)
rclpy.init()
node = rclpy.create_node("lio_bridge")
n = [0]


def cb(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    sock.sendto(json.dumps({"t": time.time(), "p": [p.x, p.y, p.z], "q": [q.x, q.y, q.z, q.w]}).encode(), addr)
    n[0] += 1
    if n[0] % 100 == 1:
        print(f"[LIO] {n[0]} poses, last ({p.x:.2f}, {p.y:.2f}, {p.z:.2f})", flush=True)


node.create_subscription(Odometry, "/Odometry", cb, 50)
rclpy.spin(node)
