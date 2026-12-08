"""Record FAST-LIO clouds and odometry for mapping / relocalization tests.

Saves NAME.npz: reg (N,4: t x y z, /cloud_registered, FAST-LIO world = LiDAR IMU frame at start), body (M,4: t x y z,
/cloud_registered_body, one scan in the LiDAR IMU frame), odom (K,8: t x y z qx qy qz qw).
Usage (lio.sh running with LIO_DENSE=1): python3 rec_cloud.py OUT.npz SECONDS
"""
import sys, time
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2

rclpy.init(); n = rclpy.create_node("rec_cloud")
t0 = time.time(); reg, body, odom = [], [], []


def xyz(m):
    off = {f.name: f.offset for f in m.fields}
    a = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(-1, m.point_step)
    cols = [a[:, off[c]:off[c] + 4].copy().view(np.float32)[:, 0] for c in "xyz"]
    return np.stack(cols, 1)


def store(lst):
    def cb(m):
        p = xyz(m)
        lst.append(np.hstack([np.full((len(p), 1), time.time() - t0, np.float32), p]))
    return cb


def cb_odom(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    odom.append([time.time() - t0, p.x, p.y, p.z, q.x, q.y, q.z, q.w])


n.create_subscription(PointCloud2, "/cloud_registered", store(reg), 20)
n.create_subscription(PointCloud2, "/cloud_registered_body", store(body), 20)
n.create_subscription(Odometry, "/Odometry", cb_odom, 50)
last = 0
while time.time() - t0 < float(sys.argv[2]):
    rclpy.spin_once(n, timeout_sec=0.1)
    if time.time() - t0 - last > 5:
        last = time.time() - t0
        print(f"{last:5.0f} s: {sum(len(r) for r in reg)} reg pts, {sum(len(b) for b in body)} body pts, {len(odom)} poses", flush=True)
cat = lambda l, k: np.concatenate(l).astype(np.float32) if l else np.zeros((0, k), np.float32)
np.savez_compressed(sys.argv[1], reg=cat(reg, 4), body=cat(body, 4), odom=np.array(odom, np.float64).reshape(-1, 8))
print("saved", sys.argv[1], flush=True)
