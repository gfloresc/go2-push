"""Leg odometry error against the simulator's truth, from a run_push log.

    python sim/analyze_odom.py <case>.push.npz
"""

import math
import sys

import numpy as np

d = np.load(sys.argv[1], allow_pickle=True)
xy_true, xy_est = d["robot"][:, :2], d["odom_xy"]
w, x, y, z = d["robot"][:, 3:7].T
yaw_true = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
e_xy = np.linalg.norm(xy_est - xy_true, axis=1)
e_yaw = np.degrees(np.arctan2(np.sin(d["odom_yaw"] - yaw_true), np.cos(d["odom_yaw"] - yaw_true)))
path = np.linalg.norm(np.diff(xy_true, axis=0), axis=1).sum()
e_v = d["odom_vel"][:, :2] - d["true_vel"][:, :2]
print(f"{d['result']}")
print(f"[ODOM] {d['t'][-1]:.1f} s, path {path:.2f} m | velocity error rms vx {math.sqrt((e_v[:, 0] ** 2).mean()):.3f} vy {math.sqrt((e_v[:, 1] ** 2).mean()):.3f} m/s "
      f"(training noise: uniform +-0.10, rms 0.058) | position error final {100 * e_xy[-1]:.1f} cm, max {100 * e_xy.max():.1f} cm "
      f"({100 * e_xy[-1] / max(path, 1e-3):.1f}% of the path) | yaw error final {e_yaw[-1]:+.2f} deg | feet in stance mean {d['stance'].mean():.2f}")
