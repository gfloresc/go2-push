"""Leg odometry replayed over a run_loco log, to compare with a tape measure on the real robot.

    python analyze_odom_real.py <log>.npz
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from go2_deploy.odometry import LegOdometry

d = np.load(sys.argv[1], allow_pickle=True)
sel = np.where(d["mode"] == "POLICY")[0]
if len(sel) < 10:
    sys.exit("no POLICY samples in this log")
odom, xy, stance, vel = LegOdometry(), [], [], []
for a, b in zip(sel[:-1], sel[1:]):
    p, _, v = odom.update(d["q"][b], d["dq"][b], d["quat"][b], d["gyro"][b], d["foot"][b], max(d["t"][b] - d["t"][a], 1e-3))
    xy.append(p)
    stance.append(odom.n_stance)
    vel.append(v)
xy, vel = np.array(xy), np.array(vel)
yaw = odom.yaw
cmd = d["command"][sel[1:]]
moving = np.abs(cmd[:, 0]) > 0.1
print(f"[ODOM] {d['t'][sel[-1]] - d['t'][sel[0]]:.1f} s in POLICY | start -> end: forward {xy[-1, 0]:+.3f} m, left {xy[-1, 1]:+.3f} m, distance {np.linalg.norm(xy[-1]):.3f} m | "
      f"yaw change {math.degrees(yaw):+.1f} deg | feet in stance mean {np.mean(stance):.2f}")
if moving.any():
    print(f"[ODOM] while walking: commanded vx {cmd[moving, 0].mean():.2f}, estimated vx {vel[moving, 0].mean():.2f} m/s")
print(f"[ODOM] foot_force range FR FL RR RL: min {d['foot'][sel].min(0)}, max {d['foot'][sel].max(0)}")
