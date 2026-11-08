"""Measure the RealSense tilt from the floor plane in its depth image (robot standing on a flat floor).

Grabs depth on the Jetson (``jetson/grab_depth.py``), fits the floor with RANSAC and subtracts the trunk
pitch from LowState, so the result is the camera tilt relative to the body. Keep the floor in front of the
robot mostly clear (walls and boxes are rejected as outliers, but the floor should dominate).

    python calib_realsense_tilt.py --iface enp0s31f6

Reference (2026-11-08, printed mount on the Mid-360 cage): 32.2 deg relative to the body, lens 0.51 m
above the floor with the robot standing in factory mode, roll 0.6 deg.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SSH = ["-i", os.path.expanduser("~/.ssh/go2_jetson"), "-o", "BatchMode=yes"]
JETSON = "unitree@192.168.123.18"


def grab_depth(frames=30):
    subprocess.run(["scp", "-q", *SSH, os.path.join(HERE, "jetson/grab_depth.py"), f"{JETSON}:/tmp/"], check=True)
    subprocess.run(["ssh", *SSH, JETSON, f"python3 /tmp/grab_depth.py --frames {frames} --out /tmp/depth.npy"], check=True)
    out = os.path.join(tempfile.mkdtemp(), "depth.npy")
    subprocess.run(["scp", "-q", *SSH, f"{JETSON}:/tmp/depth.npy", out], check=True)
    return np.load(out) / 1000.0


def fit_floor(d, f=385.0, cx=320.0, cy=240.0, iters=400, seed=0):
    """Floor plane in the depth camera frame (x right, y down, z forward). Returns tilt, height, roll."""
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    m = (d > 0.2) & (d < 2.0) & ~((u > 380) & (v > 330))  # the robot's head sits in the bottom-right corner
    z = d[m]
    p = np.stack([(u[m] - cx) / f * z, (v[m] - cy) / f * z, z], 1)
    rng = np.random.default_rng(seed)
    best = (0, None, None)
    for _ in range(iters):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        k = int((np.abs((p - a) @ n) < 0.015).sum())
        if k > best[0]:
            best = (k, a, n)
    _, a, n = best
    for th in (0.015, 0.01):
        q = p[np.abs((p - a) @ n) < th]
        a = q.mean(0)
        n = np.linalg.svd(q - a, full_matrices=False)[2][-1]
    if n[1] > 0:
        n = -n
    return np.degrees(np.arcsin(abs(n[2]))), abs(a @ n), np.degrees(np.arctan2(n[0], -n[1])), len(q) / len(p)


def trunk_pitch(iface):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

    ChannelFactoryInitialize(0, iface)
    pitch = []
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(lambda s: pitch.append(s.imu_state.rpy[1]), 10)
    time.sleep(1.0)
    if not pitch:
        sys.exit("[CALIB] no rt/lowstate: check the cable and --iface")
    return float(np.degrees(np.mean(pitch)))  # + = nose down


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iface", default="enp0s31f6")
    args = p.parse_args()
    pitch = trunk_pitch(args.iface)
    d = grab_depth()
    for f in (380.0, 385.0, 390.0):  # nominal depth focal length at 640x480; spread ~ +-0.4 deg
        tilt, h, roll, inl = fit_floor(d, f=f)
        print(f"[CALIB] f {f:.0f}: tilt {tilt:.1f} deg from the floor, {tilt - pitch:.1f} deg from the body"
              f" (trunk pitch {pitch:+.1f}), lens {h:.3f} m above the floor, roll {roll:+.1f} deg, floor {100 * inl:.0f}%")


if __name__ == "__main__":
    main()
