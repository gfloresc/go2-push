"""Command tracking in a sim2sim run: controller log (commands) vs MuJoCo ground truth, per segment.

    python sim/analyze_loco.py ctrl.npz truth.npy
"""

import math
import sys

import numpy as np


def quat_to_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def main(ctrl_path, truth_path, settle=1.0):
    c, tr = np.load(ctrl_path), np.load(truth_path)
    t_tr = tr[:, 0]
    # body-frame velocities and posture from the ground truth
    body = []
    for row in tr:
        R = quat_to_rot(row[5:9])
        v_b, w_b = R.T @ row[9:12], R.T @ row[12:15]
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        body.append([v_b[0], v_b[1], w_b[2], row[4], math.asin(np.clip(g_b[0], -1, 1)), math.acos(np.clip(-g_b[2], -1, 1))])
    body = np.array(body)

    pol = c["mode"] == "POLICY"
    t, cmd = c["t"][pol], c["command"][pol]
    # segments of constant command
    change = np.r_[True, np.any(np.abs(np.diff(cmd, axis=0)) > 1e-6, axis=1)]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], len(t)]
    print(f"{'command (vx vy wz h pitch)':38s} | {'measured mean':38s} | max tilt")
    errs = []
    for s, e in zip(starts, ends):
        sel = (t_tr > t[s] + settle) & (t_tr < t[e - 1])
        if sel.sum() < 10:
            continue
        m = body[sel, :5].mean(0)
        k = cmd[s]
        errs.append(np.abs(m - k))
        fmt = lambda v: f"{v[0]:+.2f} {v[1]:+.2f} {v[2]:+.2f} {v[3]:.3f} {math.degrees(v[4]):+5.1f}°"  # noqa: E731
        print(f"{fmt(k):38s} | {fmt(m):38s} | {math.degrees(body[sel, 5].max()):4.1f}°")
    errs = np.array(errs)
    print(f"mean |error|: vx {errs[:, 0].mean():.3f} m/s, vy {errs[:, 1].mean():.3f} m/s, wz {errs[:, 2].mean():.3f} rad/s, "
          f"h {100 * errs[:, 3].mean():.1f} cm, pitch {math.degrees(errs[:, 4].mean()):.1f}°")
    pol_t = (t_tr > t[0]) & (t_tr < t[-1])
    print(f"max tilt during the policy: {math.degrees(body[pol_t, 5].max()):.1f}°, "
          f"min base height {body[pol_t, 3].min():.3f} m")


if __name__ == "__main__":
    main(*sys.argv[1:3])
