"""Summary of a push sim2sim run: max box tilt, mean commands while pushing, late steps.

    python sim/analyze_push.py <out_dir>/<case>   (reads <case>.truth.npy and <case>.push.npz)
"""

import math
import sys

import numpy as np

base = sys.argv[1]
truth = np.load(base + ".truth.npy")
push = np.load(base + ".push.npz")
qw, qx, qy, qz = truth[:, 18:22].T  # box quaternion
up_z = 1 - 2 * (qx**2 + qy**2)
tilt = np.degrees(np.arccos(np.clip(up_z, -1, 1))).max()
cmd = push["cmd"] if "cmd" in push.files else np.zeros((1, 5))
base_h = truth[:, 4]
print(f"box tilt max {tilt:.0f} deg | cmd mean vx {cmd[:, 0].mean():.2f} wz|{np.abs(cmd[:, 2]).mean():.2f}| "
      f"h {cmd[:, 3].mean():.2f} pitch {math.degrees(cmd[:, 4].mean()):+.0f} deg | base h min {base_h.min():.2f}")
