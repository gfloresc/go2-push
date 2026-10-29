# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1 figures from the posture-grid evaluations.

1. Posture tracking error over the reachable (pitch, h) set, walking at 0.5 m/s.
2. Newton vs PhysX (policy trained in Newton, evaluated in both without retraining).

.. code-block:: bash

    uv run --extra rsl-rl python scripts/plot_stage1.py --run logs/rsl_rl/go2_loco_flat_real/<run>
"""

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from go2_push.tasks.locomotion.config.go2.flat_env_cfg import GO2_POSTURE_LIMITS
from go2_push.tasks.locomotion.mdp import posture_slack

BLUE, AQUA, INK = "#2a78d6", "#1baf7a", "#2b2b2b"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": True,
    "legend.edgecolor": "0.7",
    "legend.fancybox": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def load(path):
    with open(path) as f:
        return json.load(f)["rows"]


def posture_map(ax, rows, key, scale, label):
    """Heat map of a per-posture metric over the reachable set; outline the push region."""
    hs = sorted({round(r["h_cmd"], 3) for r in rows})
    ps = sorted({round(math.degrees(r["pitch_cmd"]), 1) for r in rows})
    grid = np.full((len(hs), len(ps)), np.nan)
    for r in rows:
        if r[key] is not None:
            grid[hs.index(round(r["h_cmd"], 3)), ps.index(round(math.degrees(r["pitch_cmd"]), 1))] = scale * r[key]
    dp, dh = ps[1] - ps[0], hs[1] - hs[0]
    mesh = ax.pcolormesh(
        np.array(ps + [ps[-1] + dp]) - dp / 2, np.array(hs + [hs[-1] + dh]) - dh / 2, grid, cmap="Blues", shading="flat",
        vmin=0.0, edgecolors="white", linewidth=0.6,
    )
    # reachable-set boundary
    P, H = np.meshgrid(np.linspace(-45, 45, 361), np.linspace(0.12, 0.40, 281))
    slack = posture_slack(torch.tensor(H), torch.tensor(np.radians(P)), GO2_POSTURE_LIMITS).numpy()
    ax.contour(P, H, slack, levels=[0.0], colors=INK, linewidths=1.0)
    # pushing region used in training (nose-down 5-30 deg)
    for x in (5.0, 30.0):
        ax.axvline(x, color=INK, linestyle="--", linewidth=0.7)
    ax.text(17.5, 0.385, "Push region", ha="center", va="top", fontsize=8, color=INK)
    ax.set_xlabel(r"Pitch command [deg] (nose down $>0$)")
    ax.set_ylabel(r"Height command $h$ [m]")
    ax.set_xlim(-45, 45)
    ax.set_ylim(0.12, 0.40)
    cb = plt.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label(label)
    cb.outline.set_linewidth(0.8)


def summary(rows, mode, key, scale=1.0):
    sel = [r for r in rows if r["mode"] == mode]
    if key == "fall_rate":
        return 100.0 * sum(r[key] for r in sel) / len(sel)
    vals = [r[key] for r in sel if r[key] is not None]
    return scale * sum(vals) / len(vals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run directory with eval_newton_mjwarp.json and eval_ovphysx.json")
    parser.add_argument("--out", default="figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    newton = load(os.path.join(args.run, "eval_newton_mjwarp.json"))
    physx = load(os.path.join(args.run, "eval_ovphysx.json"))

    # 1. posture tracking over the reachable set (walking, Newton)
    walk = [r for r in newton if r["mode"] == "walk"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)
    posture_map(axes[0], walk, "err_h", 100.0, r"Mean $|e_h|$ [cm]")
    posture_map(axes[1], walk, "err_pitch", 180.0 / math.pi, r"Mean $|e_\theta|$ [deg]")
    for ax, tag in zip(axes, ("(a)", "(b)")):
        ax.text(0.02, 0.97, tag, transform=ax.transAxes, va="top", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"stage1_posture_tracking.{ext}"))

    # 2. Newton vs PhysX per mode
    modes, names = ["stand", "walk", "turn"], ["Stand", "Walk", "Turn"]
    metrics = [
        ("fall_rate", 1.0, "Falls [%]"),
        ("err_vx", 1.0, r"Mean $|e_{v_x}|$ [m/s]"),
        ("err_wz", 1.0, r"Mean $|e_{\omega_z}|$ [rad/s]"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), constrained_layout=True)
    x = np.arange(len(modes))
    w = 0.36
    for ax, (key, scale, label) in zip(axes, metrics):
        a = [summary(newton, m, key, scale) for m in modes]
        b = [summary(physx, m, key, scale) for m in modes]
        ax.bar(x - w / 2 - 0.01, a, w, color=BLUE, label="Newton (training)")
        ax.bar(x + w / 2 + 0.01, b, w, color=AQUA, hatch="////", edgecolor="white", linewidth=0.0, label="PhysX (unseen)")
        ax.set_xticks(x, names)
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.35 * max(a + b))
        ax.grid(axis="y", color="0.9", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"stage1_newton_vs_physx.{ext}"))
    print(f"saved figures to {args.out}/")


if __name__ == "__main__":
    main()
