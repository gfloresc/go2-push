"""Top view of the test room (131 x 121 in) for the first real push, robot starting in a corner along the diagonal.

    uv run --extra video python docs/montaje/diagrama_sala.py [sim_dir]
Writes docs/montaje/sala_diagonal.png and .pdf. With sim_dir, overlays the MuJoCo paths saved there as
*.room.npy (robot xy, box xy already in the room frame).
Room frame: origin at the start corner, x along the 131 in wall (on the robot's right), y along the 121 in wall.
"""

import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 11})
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 131 * 0.0254, 121 * 0.0254
TH = np.arctan2(H, W)  # robot heading: toward the opposite corner
U, N = np.array([np.cos(TH), np.sin(TH)]), np.array([-np.sin(TH), np.cos(TH)])
START = np.array([0.80, 0.80])
# layout in the robot start frame (x forward, y left), as run in MuJoCo
BOX_R, GOAL_R, HOME_TAG_R, GOAL_TAG_R = (1.0, 0.0), (2.0, -0.3), (1.2, -0.5), (2.0, 0.3)  # HOME at 1.2: visible from the start
BOX = (0.23, 0.23)  # box 2 (23 x 23 x 9 cm)
ROBOT = (0.70, 0.31)
BLUE, GREEN, GRAY, DARK = "#3b5b8c", "#2e8b57", "#c9c9c9", "#333333"


def room(p):
    return START + p[0] * U + p[1] * N


def poly(ax, c, size, **kw):
    """Rectangle of size (along heading, across) centred at c, aligned with the robot heading."""
    pts = [c + sx * size[0] / 2 * U + sy * size[1] / 2 * N for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ax.add_patch(Polygon(pts, closed=True, **kw))


def tag(ax, c, side, label, offset):
    poly(ax, c, (side + 0.04, side + 0.04), fc="white", ec=DARK, lw=0.6, zorder=4)
    poly(ax, c, (side, side), fc="black", ec="none", zorder=5)
    poly(ax, c - (side / 2 + 0.04) * U, (0.025, side), fc="#8a8a8a", ec="none", zorder=5)  # printed-text side
    if label:
        ax.annotate(label, c, xytext=c + np.array(offset), fontsize=10, ha="center", va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"), zorder=6)


def dim(ax, p, q, text, rot=0, off=(0, 0)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="<|-|>", mutation_scale=8, lw=0.8, color=DARK, zorder=3))
    ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="center", fontsize=10,
            rotation=rot, bbox=dict(fc="white", ec="none", pad=1.0), zorder=3)


def main(sim_dir=None):
    fig, ax = plt.subplots(figsize=(10, 9.4))
    ax.set_xlim(-0.45, W + 0.35)
    ax.set_ylim(-0.45, H + 0.35)
    ax.set_aspect("equal")
    ax.grid(True, ls=":", lw=0.5, color="#b0b0b0")
    ax.set_xticks(np.arange(0, W + 0.01, 0.5))
    ax.set_yticks(np.arange(0, H + 0.01, 0.5))
    ax.set_xlabel("Distancia a lo largo de la pared de 131 in [m]")
    ax.set_ylabel("Distancia a lo largo de la pared de 121 in [m]")
    ax.set_title("Sala de pruebas 131 × 121 in (3.33 × 3.07 m), vista desde arriba, a escala")
    ax.add_patch(Polygon([(0, 0), (W, 0), (W, H), (0, H)], fc="#f7f7f5", ec="black", lw=2.4, zorder=0))
    dim(ax, (0, -0.25), (W, -0.25), "131 in = 3.33 m")
    dim(ax, (-0.25, 0), (-0.25, H), "121 in = 3.07 m", rot=90)
    ax.plot([0, W], [0, H], ls=(0, (6, 4)), lw=0.8, color="#9a9a9a", zorder=1)
    ax.text(W * 0.86, H * 0.86 + 0.12, "diagonal", color="#7a7a7a", fontsize=9, rotation=np.degrees(TH),
            ha="center")

    if sim_dir:
        for k, f in enumerate(sorted(glob.glob(os.path.join(sim_dir, "chica*.room.npy")))):
            p = np.load(f)
            ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=1.0, alpha=0.7, zorder=2,
                    label="Robot en MuJoCo (2 corridas)" if k == 0 else None)
            ax.plot(p[:, 2], p[:, 3], color="#6d6d6d", lw=1.0, alpha=0.9, zorder=2,
                    label="Centro de la caja en MuJoCo" if k == 0 else None)

    r0 = START
    poly(ax, r0, ROBOT, fc=BLUE, ec="black", lw=0.8, alpha=0.85, zorder=4, label="Robot (arranque)")
    tip = r0 + 0.35 * U
    ax.add_patch(Polygon([tip + 0.09 * N, tip - 0.09 * N, tip + 0.12 * U], fc=BLUE, ec="black", lw=0.8, zorder=4))
    dim(ax, (0, 0.15), (r0[0], 0.15), f"{r0[0]:.2f} m")
    dim(ax, (0.15, 0), (0.15, r0[1]), f"{r0[1]:.2f} m", rot=90)
    ax.annotate(f"Centro del robot ({r0[0]:.2f}, {r0[1]:.2f})\nmirando a la esquina opuesta", r0,
                xytext=r0 + np.array([0.95, -0.42]), fontsize=10, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"))

    b = room(BOX_R)
    poly(ax, b, BOX, fc=GRAY, ec="black", lw=0.9, zorder=3, label="Caja 23 × 23 × 9 cm (inicio)")
    tag(ax, b, 0.12, "", (0, 0))
    ax.annotate(f"Caja, ID 1 en la tapa\n({b[0]:.2f}, {b[1]:.2f})", b, xytext=b + np.array([-0.85, 0.30]),
                fontsize=10, ha="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"))

    g = room(GOAL_R)
    poly(ax, g, BOX, fc="none", ec=GREEN, lw=1.6, ls="--", zorder=3, label="Meta: contorno con cinta")
    ax.annotate(f"Meta ({g[0]:.2f}, {g[1]:.2f})", g, xytext=g + np.array([0.15, -0.55]), fontsize=10,
                color=GREEN, ha="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=GREEN))

    t2, t3 = room(HOME_TAG_R), room(GOAL_TAG_R)
    tag(ax, t2, 0.15, f"ID 2 (HOME)\n({t2[0]:.2f}, {t2[1]:.2f})", (0.75, 0.0))
    tag(ax, t3, 0.15, f"ID 3 (META)\n({t3[0]:.2f}, {t3[1]:.2f})", (-0.75, 0.25))
    ax.plot(*np.array([g, t3]).T, color=GREEN, lw=0.8, ls=":", zorder=3)
    ax.text(*(0.5 * (g + t3) + 0.12 * U), "0.60 m", fontsize=9.5, color=GREEN, ha="center", va="center",
            rotation=np.degrees(TH) - 90)

    ax.add_patch(Polygon([(0, 0)] * 3, fc="black", label="Tag (15 cm piso, 12 cm caja)"))
    ax.add_patch(Polygon([(0, 0)] * 3, fc="#8a8a8a", label="Lado del texto del tag (hacia el robot)"))
    ax.legend(loc="lower right", bbox_to_anchor=(W - 0.04, 0.20), bbox_transform=ax.transData, fontsize=9.5, framealpha=0.95)
    ax.text(W - 0.05, 0.08, "Todo alineado con la diagonal; medidas en metros desde la esquina de arranque",
            fontsize=9, ha="right", color="#555555")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"sala_diagonal.{ext}"), dpi=150)
    for name, p in (("robot", r0), ("caja", b), ("meta", g), ("ID 2", t2), ("ID 3", t3)):
        print(f"{name:6s} x {p[0]:.2f} m ({p[0] / 0.0254:.0f} in)  y {p[1]:.2f} m ({p[1] / 0.0254:.0f} in)")


if __name__ == "__main__":
    main(*sys.argv[1:])
