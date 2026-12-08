"""Layout measured from the robot (any room), in inches: experiment B, stage 3n, GOAL tag on the line past the goal.

    uv run --extra video python docs/montaje/diagrama_linea_pulgadas.py
Writes docs/montaje/linea_pulgadas.png/.pdf. Matches run_push.py --goal 2.0 0 0 --goal_tag 0.6 0 --no_home.
"""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 11})
IN = 0.0254
BLUE, GREEN, RED, GRAY, DARK = "#3b5b8c", "#2e8b57", "#b03030", "#c9c9c9", "#333333"
BOX_X, GOAL_X, TAG_X = 1.0, 2.0, 2.6  # [m] from the robot centre, on the line
BOX, ROBOT = 0.23, (0.70, 0.31)


def inch(v):
    v = round(v / IN * 2) / 2
    return f"{v:.0f} in" if v == int(v) else f"{int(v)} ½ in"


def square(ax, x, side, **kw):
    ax.add_patch(Rectangle((x - side / 2, -side / 2), side, side, **kw))


def floor_tag(ax, x, side=0.15):
    square(ax, x, side + 0.04, fc="white", ec=DARK, lw=0.6, zorder=4)
    square(ax, x, side, fc="black", ec="none", zorder=5)


def dim(ax, x, y, text):
    ax.add_patch(FancyArrowPatch((0, y), (x, y), arrowstyle="<|-|>", mutation_scale=9, lw=0.9, color=DARK, zorder=3))
    ax.plot([x, x], [y - 0.04, y + 0.04], color=DARK, lw=0.9)
    ax.text(x / 2, y + 0.045, text, ha="center", va="bottom", fontsize=11, bbox=dict(fc="white", ec="none", pad=0.6))


def main():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(-0.55, 3.0); ax.set_ylim(-1.05, 0.62); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Acomodo medido desde el robot (vista desde arriba, a escala)", fontsize=14)
    ax.plot([0, 2.9], [0, 0], color=RED, lw=1.2, zorder=1)
    ax.text(2.92, 0.0, "línea\n(hilo o cinta)", color=RED, fontsize=9.5, va="center")
    # robot, nose toward +x
    ax.add_patch(Rectangle((-ROBOT[0] / 2, -ROBOT[1] / 2), ROBOT[0], ROBOT[1], fc=BLUE, ec="black", lw=0.8, alpha=0.85, zorder=4))
    tip = ROBOT[0] / 2
    ax.add_patch(Polygon([(tip, 0.09), (tip, -0.09), (tip + 0.12, 0)], fc=BLUE, ec="black", lw=0.8, zorder=4))
    ax.plot(0, 0, "o", color="white", ms=5, mec="black", zorder=6)
    # box with its four corner tags; back corners toward the robot
    square(ax, BOX_X, BOX, fc=GRAY, ec="black", lw=0.9, zorder=3)
    q = BOX / 2 - 0.052
    for dx in (-q, q):
        for dy in (-q, q):
            ax.add_patch(Rectangle((BOX_X + dx - 0.04, dy - 0.04), 0.08, 0.08, fc="black", ec="white", lw=1.5, zorder=4))
    # goal outline and GOAL tag
    square(ax, GOAL_X, BOX, fc="none", ec=GREEN, lw=1.6, ls="--", zorder=3)
    ax.plot(GOAL_X, 0, "+", color=GREEN, ms=10, mew=1.5, zorder=4)
    floor_tag(ax, TAG_X)
    dim(ax, BOX_X, -0.32, inch(BOX_X)); dim(ax, GOAL_X, -0.55, inch(GOAL_X)); dim(ax, TAG_X, -0.78, inch(TAG_X))
    lab = dict(fontsize=10.5, ha="center", va="bottom")
    ax.text(0, 0.24, "Centro del robot\n(entre las patas de\nadelante y las de atrás)", color=BLUE, **lab)
    ax.text(BOX_X, 0.2, "Centro de la caja\n(tags 12 y 13 hacia el robot)", color="#444444", **lab)
    ax.text(GOAL_X, 0.2, "Centro de la meta\n(cinta)", color=GREEN, **lab)
    ax.text(TAG_X, 0.2, "Centro del tag\nID 3 (GOAL)", color=DARK, **lab)
    notas = ["Todo sobre la línea que sale del centro del robot hacia donde mira; distancias medidas a lo largo de la línea.",
             "Caja cuadrada con sus lados paralelos a la línea. Tag ID 3: en cualquier orientación (solo se usa su posición). El tag ID 2 (HOME) ya no se usa: quitarlo.",
             "Dejar libres ~1 m a los lados y detrás del robot, y ~1 m más allá del tag ID 3."]
    for k, s in enumerate(notas):
        fig.text(0.05, 0.10 - 0.035 * k, s, fontsize=10.5, color=DARK)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.14)
    here = os.path.dirname(os.path.abspath(__file__))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(here, f"linea_pulgadas.{ext}"), dpi=150)
    print(f"caja {inch(BOX_X)}, meta {inch(GOAL_X)}, tag ID 3 {inch(TAG_X)}")


if __name__ == "__main__":
    main()
