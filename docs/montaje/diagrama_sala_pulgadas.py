"""Room layout in inches for placing things with a tape measure (same layout as diagrama_sala.py).

    uv run --extra video python docs/montaje/diagrama_sala_pulgadas.py
Writes docs/montaje/sala_diagonal_pulgadas.png/.pdf: every object centre with its distances to the two walls of the
start corner (to the nearest 1/2 in), and a reference line (robot heading) to align the box and the tags.
``--recta``: goal straight ahead on the line (2.0, 0), GOAL tag 0.60 m left of it (experiment B, stage 3n);
writes sala_recta_pulgadas.png/.pdf.
"""

import argparse

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

import diagrama_sala as D

IN = 0.0254
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 11})


def inch(v):
    v = round(v / IN * 2) / 2
    return f"{v:.0f} in" if v == int(v) else f"{int(v)} ½ in"


def cota(ax, p, color, dx, dy, fy=0.5):
    """Dashed lines from the point to both walls, with the distances."""
    ax.plot([p[0], p[0]], [0, p[1]], ls=(0, (2, 2)), lw=0.8, color=color, zorder=2)
    ax.plot([0, p[0]], [p[1], p[1]], ls=(0, (2, 2)), lw=0.8, color=color, zorder=2)
    ax.text(p[0] + dx, p[1] * fy, inch(p[1]), color=color, fontsize=10.5, rotation=90, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)
    ax.text(p[0] * 0.5, p[1] + dy, inch(p[0]), color=color, fontsize=10.5, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)


def side(p_r):
    """'X in al frente, Y in a la izquierda/derecha' of a point in the robot start frame."""
    lat = "sobre la línea" if abs(p_r[1]) < 0.01 else inch(abs(p_r[1])) + (" a la izquierda" if p_r[1] > 0 else " a la derecha")
    return f"{inch(p_r[0])} al frente, {lat}"


def main():
    a = argparse.ArgumentParser(); a.add_argument("--recta", action="store_true"); args = a.parse_args()
    if args.recta:
        D.GOAL_R, D.GOAL_TAG_R = (2.0, 0.0), (2.0, 0.6)
    fig, ax = plt.subplots(figsize=(10, 9.6))
    W, H, U, N = D.W, D.H, D.U, D.N
    ax.set_xlim(-0.45, W + 0.35); ax.set_ylim(-0.5, H + 0.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Acomodo de la sala en pulgadas (vista desde arriba, a escala)", fontsize=14)
    ax.add_patch(Polygon([(0, 0), (W, 0), (W, H), (0, H)], fc="#f7f7f5", ec="black", lw=2.4, zorder=0))
    D.dim(ax, (0, -0.3), (W, -0.3), "pared de 131 in")
    D.dim(ax, (-0.3, 0), (-0.3, H), "pared de 121 in", rot=90)
    ax.text(-0.08, -0.12, "esquina de\narranque", fontsize=9.5, ha="right", va="top")
    r0, b, g = D.START, D.room(D.BOX_R), D.room(D.GOAL_R)
    t2, t3 = D.room(D.HOME_TAG_R), D.room(D.GOAL_TAG_R)
    ref = D.room((2.6, 0.0))
    ax.plot(*np.array([r0, ref]).T, color="#b03030", lw=1.2, zorder=1)
    ax.text(*(ref + 0.05 * U + 0.06 * N), "línea de referencia\n(hilo o cinta)", color="#b03030", fontsize=9.5,
            ha="left", va="center")
    D.poly(ax, r0, D.ROBOT, fc=D.BLUE, ec="black", lw=0.8, alpha=0.85, zorder=4)
    tip = r0 + 0.35 * U
    ax.add_patch(Polygon([tip + 0.09 * N, tip - 0.09 * N, tip + 0.12 * U], fc=D.BLUE, ec="black", lw=0.8, zorder=4))
    D.poly(ax, b, D.BOX, fc=D.GRAY, ec="black", lw=0.9, zorder=3)
    D.tag(ax, b, 0.12, "", (0, 0))
    D.poly(ax, g, D.BOX, fc="none", ec=D.GREEN, lw=1.6, ls="--", zorder=3)
    D.tag(ax, t2, 0.15, "", (0, 0)); D.tag(ax, t3, 0.15, "", (0, 0))
    rel = {"Centro de la caja (ID 1)": D.BOX_R, "Centro de la meta (cinta)": D.GOAL_R,
           "Centro del tag ID 2 (HOME)": D.HOME_TAG_R, "Centro del tag ID 3 (META)": D.GOAL_TAG_R}
    items = [("Centro del robot", r0, D.BLUE, (0.45, -0.35), 0.07, 0.5), ("Centro de la caja (ID 1)", b, "#444444", (-0.6, 0.35), 0.07, 0.5),
             ("Centro de la meta (cinta)", g, D.GREEN, (0.45, -0.45), 0.07, 0.45), ("Centro del tag ID 2 (HOME)", t2, "#222222", (0.55, -0.3), -0.07, 0.3),
             ("Centro del tag ID 3 (META)", t3, "#222222", (-0.75, 0.25) if args.recta else (-0.7, 0.3), 0.07, 0.75), ("Punto de la línea", ref, "#b03030", (0.0, 0.0), 0, 0)]
    for k, (name, p, col, off, dx, fy) in enumerate(items[:5]):
        cota(ax, p, col, dx, 0.07, fy)
        txt = f"{name}\n{inch(p[0])} · {inch(p[1])}" + (f"\n({side(rel[name])})" if name in rel else "")
        ax.annotate(txt, p, xytext=p + np.array(off), fontsize=10, ha="center",
                    color=col, arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"), zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
    ax.plot(*ref, "o", color="#b03030", ms=4)
    notas = ["Cada punto: distancia a la pared de 121 in · distancia a la pared de 131 in (cotas punteadas).",
             f"Línea de referencia: del centro del robot al punto ({inch(ref[0])} · {inch(ref[1])}). Robot, caja y tags",
             "con sus lados paralelos a esa línea. La caja queda sobre ella; la meta, " + ("también sobre la línea; el tag ID 3, 23 ½ in a su izquierda." if args.recta else "12 in a la derecha de la línea."),
             "Entre paréntesis: desde el centro del robot, medido a lo largo de la línea y de lado (izquierda/derecha vistas desde el robot).",
             "Tags: la franja gris es el lado del texto grande, hacia el robot. Tag de la caja igual."]
    for k, s in enumerate(notas):
        ax.text(0.0, -0.42 - 0.0 - 0.0, "", fontsize=1)
        fig.text(0.06, 0.095 - 0.022 * k, s, fontsize=10, color="#333333")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.95, bottom=0.14)
    here = os.path.dirname(os.path.abspath(__file__))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(here, f"sala_{'recta' if args.recta else 'diagonal'}_pulgadas.{ext}"), dpi=150)
    for name, p, *_ in items:
        print(f"{name:28s} {inch(p[0]):>9s} desde la pared de 121 in, {inch(p[1]):>9s} desde la pared de 131 in"
              + (f"  ({side(rel[name])})" if name in rel else ""))


if __name__ == "__main__":
    main()
