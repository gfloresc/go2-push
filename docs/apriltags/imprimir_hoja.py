"""One letter sheet with the four lid tags of the big box (52 x 31 x 21 cm), "sheet" layout of
deploy/go2_deploy/tags.py: docs/apriltags/imprimir_hoja.pdf, plus the placement drawing
docs/apriltags/colocar_hoja.png.

The sheet is taped at the lid centre, its long side along the 52 cm side; the top of the page points
in the push direction (away from the robot, which faces a 31 cm side).
Run: python3 docs/apriltags/imprimir_hoja.py
"""

import os
import sys

from PIL import Image
from reportlab.lib.colors import Color, black
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "deploy"))
try:
    import cv2  # noqa: F401  (go2_deploy.tags imports it; only its geometry is used here)
except Exception:  # broken cv2 build (NumPy 2) on this PC
    from unittest import mock
    sys.modules["cv2"] = mock.MagicMock()
from go2_deploy import tags as TG  # noqa: E402

BIG = (0.52, 0.31, 0.21)
GRAY, BLUE = Color(0.4, 0.4, 0.4), Color(0.12, 0.30, 0.55)
W, H = letter


def tag_square(tag_id):
    """The official PNG cropped to the black square (square at 708, side 2832 of 4248)."""
    im = Image.open(os.path.join(HERE, f"tag36h11_id{tag_id:05d}.png"))
    return ImageReader(im.crop((708, 708, 708 + 2832, 708 + 2832)))


def sheet(path):
    c = canvas.Canvas(path, pagesize=letter)
    cx, cy = W / 2, H / 2
    side = TG.CORNER_TAG * 100 * cm
    for tid, (ox, oy) in TG.lid_tags(BIG, "sheet").items():
        px, py = cx - oy * 100 * cm, cy + ox * 100 * cm  # box x up the page, box y to the left
        c.drawImage(tag_square(tid), px - side / 2, py - side / 2, side, side)
    # centre mark, push arrow, labels and a 10 cm ruler, all in the gap between the tag rows
    c.setStrokeColor(GRAY); c.setLineWidth(0.8)
    c.line(cx - 0.6 * cm, cy, cx + 0.6 * cm, cy); c.line(cx, cy - 0.6 * cm, cx, cy + 0.6 * cm)
    c.setFillColor(BLUE); c.setStrokeColor(BLUE); c.setLineWidth(2)
    c.line(cx, cy + 1.0 * cm, cx, cy + 2.6 * cm)
    p = c.beginPath(); p.moveTo(cx, cy + 3.1 * cm); p.lineTo(cx - 0.25 * cm, cy + 2.55 * cm); p.lineTo(cx + 0.25 * cm, cy + 2.55 * cm)
    p.close(); c.drawPath(p, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 10); c.drawCentredString(cx, cy + 3.35 * cm, "EMPUJE (lejos del robot)")
    c.setFillColor(GRAY); c.setFont("Helvetica", 8.5)
    c.drawCentredString(cx, cy - 1.1 * cm, "Caja grande 52 x 31 x 21 cm - tags 20 a 23 - centro de la hoja = centro de la tapa")
    c.drawCentredString(cx, cy - 1.55 * cm, "Lado largo de la hoja paralelo al lado de 52 cm. Imprimir al 100 % (tamano real).")
    y = cy - 2.6 * cm
    c.setStrokeColor(black); c.setLineWidth(1)
    c.line(cx - 5 * cm, y, cx + 5 * cm, y)
    for k in range(11):
        h = 0.3 * cm if k % 5 == 0 else 0.18 * cm
        c.line(cx - 5 * cm + k * cm, y, cx - 5 * cm + k * cm, y + h)
    c.setFillColor(black); c.setFont("Helvetica", 8)
    c.drawCentredString(cx, y - 0.4 * cm, "10 cm: medir; si no da 10 cm, la impresora escalo la hoja")
    c.showPage(); c.save()


def placement(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrow, Rectangle

    plt.rcParams.update({"font.family": "serif", "font.size": 11})
    fig, ax = plt.subplots(figsize=(7.2, 9.6), dpi=130)
    L, Wd = BIG[0] * 100, BIG[1] * 100  # lid: 52 along x (up), 31 along y (left)
    sw, sh = W / cm, H / cm
    ax.add_patch(Rectangle((-Wd / 2, -L / 2), Wd, L, fc="#d9c3a0", ec="#555555", lw=1.5))
    ax.add_patch(Rectangle((-sw / 2, -sh / 2), sw, sh, fc="white", ec="#1f4e8c", lw=1.5))
    s = TG.CORNER_TAG * 100
    for tid, (ox, oy) in TG.lid_tags(BIG, "sheet").items():
        px, py = -oy * 100, ox * 100
        ax.add_patch(Rectangle((px - s / 2, py - s / 2), s, s, fc="black"))
        ax.text(px, py, str(tid), color="white", ha="center", va="center", fontsize=12, weight="bold")
    ax.add_patch(FancyArrow(0, 2, 0, 6, width=0.5, head_width=1.6, head_length=1.6, color="#1f4e8c"))
    ax.text(0, -2.5, "hoja carta\ncentrada", ha="center", va="center", color="#1f4e8c")
    # distances from the sheet to the lid edges
    gx, gy = (Wd - sw) / 2, (L - sh) / 2
    ax.annotate("", (-Wd / 2, -16), (-sw / 2, -16), arrowprops=dict(arrowstyle="<->", color="#2e7d32"))
    ax.text(-Wd / 2 + gx / 2, -17.5, f"{gx:.1f} cm", ha="center", va="top", color="#2e7d32")
    ax.annotate("", (Wd / 2, -16), (sw / 2, -16), arrowprops=dict(arrowstyle="<->", color="#2e7d32"))
    ax.text(Wd / 2 - gx / 2, -17.5, f"{gx:.1f} cm", ha="center", va="top", color="#2e7d32")
    ax.annotate("", (4, L / 2), (4, sh / 2), arrowprops=dict(arrowstyle="<->", color="#2e7d32"))
    ax.text(5, L / 2 - gy / 2, f"{gy:.1f} cm", va="center", color="#2e7d32")
    ax.annotate("", (4, -L / 2), (4, -sh / 2), arrowprops=dict(arrowstyle="<->", color="#2e7d32"))
    ax.text(5, -L / 2 + gy / 2, f"{gy:.1f} cm", va="center", color="#2e7d32")
    ax.text(Wd / 2 + 1, 0, "52 cm", rotation=90, va="center", color="#555555")
    ax.text(0, L / 2 + 1.2, "31 cm", ha="center", color="#555555")
    # robot behind the near short side
    ax.add_patch(FancyArrow(0, -L / 2 - 9, 0, 5.5, width=2.2, head_width=5, head_length=2.5, color="#777777"))
    ax.text(0, -L / 2 - 10.5, "robot (empuja este lado de 31 cm)", ha="center", va="top", color="#555555")
    ax.text(-Wd / 2 - 1, L / 2 - 2, "empuje\n↑", ha="right", va="top", color="#1f4e8c")
    ax.set_xlim(-Wd / 2 - 8, Wd / 2 + 8); ax.set_ylim(-L / 2 - 15, L / 2 + 4)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Tapa de la caja grande vista desde arriba")
    fig.tight_layout(); fig.savefig(path)


if __name__ == "__main__":
    sheet(os.path.join(HERE, "imprimir_hoja.pdf"))
    placement(os.path.join(HERE, "colocar_hoja.png"))
    print("docs/apriltags/imprimir_hoja.pdf, docs/apriltags/colocar_hoja.png")
