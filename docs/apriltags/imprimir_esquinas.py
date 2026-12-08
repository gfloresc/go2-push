"""Printable true-scale sheets of the corner lid tags (stage 3m/3n): docs/apriltags/imprimir_esquinas.pdf.

Page 1: what to do with the old tags and where each new one goes (top view of both lids, 1:4).
Pages 2-3: the four 8 cm tags of each box (1 cm white margin, 10 cm sheets), laid out as they go on the lid,
the top of the page toward the push direction (away from the robot). Geometry from deploy/go2_deploy/tags.py.
Run: python3 docs/apriltags/imprimir_esquinas.py
"""

import os
import sys

from PIL import Image
from reportlab.lib.colors import Color, black, white
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "deploy"))
from go2_deploy import tags as TG  # noqa: E402

GRAY, LIGHT, BLUE = Color(0.35, 0.35, 0.35), Color(0.75, 0.75, 0.75), Color(0.12, 0.30, 0.55)
W, H = letter
TAG, MARGIN = TG.CORNER_TAG * 100, 1.0  # black square and white margin [cm]
SHEET = TAG + 2 * MARGIN
BOXES = [  # (name, size, centre tag id, centre tag action)
    ("Caja chica 23 × 23 × 9 cm", (0.23, 0.23, 0.09), 1, "Quitar el tag viejo ID 1 (o taparlo con los nuevos)"),
    ("Caja grande 52 × 31 × 21 cm", (0.52, 0.31, 0.21), 0, "Dejar el tag viejo ID 0 en el centro"),
]
CORNER_NAME = ["adelante izquierda", "adelante derecha", "atrás izquierda", "atrás derecha"]


def tag_image(tag_id):
    """The tag PNG cropped to the black square plus the 1 cm margin (official PNG: square at 708, side 2832 of 4248)."""
    im = Image.open(os.path.join(HERE, f"tag36h11_id{tag_id:05d}.png"))
    m = round(2832 * MARGIN / TAG)
    return ImageReader(im.crop((708 - m, 708 - m, 708 + 2832 + m, 708 + 2832 + m)))


def arrow(c, x, y, length, label=None, size=9):
    c.setStrokeColor(BLUE); c.setFillColor(BLUE); c.setLineWidth(1.6)
    c.line(x, y, x, y + length - 0.25 * cm)
    p = c.beginPath(); p.moveTo(x, y + length); p.lineTo(x - 0.18 * cm, y + length - 0.35 * cm)
    p.lineTo(x + 0.18 * cm, y + length - 0.35 * cm); p.close(); c.drawPath(p, fill=1, stroke=0)
    if label:
        c.setFont("Helvetica-Bold", size); c.drawString(x + 0.3 * cm, y + length - 0.3 * cm, label)


def lid_diagram(c, x0, y0, name, size, centre, action, scale=0.25):
    """Top view of the lid: push direction (box +x) up the page, box +y to the left."""
    L, Wd = size[0] * 100 * scale * cm, size[1] * 100 * scale * cm
    cx, cy = x0 + Wd / 2, y0 + L / 2
    c.setFillColor(Color(0.93, 0.87, 0.76)); c.setStrokeColor(GRAY); c.setLineWidth(1)
    c.rect(x0, y0, Wd, L, fill=1)
    for tid, (ox, oy) in TG.lid_tags(size, "corners").items():
        s = (SHEET if tid != centre else TG.TAG_SIZE[centre] * 100 + 4) * scale * cm
        px, py = cx - oy * 100 * scale * cm, cy + ox * 100 * scale * cm  # box y left -> page -x
        c.setFillColor(white); c.rect(px - s / 2, py - s / 2, s, s, fill=1, stroke=0)
        b = TG.TAG_SIZE[tid] * 100 * scale * cm
        c.setFillColor(black); c.rect(px - b / 2, py - b / 2, b, b, fill=1, stroke=0)
        c.setFillColor(white); c.setFont("Helvetica-Bold", 8); c.drawCentredString(px, py - 3, str(tid))
    if centre not in TG.lid_tags(size, "corners"):  # old centre tag to remove
        s = (TG.TAG_SIZE[centre] * 100 + 4) * scale * cm
        c.setStrokeColor(Color(0.7, 0.1, 0.1)); c.setLineWidth(1.2); c.setDash(3, 2)
        c.rect(cx - s / 2, cy - s / 2, s, s); c.line(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)
        c.line(cx - s / 2, cy + s / 2, cx + s / 2, cy - s / 2); c.setDash()
    c.setFillColor(black); c.setFont("Helvetica-Bold", 10); c.drawString(x0, y0 + L + 0.9 * cm, name)
    c.setFont("Helvetica", 8.5); c.setFillColor(GRAY); c.drawString(x0, y0 + L + 0.4 * cm, action)
    arrow(c, x0 + Wd + 0.6 * cm, cy - 1.2 * cm, 2.4 * cm, "empuje")
    # robot side
    c.setFillColor(GRAY); c.setFont("Helvetica", 8); c.drawCentredString(cx, y0 - 0.5 * cm, "robot de este lado")
    c.setStrokeColor(GRAY); c.setLineWidth(1)
    c.line(cx, y0 - 0.25 * cm, cx, y0 - 0.05 * cm)


def page_instructions(c):
    c.setFont("Helvetica-Bold", 16); c.drawString(2 * cm, H - 2.2 * cm, "Tags de esquina para las cajas (etapa 3n)")
    lines = [
        "1. Imprimir al 100 % (\"tamaño real\", sin ajustar a la página), en papel mate. Comprobar la regla de 10 cm",
        "   de las páginas 2 y 3: cada cuadro negro debe medir 8.0 cm.",
        "2. Recortar por las líneas punteadas: cada pieza queda de 10 × 10 cm (cuadro negro de 8 cm y 1 cm blanco).",
        "   Recortar y pegar de una en una, copiando la posición de la plantilla: cada ID va en una esquina fija.",
        "3. Todas las flechas \"empuje\" apuntan igual: lejos del robot, en la dirección en que se empuja la caja.",
        "   La parte de arriba de cada pieza (arriba en la plantilla) va hacia la meta; en la caja grande,",
        "   igual que el tag ID 0 que ya está pegado (su texto de arriba lejos del robot).",
        "4. Cada pieza va pegada a la esquina, con su borde a 2 mm de los bordes de la tapa. Bien plana: sin",
        "   burbujas ni cinta encima del cuadro negro (la cinta brilla). Pegamento en barra o cinta doble cara.",
        "5. Caja chica: quitar el tag viejo ID 1. Si no sale sin romper el cartón, pegar las cuatro piezas",
        "   encima; lo que quede visible del ID 1 ya no se puede leer y no estorba.",
        "6. Caja grande: el tag ID 0 se queda en el centro. Las piezas de las esquinas no lo tocan.",
        "7. Los tags del piso (HOME ID 2 y GOAL ID 3, de 15 cm) no cambian.",
    ]
    c.setFont("Helvetica", 9.5)
    for k, s in enumerate(lines):
        c.drawString(2 * cm, H - 3.3 * cm - 0.5 * cm * k, s)
    c.setFont("Helvetica-Oblique", 8.5); c.setFillColor(GRAY)
    c.drawString(2 * cm, H - 10.3 * cm, "Vista desde arriba, escala 1:4. El número es el ID del tag.")
    lid_diagram(c, 3 * cm, 3.0 * cm, *BOXES[0])
    lid_diagram(c, 11.5 * cm, 3.0 * cm, *BOXES[1])


def page_template(c, name, size, centre):
    tags = TG.lid_tags(size, "corners")
    ids = [TG.CORNER_BASE[centre] + k for k in range(4)]
    S = SHEET * cm
    x0, y0 = (W - 2 * S) / 2, (H - 2 * S) / 2 - 1.1 * cm
    c.setFont("Helvetica-Bold", 14); c.setFillColor(black)
    c.drawString(x0, H - 1.7 * cm, f"{name}: tags {ids[0]}-{ids[-1]} (cuadro negro 8 cm)")
    c.setFont("Helvetica", 9); c.setFillColor(GRAY)
    c.drawString(x0, H - 2.25 * cm, "Imprimir al 100 %. La plantilla está acomodada como va en la tapa vista desde arriba.")
    arrow(c, W / 2 - 1.5 * cm, y0 + 2 * S + 0.8 * cm, 1.3 * cm, "empuje: lejos del robot, hacia la meta", 10)
    for k, tid in enumerate(ids):
        col, row = k % 2, 1 - k // 2  # +x (front) on the top row, +y (left) on the left column
        x, y = x0 + col * S, y0 + row * S
        c.drawImage(tag_image(tid), x, y, S, S)
        c.setFillColor(black); c.setFont("Helvetica-Bold", 10)
        ly = y + S + 0.25 * cm if row == 1 else y - 0.55 * cm
        c.drawCentredString(x + S / 2, ly, f"ID {tid} · {CORNER_NAME[k]}")
        ox, oy = tags[tid]
        assert (ox > 0) == (row == 1) and (oy > 0) == (col == 0)
    c.setStrokeColor(LIGHT); c.setLineWidth(0.6); c.setDash(2, 2)
    for i in range(3):
        c.line(x0 + i * S, y0 - 0.2 * cm, x0 + i * S, y0 + 2 * S + 0.2 * cm)
        c.line(x0 - 0.2 * cm, y0 + i * S, x0 + 2 * S + 0.2 * cm, y0 + i * S)
    c.setDash()
    # 10 cm check ruler
    ry = 1.3 * cm
    c.setStrokeColor(black); c.setLineWidth(0.8); c.line(x0, ry, x0 + 10 * cm, ry)
    for i in range(11):
        c.line(x0 + i * cm, ry, x0 + i * cm, ry + (0.35 if i % 5 == 0 else 0.2) * cm)
    c.setFont("Helvetica", 8); c.setFillColor(GRAY)
    c.drawString(x0 + 10.4 * cm, ry, "Regla de comprobación: 10 cm")


def main():
    out = os.path.join(HERE, "imprimir_esquinas.pdf")
    c = canvas.Canvas(out, pagesize=letter)
    c.setTitle("Tags de esquina go2-push")
    page_instructions(c); c.showPage()
    for name, size, centre, _ in BOXES:
        page_template(c, name, size, centre); c.showPage()
    c.save()
    print(out)


if __name__ == "__main__":
    main()
