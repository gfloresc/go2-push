# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Side-by-side comparison of push policies on the same episodes (demo_push_video.py --plain --seed N).

2x2 grid: one policy per cell, the fourth cell holds the evaluation table. Each episode starts at the same time in
every cell; a policy that finishes first holds its last frame with the outcome until the slowest one is done.

.. code-block:: bash

    uv run --extra video python scripts/compare_video.py --out videos/compare/compare.mp4 \
        3n=videos/compare/isaac_3n.mp4 3p=videos/compare/isaac_3p.mp4 3q=videos/compare/isaac_3q.mp4
"""

import argparse
import io
import json
import os

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

p = argparse.ArgumentParser()
p.add_argument("videos", nargs="+", help="name=path.mp4 (each with its .json from --plain)")
p.add_argument("--out", required=True)
p.add_argument("--speed", type=float, default=2.0)
p.add_argument("--table", default=None, help="JSON: {'cols': [...], 'rows': [[name, ...], ...], 'note': str}")
args = p.parse_args()

W, H, FPS = 1920, 1080, 30
BG, INK, INK2, INK3, RULE = (255, 255, 255), (17, 17, 17), (80, 80, 80), (150, 150, 150), (214, 214, 214)
OK, BAD = (0, 122, 94), (150, 40, 40)
TTF = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")


def font(px):
    return ImageFont.truetype(os.path.join(TTF, "cmss10.ttf"), px)


F_T, F_L, F_S = font(36), font(28), font(23)
CW, CH = 818, 460  # video cell
CELLS = [(48, 70), (1054, 70), (48, 574), (1054, 574)]

pols = []
for spec in args.videos:
    name, path = spec.split("=", 1)
    meta = json.load(open(os.path.splitext(path)[0] + ".json"))
    frames = []  # JPEG in memory: thousands of decoded cells do not fit in RAM
    for f in imageio.get_reader(path):
        buf = io.BytesIO()
        Image.fromarray(f).resize((CW, CH), Image.LANCZOS).save(buf, "JPEG", quality=93)
        frames.append(buf.getvalue())
    pols.append(dict(name=name, eps=meta["episodes"], frames=frames, fps=meta["fps"]))
n_ep = min(len(q["eps"]) for q in pols)


def outcome_short(e):
    o = e["outcome"]
    if o.startswith("Éxito"):
        return f"At the goal in {o.split(' en ')[-1]}", OK
    if "volcada" in o:
        return "Failed: box tipped over", BAD
    if "caída" in o:
        return "Failed: robot fell", BAD
    return "Failed: time out", BAD


def table_cell(im, x, y, ep):
    d = ImageDraw.Draw(im)
    d.text((x, y), "Same episode for the three policies", font=F_L, fill=INK)
    e0 = pols[0]["eps"][ep]
    sx, sy, sz = e0["box"]
    d.text((x, y + 44), f"Episode {ep + 1} of {n_ep}:  box {100 * sx:.0f} x {100 * sy:.0f} x {100 * sz:.0f} cm,  "
           f"{e0['mass']:.1f} kg", font=F_S, fill=INK2)
    d.text((x, y + 76), f"Goal 1.5-3 m away, any heading;  camera with detection dropouts;  {args.speed:g}x speed", font=F_S, fill=INK2)
    if args.table:
        t = json.load(open(args.table))
        ty = y + 140
        d.line([(x, ty - 8), (x + CW, ty - 8)], fill=INK, width=2)
        xs = [x] + [x + 150 + i * (CW - 150) // (len(t["cols"]) - 1) for i in range(len(t["cols"]) - 1)]
        for c, cx in zip(t["cols"], xs):
            for k, line in enumerate(c.split("\n")):
                d.text((cx, ty + 26 * k), line, font=F_S, fill=INK2)
        ty += 64
        d.line([(x, ty), (x + CW, ty)], fill=INK, width=1)
        for row in t["rows"]:
            for c, cx in zip(row, xs):
                d.text((cx, ty + 10), str(c), font=F_S, fill=INK)
            ty += 40
        d.line([(x, ty + 6), (x + CW, ty + 6)], fill=INK, width=2)
        d.text((x, ty + 18), t.get("note", ""), font=F_S, fill=INK3)


wr = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=None, macro_block_size=8,
                        output_params=["-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p"])
for ep in range(n_ep):
    lens = [q["eps"][ep]["end"] - q["eps"][ep]["start"] for q in pols]
    n_src = max(lens)
    n_out = int(n_src * FPS / pols[0]["fps"] / args.speed)
    for j in range(n_out):
        s = j * args.speed * pols[0]["fps"] / FPS
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.text((48, 14), "Push policies in Isaac Lab: 3n (on the robot today) vs 3p vs 3q", font=F_T, fill=INK)
        for q, (cx, cy), L in zip(pols, CELLS, lens):
            e = q["eps"][ep]
            k = min(int(s), L - 1)
            im.paste(Image.open(io.BytesIO(q["frames"][e["start"] + k])), (cx, cy + 36))
            d.text((cx, cy), q["name"], font=F_L, fill=INK)
            done = int(s) >= L - 20  # the last 2 s of each episode are the held outcome frame
            if done:
                txt, col = outcome_short(e)
                tw = d.textlength(txt, font=F_L)
                d.text((cx + CW - tw, cy), txt, font=F_L, fill=col)
            else:
                t = f"t = {k / q['fps']:.1f} s"
                d.text((cx + CW - d.textlength(t, font=F_L), cy), t, font=F_L, fill=INK2)
            d.rectangle([cx - 1, cy + 35, cx + CW, cy + 36 + CH], outline=RULE)
        table_cell(im, CELLS[3][0], CELLS[3][1] + 10, ep)
        wr.append_data(np.asarray(im))
wr.close()
print(f"[COMPARE] {args.out}")
