"""One captioned video from a push_suite.sh run (title card, one clip per case, outcome held 2 s).

    python sim/compose_push_video.py <out_dir> <video.mp4> [policies label]
"""

import glob
import os
import re
import sys

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
_TTF = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
FONT = ImageFont.truetype(os.path.join(_TTF, "STIXGeneral.ttf"), 30)
FONT_B = ImageFont.truetype(os.path.join(_TTF, "STIXGeneralBol.ttf"), 30)
FONT_T = ImageFont.truetype(os.path.join(_TTF, "STIXGeneralBol.ttf"), 46)
BG = (20, 24, 32)


def caption(img, top, speed, bottom=None):
    im = Image.fromarray(img).convert("RGBA")
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    w, h = im.size
    d.rectangle([0, 0, w, 52], fill=BG + (170,))
    d.text((24, 9), top, font=FONT, fill=(240, 240, 240, 255))
    d.text((w - 24 - d.textlength(speed, font=FONT), 9), speed, font=FONT, fill=(200, 200, 200, 255))
    if bottom:
        d.rectangle([0, h - 56, w, h], fill=BG + (170,))
        d.text((24, h - 47), bottom, font=FONT_B, fill=(235, 235, 235, 255))
    return np.asarray(Image.alpha_composite(im, over).convert("RGB"))


def title_card(shape, lines):
    im = Image.new("RGB", (shape[1], shape[0]), BG)
    d = ImageDraw.Draw(im)
    y = shape[0] // 2 - 30 * len(lines)
    for i, (txt, font) in enumerate(lines):
        d.text(((shape[1] - d.textlength(txt, font=font)) / 2, y), txt, font=font,
               fill=(240, 240, 240) if i == 0 else (190, 195, 205))
        y += 70 if i == 0 else 44
    return np.asarray(im)


def main(out_dir, video, label="empuje 3e + locomoción 1i"):
    clips = sorted(glob.glob(os.path.join(out_dir, "c*.mp4")), key=lambda p: int(re.findall(r"c(\d+)", p)[-1]))
    shape = np.asarray(next(iter(imageio.get_reader(clips[0])))).shape
    intro = title_card(shape, [
        ("Go2: empuje de cajas con la cabeza, prueba sim2sim", FONT_T),
        (f"Políticas de Isaac Lab ({label}) en MuJoCo con el modelo de Unitree", FONT),
        ("Mismo código que en el robot real: unitree_sdk2 (DDS) + poses tipo OptiTrack", FONT),
    ])
    out = imageio.get_writer(video, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    for _ in range(3 * FPS):
        out.append_data(intro)
    for i, path in enumerate(clips):
        case = path[:-4]
        ctrl = open(case + ".ctrl.log").read()
        meta = open(os.path.join(out_dir, "cases.txt")).read().split("\n")[i].split()
        dx, dy, dz, m, mu = (float(v) for v in meta[1:6])
        top = f"Caja {i + 1}/{len(clips)}:  {100 * dx:.0f} × {100 * dy:.0f} × {100 * dz:.0f} cm,  {m:.1f} kg,  μ = {mu:.1f}"
        res = re.search(r"\[RESULT\] (.*)", ctrl).group(1)
        r = re.match(r"success in ([\d.]+) s \((?:true )?error ([\d.]+) cm, ([+-][\d.]+) deg\)", res)
        bottom = (f"Éxito en {r.group(1)} s: error {r.group(2)} cm, {r.group(3).replace('-', '−')}°" if r
                  else "Falla: " + res)
        reader = imageio.get_reader(path)
        n = reader.count_frames()
        start = int(3.5 * FPS)  # skip most of the stand-up
        step = 2 if n - start > 30 * FPS else 1
        speed = f"{step}×"
        last = None
        for k, f in enumerate(reader):
            if k >= start and (k - start) % step == 0:
                last = np.asarray(f)
                out.append_data(caption(last, top, speed))
        held = caption(last, top, speed, bottom)
        for _ in range(2 * FPS):
            out.append_data(held)
    out.close()
    print(f"video {video}")


if __name__ == "__main__":
    main(*sys.argv[1:])
