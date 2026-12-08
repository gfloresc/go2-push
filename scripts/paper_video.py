# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Draft paper video: method, Isaac Lab, MuJoCo sim-to-sim and real pushes with a synced top view from the logs.

Real clips are phone videos synced by hand to the robot logs (``T_PUSH``: video second at which the push starts,
found from the motion in the video and the logged stand/policy times).

.. code-block:: bash

    uv run --extra video python scripts/paper_video.py --out videos/paper/go2_push_draft.mp4
"""

import argparse
import json
import math
import os
import re

import imageio.v2 as imageio
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="videos/paper/go2_push_draft.mp4")
parser.add_argument("--isaac", default="videos/paper/isaac_3n_plain.mp4")
parser.add_argument("--mujoco", default="logs/3n/linea/recta.mp4")
parser.add_argument("--narration", default="videos/paper/narration", help="WAVs from paper_narration.py.")
parser.add_argument("--preview", action="store_true", help="Only write a still of each section.")
args = parser.parse_args()

W, H, FPS = 1920, 1080, 30
BG, PANEL, INK, INK2, INK3 = (17, 20, 27), (29, 33, 43), (236, 238, 242), (168, 174, 186), (110, 116, 130)
BLUE, LBLUE, GREEN, BOX, RED = (88, 142, 214), (150, 186, 236), (86, 172, 122), (176, 152, 120), (200, 84, 84)
_TTF = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")


def font(size, bold=False, italic=False):
    name = "STIXGeneral" + ("Bol" if bold else "") + ("Ita" if italic else "") + ".ttf"
    if bold and italic:
        name = "STIXGeneralBolIta.ttf"
    return ImageFont.truetype(os.path.join(_TTF, name), size)


F_T, F_H, F_M, F_S, F_XS = font(64, True), font(40, True), font(32), font(27), font(23)

# real runs (logs/real/E_lidar, 2026-12-07, policy 3n, LiDAR odometry); T_PUSH from the video motion
RUNS = [
    dict(video="videos_raw/WhatsApp Video 2026-12-08 at 12.23.30 AM.mp4", log="logs/real/E_lidar/run6", T_PUSH=19.0,
         trial=6, note="Tethered (Ethernet) for logging"),
    dict(video="videos_raw/WhatsApp Video 2026-12-08 at 12.21.49 AM.mp4", log="logs/real/E_lidar/run7", T_PUSH=9.3,
         trial=7, note="Untethered: everything on the onboard Jetson"),
]
ISAAC_EPS, ISAAC_SPEED = (0, 1, 3, 5), 2.0  # episodes of the Isaac render shown, playback speed
BOX_SIZE, GOAL, POS_TOL = 0.23, np.array([2.0, 0.0]), 0.10


# ----------------------------------------------------------------------------------------------- drawing helpers
def canvas():
    return Image.new("RGB", (W, H), BG)


def ctext(d, y, txt, f, fill=INK):
    d.text(((W - d.textlength(txt, font=f)) / 2, y), txt, font=f, fill=fill)


def header(d, kicker, title, sub=None):
    d.text((64, 34), kicker.upper(), font=F_XS, fill=INK3)
    d.text((64, 62), title, font=F_H, fill=INK)
    if sub:
        d.text((64, 110), sub, font=F_S, fill=INK2)


def badge(d, x, y, txt):
    tw = d.textlength(txt, font=F_S)
    d.rounded_rectangle([x - tw - 28, y, x, y + 42], radius=8, fill=PANEL)
    d.text((x - tw - 14, y + 5), txt, font=F_S, fill=INK)


def fit(img, box):
    """Paste img scaled to fit box=(x, y, w, h) (centred); returns the pasted rectangle."""
    x, y, w, h = box
    s = min(w / img.width, h / img.height)
    im = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    ox, oy = x + (w - im.width) // 2, y + (h - im.height) // 2
    return im, (ox, oy)


def title_card(lines, sub_lines=()):
    im = canvas()
    d = ImageDraw.Draw(im)
    y = H // 2 - 60 - 22 * len(sub_lines)
    for txt, f, c in lines:
        ctext(d, y, txt, f, c)
        y += f.size + 26
    y += 10
    for txt in sub_lines:
        ctext(d, y, txt, F_S, INK2)
        y += 40
    return im


def section_card(num, title, sub):
    im = canvas()
    d = ImageDraw.Draw(im)
    ctext(d, H // 2 - 90, num, font(30), INK3)
    ctext(d, H // 2 - 45, title, font(58, True))
    ctext(d, H // 2 + 40, sub, F_M, INK2)
    return im


def arrow(d, a, b, fill=INK2, w=3):
    d.line([a, b], fill=fill, width=w)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    p = [b, (b[0] - 16 * math.cos(ang - 0.4), b[1] - 16 * math.sin(ang - 0.4)),
         (b[0] - 16 * math.cos(ang + 0.4), b[1] - 16 * math.sin(ang + 0.4))]
    d.polygon(p, fill=fill)


def block(d, x, y, w, h, title, lines, edge=INK3):
    d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=PANEL, outline=edge, width=2)
    d.text((x + 22, y + 16), title, font=font(30, True), fill=INK)
    for i, ln in enumerate(lines):
        d.text((x + 22, y + 62 + 36 * i), ln, font=F_S, fill=INK2)


def method_card():
    im = canvas()
    d = ImageDraw.Draw(im)
    header(d, "Method", "Hierarchical policy, trained in simulation and frozen",
           "Observations only of what the robot can measure: box and goal poses relative to the robot, its velocity")
    block(d, 70, 240, 470, 190, "Box perception", ["RealSense RGB, AprilTags on the lid", "box pose (x, y, yaw), visibility flag",
                                                   "out of view: last pose + odometry"], BOX)
    block(d, 70, 470, 470, 190, "Robot pose", ["Livox Mid-360 LiDAR", "FAST-LIO2 odometry", "(goal set in the start frame)"], BLUE)
    block(d, 70, 700, 470, 150, "Goal", ["2D position and heading", "(next: read from a sign)"], GREEN)
    block(d, 700, 420, 440, 230, "Push policy", ["RL (PPO), 10 Hz", "MLP, observation history", "trained in Isaac Lab"], INK2)
    block(d, 1300, 420, 520, 230, "Locomotion policy", ["RL (PPO), 50 Hz, frozen", "joint position targets", "PD on the motors (Go2 EDU)"], INK2)
    for y in (335, 565, 775):
        arrow(d, (540, y), (700, 535 + (y - 565) * 0.25))
    arrow(d, (1140, 535), (1300, 535))
    d.text((1150, 470), "(vx, vy, ωz,", font=F_XS, fill=INK)
    d.text((1150, 560), " h, pitch)", font=F_XS, fill=INK)
    d.text((700, 700), "Pushes with the head (no tool on the robot); reward on box progress, keeping the box",
           font=F_S, fill=INK2)
    d.text((700, 740), "in front of the head; penalties for touching it with trunk or legs and for jerky commands.",
           font=F_S, fill=INK2)
    d.text((700, 800), "Randomized: box size 15–60 cm, mass up to 5 kg, friction, CoM; sensor noise, delay, field of view.",
           font=F_S, fill=INK2)
    return im


# ----------------------------------------------------------------------------------------------- real-run top view
def load_run(r):
    ctl = np.load(r["log"] + ".npz", allow_pickle=True)
    p = np.load(r["log"] + ".push.npz", allow_pickle=True)
    m, t = ctl["mode"], ctl["t"]
    first = {mode: float(t[np.argmax(m == mode)]) for mode in ("STAND", "POLICY", "LIE", "DAMP")}
    t_push = first["POLICY"] + 1.0  # run_push.py: settle 1 s on the nominal posture
    res = str(p["result"])
    t_succ = float(re.search(r"success in ([\d.]+) s", res).group(1))
    e_est = float(re.search(r"estimated error ([\d.]+) cm", res).group(1))
    r.update(t=p["t"], xy=p["odom_xy"], yaw=p["odom_yaw"], box=p["box_est"], seen=p["seen"], t_succ=t_succ, e_est=e_est,
             rel={k: v - t_push for k, v in first.items()}, result=res)
    r["dist"] = np.linalg.norm(r["box"][:, :2] - GOAL, axis=1)
    return r


def state_at(r, tp):
    """Logged state at push time tp (held between logged steps: the log pauses while looking)."""
    i = int(np.clip(np.searchsorted(r["t"], tp, side="right") - 1, 0, len(r["t"]) - 1))
    return i


def phase(r, tp):
    rel = r["rel"]
    if tp < rel["POLICY"]:
        return "Standing up", INK2
    if tp < 0:
        return "Policy on: settling", INK2
    if tp < r["t_succ"]:
        i = state_at(r, tp)
        if tp - r["t"][i] > 0.35:
            return "Checking: backs off to re-read the box tag", LBLUE
        return "Pushing (policy)", INK
    if tp < rel["LIE"]:
        return "Goal reached: backs off", GREEN
    return "Lying down", INK2


PX = 170.0  # pixels per metre in the top view


def topview(r, tp, w=432, h=470):
    """Top view, forward up: robot path (LiDAR), box estimate (AprilTag), goal with its tolerance."""
    im = Image.new("RGB", (w, h), PANEL)
    d = ImageDraw.Draw(im)
    ox, oy = w / 2, h - 50  # world origin (robot at the start of the push)

    def P(x, y):
        return (ox - PX * y, oy - PX * x)

    for gx in np.arange(0.0, 2.51, 0.5):
        d.line([P(gx, 1.2), P(gx, -1.2)], fill=(42, 47, 60), width=1)
        if gx == int(gx):
            d.text((8, P(gx, 0)[1] - 26), f"{gx:.0f} m", font=F_XS, fill=INK3)
    for gy in np.arange(-1.0, 1.01, 0.5):
        d.line([P(-0.3, gy), P(2.6, gy)], fill=(42, 47, 60), width=1)

    def square(cx, cy, yaw, s, **kw):
        c, sn = math.cos(yaw), math.sin(yaw)
        pts = [(cx + c * a - sn * b, cy + sn * a + c * b) for a, b in ((s, s), (-s, s), (-s, -s), (s, -s))]
        d.polygon([P(*q) for q in pts], **kw)

    gx, gy = P(*GOAL)
    rr = PX * POS_TOL
    d.ellipse([gx - rr, gy - rr, gx + rr, gy + rr], outline=GREEN, width=3)
    square(GOAL[0], GOAL[1], 0.0, BOX_SIZE / 2, outline=GREEN, width=2)
    i = state_at(r, tp)
    k = i + 1 if tp >= 0 else 1
    path = [P(*q) for q in r["xy"][:k]]
    if len(path) > 1:
        d.line(path, fill=BLUE, width=3, joint="curve")
    bx, by, byaw = r["box"][i]
    seen_recent = tp >= 0 and bool(r["seen"][max(0, i - 2):i + 1].any()) and tp - r["t"][i] < 0.35
    square(bx, by, byaw, BOX_SIZE / 2, fill=BOX if seen_recent else (92, 84, 72), outline=BOX, width=2)
    x, y = r["xy"][i] if tp >= 0 else (0.0, 0.0)
    yaw = float(r["yaw"][i]) if tp >= 0 else 0.0
    c, sn = math.cos(yaw), math.sin(yaw)
    body = [(0.28, 0.12), (-0.30, 0.12), (-0.30, -0.12), (0.28, -0.12)]
    stale = tp >= 0 and tp - r["t"][i] > 0.35  # the log pauses while looking: last logged pose, hollow
    d.polygon([P(x + c * a - sn * b, y + sn * a + c * b) for a, b in body], fill=None if stale else (50, 70, 104),
              outline=INK3 if stale else BLUE, width=2)
    hx, hy = x + c * 0.28, y + sn * 0.28
    d.polygon([P(hx + c * a - sn * b, hy + sn * a + c * b) for a, b in ((0.06, 0.0), (0.0, 0.06), (0.0, -0.06))],
              fill=INK3 if stale else LBLUE)
    if stale:
        d.text((10, h - 34), "Robot pose not logged while it backs off", font=F_XS, fill=INK3)
    return im


def legend(w=432, h=112):
    im = Image.new("RGB", (w, h), PANEL)
    d = ImageDraw.Draw(im)
    d.line([(20, 20), (56, 20)], fill=BLUE, width=4)
    d.text((70, 6), "Robot (LiDAR odometry)", font=F_XS, fill=INK2)
    d.rectangle([28, 44, 48, 64], fill=BOX)
    d.text((70, 40), "Box (AprilTag; dark: estimated)", font=F_XS, fill=INK2)
    d.ellipse([28, 80, 48, 100], outline=GREEN, width=3)
    d.text((70, 74), f"Goal (±{100 * POS_TOL:.0f} cm)", font=F_XS, fill=INK2)
    return im


def dist_plot(r, tp, w=432, h=150):
    im = Image.new("RGB", (w, h), PANEL)
    d = ImageDraw.Draw(im)
    T, D = max(16.0, r["t_succ"] + 1.0), 2.0
    x0, x1, y0, y1 = 58, w - 18, 18, h - 34

    def P(t, v):
        return (x0 + (x1 - x0) * t / T, y1 - (y1 - y0) * min(v, D) / D)

    d.rectangle([x0, y0, x1, y1], outline=INK3, width=1)
    for v in (0.5, 1.0, 1.5):
        d.line([P(0, v), P(T, v)], fill=(40, 45, 57))
    d.line([P(0, POS_TOL), P(T, POS_TOL)], fill=GREEN, width=1)
    d.text((8, y0 - 6), "2 m", font=F_XS, fill=INK3)
    d.text((8, y1 - 18), "0", font=F_XS, fill=INK3)
    d.text((x0, y1 + 4), "Box–goal distance vs. time (s)", font=F_XS, fill=INK3)
    if tp > 0:
        m = r["t"] <= tp
        pts = [P(t, v) for t, v in zip(r["t"][m], r["dist"][m])]
        if len(pts) > 1:
            d.line(pts, fill=INK, width=3)
        cx = P(min(tp, T), 0)[0]
        d.line([(cx, y0), (cx, y1)], fill=INK3)
    return im


def real_frame(r, src, tv, speed, idx, n):
    tp = tv - r["T_PUSH"]
    im = canvas()
    d = ImageDraw.Draw(im)
    header(d, f"Real robot · trial {r['trial']} of 7 (consecutive)", "Unitree Go2 EDU pushes a cardboard box 2 m with its head",
           f"Box 23 × 23 × 9 cm · goal 2.0 m ahead of the start pose · {r['note']}")
    vid, (vx, vy) = fit(src, (40, 160, 1408, 800))
    im.paste(vid, (vx, vy))
    badge(d, vx + vid.width - 16, vy + 16, f"{speed:g}×")
    txt, col = phase(r, tp)
    d.rounded_rectangle([vx + 16, vy + 16, vx + 30 + d.textlength(txt, font=F_S) + 14, vy + 58], radius=8, fill=PANEL)
    d.text((vx + 30, vy + 21), txt, font=F_S, fill=col)
    d.rectangle([1472, vy, 1903, vy + 76], fill=PANEL)
    d.text((1490, vy + 6), f"t = {min(max(0.0, tp), r['t_succ']):.1f} s", font=F_M, fill=INK)
    d.text((1490, vy + 44), "Top view from the robot logs", font=F_XS, fill=INK3)
    im.paste(topview(r, tp), (1472, vy + 76))
    im.paste(legend(), (1472, vy + 76 + 470))
    im.paste(dist_plot(r, tp, h=vy + vid.height - (vy + 76 + 470 + 112) - 0), (1472, vy + 76 + 470 + 112))
    if tp >= r["t_succ"]:
        d.text((40, 990), f"Success in {r['t_succ']:.1f} s · estimated final error {r['e_est']:.1f} cm (box tag, LiDAR pose) ·"
               " 1 look-back to re-read the box tag", font=F_S, fill=INK2)
    return im


# ----------------------------------------------------------------------------------------------- sections
class Writer:
    def __init__(self, path):
        self.w = imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, macro_block_size=8, pixelformat="yuv420p")
        self.n = 0

    def add(self, im, secs=None, frames=1):
        a = np.asarray(im)
        for _ in range(frames if secs is None else round(secs * FPS)):
            self.w.append_data(a)
            self.n += 1

    def fade(self, a, b, secs=0.5):
        a, b = np.asarray(a).astype(np.float32), np.asarray(b).astype(np.float32)
        k = round(secs * FPS)
        for i in range(k):
            self.add(Image.fromarray(((1 - (i + 1) / k) * a + (i + 1) / k * b).astype(np.uint8)))


def video_frames(path):
    rd = imageio.get_reader(path)
    fps = rd.get_meta_data()["fps"]
    for i, f in enumerate(rd):
        yield i / fps, Image.fromarray(f)


def resample(path, schedule):
    """schedule: list of (t0, t1, speed) in source seconds; yields (src_time, frame, speed) at the output rate."""
    want = []
    for t0, t1, sp in schedule:
        n = int((t1 - t0) * FPS / sp)
        want += [(t0 + j * sp / FPS, sp) for j in range(n)]
    gen, cur, (ts, fr) = video_frames(path), None, (None, None)
    nxt = next(gen)
    for tw, sp in want:
        while nxt is not None and nxt[0] <= tw:
            ts, fr = nxt
            nxt = next(gen, None)
        if fr is not None:
            yield ts, fr, sp


def sim_frame(src, kicker, title, sub, top, bottom, speed="1×"):
    im = canvas()
    d = ImageDraw.Draw(im)
    header(d, kicker, title, sub)
    vid, (vx, vy) = fit(src, (40, 160, 1840, 860))
    im.paste(vid, (vx, vy))
    badge(d, vx + vid.width - 16, vy + 16, speed)
    if top:
        d.rounded_rectangle([vx + 16, vy + 16, vx + 30 + d.textlength(top, font=F_S) + 14, vy + 58], radius=8, fill=PANEL)
        d.text((vx + 30, vy + 21), top, font=F_S, fill=INK)
    if bottom:
        d.rounded_rectangle([vx + 16, vy + vid.height - 58, vx + 30 + d.textlength(bottom, font=F_S) + 14, vy + vid.height - 16],
                            radius=8, fill=PANEL)
        d.text((vx + 30, vy + vid.height - 53), bottom, font=F_S, fill=GREEN)
    return im


def results_card(runs_tab):
    im = canvas()
    d = ImageDraw.Draw(im)
    header(d, "Real robot results (draft)", "7 consecutive pushes with LiDAR odometry: 7 of 7 reached the goal",
           "Same box and goal (2.0 m ahead); box start pose varied by hand; policy 3n, no fine-tuning on the robot")
    cols = [("Trial", 120), ("Box start (m)", 330), ("Time (s)", 600), ("Est. error (cm)", 820), ("Measured (cm)", 1110)]
    y = 250
    for name, x in cols:
        d.text((x, y), name, font=font(30, True), fill=INK)
    d.line([(100, y + 50), (1420, y + 50)], fill=INK3, width=2)
    for i, row in enumerate(runs_tab):
        yy = y + 70 + 52 * i
        for (name, x), v in zip(cols, row):
            d.text((x, yy), v, font=F_M, fill=INK2)
    d.line([(100, y + 70 + 52 * len(runs_tab)), (1420, y + 70 + 52 * len(runs_tab))], fill=INK3, width=2)
    yy = y + 100 + 52 * len(runs_tab)
    for ln in ["* Robot moved off its start mark before the start; with the goal in the start frame, that error carries over.",
               "Without LiDAR (leg odometry): 12–25 s and box estimates that drifted from reality.",
               "Measured error is dominated by placing the robot on its start mark: 1° of heading moves the goal 3.5 cm.",
               "Next: read the goal from a sign with the front camera, so the start pose no longer matters."]:
        d.text((120, yy), "• " + ln, font=F_S, fill=INK2)
        yy += 44
    return im


TABLE = [("1", "1.00, +0.05", "8.0", "9", "5"), ("2", "0.64, +0.39", "8.1", "8", "15"),
         ("3", "0.82, +0.19", "7.4", "5", "30*"), ("4", "1.06, −0.10", "8.9", "6", "–"),
         ("5", "1.01, −0.12", "8.7", "8", "“good”"), ("6", "1.06, +0.03", "7.6", "8", "–"), ("7 (untethered)", "0.93, +0.05", "15.0", "7.5", "–")]


LOGO_DIRS = ("videos/paper/logos", "medidas/logos")
AUTHORS = [("Gerardo Flores", "1,2"), ("Abraham Rodríguez-Mata", "2")]
AFFIL = ["\u00b9 RAPTOR Lab, Texas A&M International University, Laredo, TX, USA",
         "\u00b2 Tecnológico Nacional de México / Instituto Tecnológico de Chihuahua, Mexico"]


def authors_line(d, y, size):
    """Author names with superscript affiliation numbers, centred."""
    f, fs, sep = font(size), font(round(size * 0.58)), "      "
    parts = [(n, sup) for n, sup in AUTHORS]
    total = sum(d.textlength(n, font=f) + d.textlength(sup, font=fs) for n, sup in parts) + d.textlength(sep, font=f) * (len(parts) - 1)
    x = (W - total) / 2
    for i, (n, sup) in enumerate(parts):
        d.text((x, y), n, font=f, fill=INK)
        x += d.textlength(n, font=f)
        d.text((x + 2, y - size * 0.12), sup, font=fs, fill=INK)
        x += d.textlength(sup, font=fs) + (d.textlength(sep, font=f) if i < len(parts) - 1 else 0)


def logo(name):
    for d in LOGO_DIRS:
        for ext in (".png", ".jpg"):
            f = os.path.join(d, name + ext)
            if os.path.exists(f):
                return Image.open(f).convert("RGBA")
    return None


def logo_row(im, y, h=120):
    """RAPTOR Lab, TAMIU and ITCH logos centred at height y (a text mark when a file is missing)."""
    d = ImageDraw.Draw(im)
    items = []
    for name, txt in (("raptor", "RAPTOR Lab"), ("tamiu", "TAMIU"), ("itch", "IT Chihuahua")):
        lg = logo(name)
        if lg is not None:
            items.append(lg.resize((round(lg.width * h / lg.height), h), Image.LANCZOS))
        else:
            f = font(44, True)
            tw = round(d.textlength(txt, font=f))
            mark = Image.new("RGBA", (tw + 48, h), (0, 0, 0, 0))
            md = ImageDraw.Draw(mark)
            md.rounded_rectangle([0, 0, tw + 47, h - 1], radius=14, outline=INK2, width=2)
            md.text((24, (h - 52) / 2), txt, font=f, fill=INK)
            items.append(mark)
    gap, pad = 80, 28
    total = sum(i.width for i in items) + gap * (len(items) - 1)
    x = (W - total) // 2
    d.rounded_rectangle([x - 2 * pad, y - pad, x + total + 2 * pad, y + h + pad], radius=18, fill=(255, 255, 255))
    for it in items:
        im.paste(it, (x, y), it)
        x += it.width + gap


def intro_card():
    im = canvas()
    d = ImageDraw.Draw(im)
    ctext(d, 230, "Pushing Boxes with the Head", font(76, True))
    ctext(d, 335, "Hierarchical reinforcement learning on a quadruped, from simulation to the real robot", F_M, INK2)
    authors_line(d, 450, 40)
    for i, ln in enumerate(AFFIL):
        ctext(d, 515 + 38 * i, ln, F_S, INK2)
    logo_row(im, 650)
    ctext(d, 850, "Draft · December 2026 · work in progress", F_S, INK3)
    return im


def end_card():
    im = canvas()
    d = ImageDraw.Draw(im)
    ctext(d, 150, "Next", font(60, True))
    for i, ln in enumerate(["Goals anywhere in the room, independent of the start pose",
                            "Obstacles (curriculum) · bigger boxes · goals given in natural language",
                            "RL proposes, a barrier-Lyapunov controller keeps the box in front of the head"]):
        ctext(d, 245 + 46 * i, ln, F_S, INK2)
    authors_line(d, 500, 34)
    logo_row(im, 590, h=110)
    ctext(d, 790, "github.com/gfloresc/go2-push", font(34), LBLUE)
    ctext(d, 870, "Thanks for watching", font(46, True))
    return im


class Narration:
    """Places the cue WAVs (scripts/paper_narration.py) on the timeline; a cue waits for the previous one."""

    def __init__(self, folder, wr):
        self.folder, self.wr, self.busy, self.clips = folder, wr, 0.0, []
        f = os.path.join(folder, "durations.json")
        self.dur = json.load(open(f)) if os.path.exists(f) else {}

    def __call__(self, key, delay=0.3):
        if key not in self.dur:
            return 0.0
        t = max(self.wr.n / FPS + delay, self.busy + 0.4)
        print(f"[PAPER] cue {key:10s} asked at {self.wr.n / FPS:6.1f} s, plays {t:6.1f}-{t + self.dur[key]:6.1f} s")
        self.clips.append((t, key))
        self.busy = t + self.dur[key]
        return self.dur[key]

    def hold_until_done(self, im, pad=1.0):
        extra = self.busy + pad - self.wr.n / FPS
        if extra > 0:
            self.wr.add(im, extra)

    def track(self, n_frames):
        import wave

        sr = 24000
        out = np.zeros(int(n_frames / FPS * sr) + sr, dtype=np.float32)
        for t, key in self.clips:
            with wave.open(os.path.join(self.folder, key + ".wav")) as w:
                a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
            i = int(t * sr)
            out[i:i + len(a)] += a[: len(out) - i]
        return sr, out


def mux(video, sr, audio, out):
    import subprocess
    import wave

    import imageio_ffmpeg

    wav = os.path.splitext(out)[0] + "_audio.wav"
    peak = max(1e-6, float(np.abs(audio).max()))
    pcm = (np.clip(audio * (0.89 / peak), -1, 1) * 32767).astype(np.int16)
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", video, "-i", wav, "-map", "0:v", "-map",
                    "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out], check=True)
    os.remove(wav)


def main():
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    runs = [load_run(dict(r)) for r in RUNS]
    intro = intro_card()
    method = method_card()
    if args.preview:
        base = os.path.splitext(args.out)[0]
        intro.save(base + "_intro.png")
        end_card().save(base + "_end.png")
        print("[PAPER] preview stills written")
        return

    silent = os.path.splitext(args.out)[0] + "_silent.mp4"
    wr = Writer(silent)
    say = Narration(args.narration, wr)
    say("intro", 0.6)
    wr.add(intro, 1.0)
    say.hold_until_done(intro, 1.2)
    wr.fade(intro, method)
    say("method")
    wr.add(method, 2.0)
    say.hold_until_done(method, 1.0)

    # 1. Isaac Lab
    sec = section_card("1", "Training in simulation", "Isaac Lab · thousands of parallel robots · boxes of many sizes and masses")
    wr.fade(method, sec)
    say("isaac", 0.5)
    wr.add(sec, 2.5)
    last = sec
    if os.path.exists(args.isaac):
        meta = json.load(open(os.path.splitext(args.isaac)[0] + ".json"))
        eps = meta["episodes"]
        rd = imageio.get_reader(args.isaac)
        acc, said_end = 0.0, False
        keep = [eps[j] for j in ISAAC_EPS if j < len(eps)]
        for i, f in enumerate(rd):
            ep = next((e for e in keep if e["start"] <= i < e["end"]), None)
            if ep is None:
                continue
            sx, sy, sz = ep["box"]
            top = f"Box {100 * sx:.0f} × {100 * sy:.0f} × {100 * sz:.0f} cm, {ep['mass']:.1f} kg"
            bottom = None
            if ep["t_goal"] is not None and i >= ep["end"] - 2 * meta["fps"]:
                bottom = f"At the goal in {ep['t_goal']:.1f} s (±10 cm, ±8°), then backs off"
            # "backs off" is said when an episode reaches its goal after the first cue is over
            if not said_end and ep["t_goal"] is not None and wr.n / FPS > say.busy and \
                    i >= ep["start"] + ep["t_goal"] * meta["fps"] - 3:
                say("isaac_end", 0.0)
                said_end = True
            last = sim_frame(Image.fromarray(f), "Simulation · Isaac Lab", "Push policy 3n (the one deployed on the robot)",
                             "Goal with position and heading; perception through the simulated camera field of view", top, bottom,
                             f"{ISAAC_SPEED:g}×")
            acc += FPS / meta["fps"] / ISAAC_SPEED
            wr.add(last, frames=int(acc))
            acc -= int(acc)
        say.hold_until_done(last, 0.5)
    # 2. MuJoCo
    sec2 = section_card("2", "Sim-to-sim check", "MuJoCo · simulated RealSense images and the real AprilTag detector")
    wr.fade(last, sec2)
    say("mujoco", 0.5)
    wr.add(sec2, 2.5)
    for ts, f, sp in resample(args.mujoco, [(0.0, 24.0, 1.0)]):
        last = sim_frame(f, "Sim-to-sim · MuJoCo", "Same task as the real test: box 23 × 23 × 9 cm, goal 2 m ahead",
                         "Deployment code of the robot (ONNX policies, 50 Hz control loop) running against MuJoCo physics",
                         "Inset: simulated RealSense image with AprilTag detections", None)
        wr.add(last)
    # 3. real
    sec3 = section_card("3", "Real robot", "Unitree Go2 EDU · policies on the onboard Jetson · no fine-tuning")
    wr.fade(last, sec3)
    say("real", 0.3)
    wr.add(sec3, 2.5)
    say.hold_until_done(sec3, -2.0)
    for r in runs:
        tp0 = r["T_PUSH"] + r["rel"]["STAND"]
        t_end = r["T_PUSH"] + r["rel"]["LIE"] + 5.0
        sched = [(tp0 - 0.5, tp0 + 3.0, 1.0)]
        if r["T_PUSH"] - 1.5 - (tp0 + 3.0) > 3.0:  # long wait standing: fast forward
            sched += [(tp0 + 3.0, r["T_PUSH"] - 1.5, 4.0)]
            sched += [(r["T_PUSH"] - 1.5, t_end, 1.0)]
        else:
            sched += [(tp0 + 3.0, t_end, 1.0)]
        first, said_mid = True, False
        for ts, f, sp in resample(r["video"], sched):
            fr = real_frame(r, f, ts, sp, 0, 0)
            if first:
                wr.fade(last, fr, 0.4)
                say(f"run{r['trial']}", 0.2)
                first = False
            if not said_mid and ts - r["T_PUSH"] > 1.5:
                say(f"run{r['trial']}_mid", 0.0)
                said_mid = True
            wr.add(fr)
            last = fr
        wr.add(last, 1.0)
    res = results_card(TABLE)
    wr.fade(last, res)
    say("results", 0.5)
    wr.add(res, 9.0)
    say.hold_until_done(res, 1.5)
    end = end_card()
    wr.fade(res, end)
    say("end", 0.4)
    wr.add(end, 5.0)
    say.hold_until_done(end, 2.0)
    wr.w.close()
    if say.clips:
        mux(silent, *say.track(wr.n), args.out)
        os.remove(silent)
    else:
        os.replace(silent, args.out)
    print(f"[PAPER] {args.out}: {wr.n} frames, {wr.n / FPS:.1f} s, {len(say.clips)} narration cues")


if __name__ == "__main__":
    main()
