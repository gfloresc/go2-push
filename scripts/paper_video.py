# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Draft paper video: how it works (animated, from a real run), Isaac Lab, MuJoCo sim-to-sim and real pushes.

White background, Computer Modern text and math (matplotlib mathtext, no TeX install needed), one blue accent.
Real clips are phone videos synced by hand to the robot logs (``T_PUSH``: video second at which the push starts,
found from the motion in the video and the logged stand/policy times). A run with ``camera`` also shows the onboard
RealSense frames (tag_bridge.py --record) with the tag detections, lined up through the robot clock. The "how it
works" scenes replay that run: its path, its commands, its joint targets and what its camera saw.

.. code-block:: bash

    uv run --extra video python scripts/paper_video.py --out videos/paper/go2_push_v3.mp4
"""

import argparse
import functools
import io
import json
import math
import os
import re
import struct

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFilter

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="videos/paper/go2_push_v3.mp4")
parser.add_argument("--isaac", default="videos/paper/isaac_3n_plain.mp4")
parser.add_argument("--task_clip", default="videos/paper/isaac_fixed_23.mp4", help="Isaac push shown in the task scene.")
parser.add_argument("--isaac_eps", default="videos/paper/isaac_3n_fixed.mp4",
                    help="Labelled Isaac episodes (box 23 and box 52, rendered with the box-size fix); skipped if missing.")
parser.add_argument("--mujoco", default="videos/paper/mj/recta.mp4")
parser.add_argument("--narration", default="videos/paper/narration_cb", help="WAVs from paper_narration_chatterbox.py.")
parser.add_argument("--preview", action="store_true", help="Only write stills of each card and scene.")
args = parser.parse_args()

W, H, FPS = 1920, 1080, 30
BG, INK, INK2, INK3, RULE, GRID = (255, 255, 255), (17, 17, 17), (80, 80, 80), (150, 150, 150), (214, 214, 214), (236, 236, 236)
ACC, ACC_L, ACC_BG = (0, 82, 155), (150, 180, 214), (238, 244, 251)  # robot / accent
GOAL_C = (0, 122, 94)  # goal
NEG = (150, 40, 40)  # penalties
BOX_E, BOX_F, BOX_D = (40, 40, 40), (200, 200, 200), (238, 238, 238)  # box edge, fill when seen, fill when estimated
MX = 96  # left/right margin
# Beamer look: Latin Modern Sans (the OpenType Computer Modern Sans) with LaTeX's optical sizes (17/12/10 pt designs),
# and Beamer's default sans math: upright sans digits, oblique sans letters; Greek and symbols from CM.
# Fonts from CTAN fonts/lm (GUST Font License) in ~/.local/share/fonts/latin-modern.
LM_DIR = os.path.expanduser("~/.local/share/fonts/latin-modern")
from matplotlib import font_manager as _fm  # noqa: E402

for _f in ("lmsans10-regular", "lmsans10-oblique", "lmsans10-bold"):  # only the 10 pt design is registered (math)
    _fm.fontManager.addfont(os.path.join(LM_DIR, _f + ".otf"))
matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Latin Modern Sans",
                            "mathtext.sf": "Latin Modern Sans", "mathtext.it": "Latin Modern Sans:oblique",
                            "mathtext.bf": "Latin Modern Sans:bold", "mathtext.cal": "cmsy10",
                            "mathtext.tt": "cmtt10", "mathtext.fallback": "cm"})
_LM = {k: _fm.FontProperties(fname=os.path.join(LM_DIR, f"lmsans{k}-regular.otf")) for k in (10, 12, 17)}


def lm_font(px):
    """Optical size as LaTeX would pick it for this on-screen size (px = em in pixels at 1080p)."""
    return _LM[17] if px >= 60 else _LM[12] if px >= 38 else _LM[10]


_ACCENTS = {}  # Latin Modern has the accented letters

# ----------------------------------------------------------------------------------------------- text (Computer Modern)
@functools.lru_cache(maxsize=16384)
def tex(s, px, color=INK, bold=False):
    """Text with $math$ in Computer Modern, px = em size in pixels. RGBA image of fixed height 1.6 px with the
    baseline at 1.15 px from the top, so pieces of one line share a baseline whatever their accents or descenders."""
    for k, v in _ACCENTS.items():
        s = s.replace(k, v)
    hp, base = math.ceil(1.6 * px), 1.15 * px
    fig = Figure(figsize=(1, hp / 100), dpi=100, facecolor="none")
    t = fig.text(0, 0, s, fontproperties=lm_font(px), fontsize=px * 0.72, color=tuple(c / 255 for c in color),
                 va="baseline")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    cv = FigureCanvasAgg(fig)
    wpx = math.ceil(t.get_window_extent(cv.get_renderer()).width) + 6
    fig.set_size_inches(wpx / 100, hp / 100)
    t.set_position((2 / wpx, 1 - base / hp))
    cv.draw()
    return Image.fromarray(np.asarray(cv.buffer_rgba()).copy())


def put(im, xy, s, px, color=INK, bold=False, align="left", alpha=1.0):
    """Paste text at xy (top-left; align centre/right moves x); returns its width."""
    if alpha <= 0:
        return 0
    t = tex(s, px, color, bold)
    x, y = xy
    y -= 0.3 * px  # top of the image is 0.3 em above the cap height
    if align == "center":
        x -= t.width / 2
    elif align == "right":
        x -= t.width
    if alpha < 1:
        t = t.copy()
        t.putalpha(t.getchannel("A").point(lambda v: int(v * alpha)))
    im.paste(t, (round(x), round(y)), t)
    return t.width


def width(s, px, bold=False):
    return tex(s, px, INK, bold).width


def mix(c, a):
    """Colour c faded towards the white background (a = 1: full colour)."""
    return tuple(round(BG[i] + (c[i] - BG[i]) * a) for i in range(3))


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def paste_a(im, src, xy, a=1.0):
    if a <= 0:
        return
    if a >= 1:
        im.paste(src, xy)
        return
    x, y = xy
    reg = im.crop((x, y, x + src.width, y + src.height))
    im.paste(Image.blend(reg, src.convert("RGB"), a), xy)


# ----------------------------------------------------------------------------------------------- layout helpers
def canvas():
    return Image.new("RGB", (W, H), BG)


def upper(s):
    """Upper case outside $math$."""
    return "$".join(p if i % 2 else p.upper() for i, p in enumerate(s.split("$")))


def header(im, kicker, title, sub=None):
    d = ImageDraw.Draw(im)
    put(im, (MX, 49), upper(kicker), 21, INK3, True)
    put(im, (MX, 84), title, 46, INK, True)
    if sub:
        put(im, (MX, 146), sub, 27, INK2)


def footer(im, txt):
    ImageDraw.Draw(im).line([(MX, H - 60), (W - MX, H - 60)], fill=RULE, width=1)
    put(im, (MX, H - 50), txt, 24, INK2)


def fit(img, box, sharpen=False):
    """img scaled to fit box=(x, y, w, h), centred; returns it and its top-left corner."""
    x, y, w, h = box
    s = min(w / img.width, h / img.height)
    im = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    if sharpen and s > 1.2:  # phone clips are 848 x 478: upscaled, a light unsharp mask restores the edges
        im = im.filter(ImageFilter.UnsharpMask(radius=1.6, percent=55, threshold=2))
    return im, (x + (w - im.width) // 2, y + (h - im.height) // 2)


def label_under(im, x, y, w, left, right=None, color=INK, mark=None):
    """Caption line under a video: optional square marker, text left, text right (speed)."""
    d = ImageDraw.Draw(im)
    tx = x
    if mark is not None:
        d.rectangle([x, y + 11, x + 14, y + 25], fill=mark)
        tx = x + 26
    put(im, (tx, y), left, 28, color)
    if right:
        put(im, (x + w, y), right, 28, INK3, align="right")


def section_card(num, title, sub):
    im = canvas()
    d = ImageDraw.Draw(im)
    x, y = 200, H // 2 - 130
    put(im, (x, y), num, 44, INK3, True)
    put(im, (x, y + 96), title, 80, INK, True)
    put(im, (x, y + 204), sub, 34, INK2)
    return im


def arrow(d, a, b, fill=INK2, w=3, head=16):
    d.line([a, b], fill=fill, width=w)
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    p = [b, (b[0] - head * math.cos(ang - 0.38), b[1] - head * math.sin(ang - 0.38)),
         (b[0] - head * math.cos(ang + 0.38), b[1] - head * math.sin(ang + 0.38))]
    d.polygon(p, fill=fill)


def leader(im, p, q, txt, a, px=27, color=INK):
    """Callout: dot at p, line to q, text after q (fades in with a)."""
    if a <= 0:
        return
    d = ImageDraw.Draw(im)
    c = mix(color, a)
    end = (p[0] + (q[0] - p[0]) * ease(a * 1.5), p[1] + (q[1] - p[1]) * ease(a * 1.5))
    d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7], outline=c, width=3, fill=BG)
    d.line([p, end], fill=c, width=2)
    right = q[0] >= p[0]
    tw = width(txt, px)
    bx = q[0] + 10 if right else q[0] - 10 - tw - 24
    d.rectangle([bx, q[1] - px * 0.75, bx + tw + 24, q[1] + px * 0.75], fill=mix((255, 255, 255), 1), outline=c, width=2)
    put(im, (bx + 12, q[1] - px * 0.62), txt, px, color, alpha=ease(a * 1.3 - 0.3))


# ----------------------------------------------------------------------------------------------- real-run data
RUNS = [
    dict(video="videos_raw/WhatsApp Video 2026-12-08 at 12.23.30 AM.mp4", log="logs/real/E_lidar/run6", T_PUSH=20.6,
         cue="run6", kicker=r"Real robot $\cdot$ trial 6 of 7 in a row",
         note="tethered (Ethernet) for logging"),
    dict(video="videos_raw/WhatsApp Video 2026-12-08 at 12.21.49 AM.mp4", log="logs/real/E_lidar/run7", T_PUSH=11.2,
         cue="run7", kicker=r"Real robot $\cdot$ trial 7 of 7 in a row",
         note="untethered: everything on the onboard Jetson"),
    dict(video="videos_raw/WhatsApp Video 2026-12-08 at 11.10.31 PM.mp4", log="logs/real/H_hoy/X_video/run3", T_PUSH=13.3,
         cue="run8", kicker=r"Real robot $\cdot$ onboard camera recorded", camera="logs/real/H_hoy/X_video/camera",
         note="untethered, onboard camera recorded"),
]
HOW = 2  # run replayed in the "how it works" scenes
ISAAC_EPS, ISAAC_SPEED = (0, 1), 2.0  # episodes of the Isaac render shown, playback speed
BOX_SIZE, GOAL, POS_TOL = 0.23, np.array([2.0, 0.0]), 0.10


def read_camera(folder, t0, t1):
    """Onboard frames (half resolution, gray) and tag corners with robot-clock time in [t0, t1]."""
    tags = {}
    with open(os.path.join(folder, "camera_tags.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break
            tags[r["t"]] = r["tags"]
    ts, frames = [], []
    with open(os.path.join(folder, "camera.bin"), "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                break
            t, n = struct.unpack("<dI", head)
            data = f.read(n)
            if len(data) < n or t > t1:
                break
            if t >= t0:
                ts.append(t)
                frames.append((Image.open(io.BytesIO(data)).convert("RGB"), tags.get(t, [])))
    return np.array(ts), frames


def load_run(r):
    ctl = np.load(r["log"] + ".npz", allow_pickle=True)
    p = np.load(r["log"] + ".push.npz", allow_pickle=True)
    m, t = ctl["mode"], ctl["t"]
    first = {mode: float(t[np.argmax(m == mode)]) for mode in ("STAND", "POLICY", "LIE", "DAMP")}
    t_push = first["POLICY"] + 1.0  # run_push.py: settle 1 s on the nominal posture
    res = str(p["result"])
    t_succ = float(re.search(r"success in ([\d.]+) s", res).group(1))
    e_est = float(re.search(r"estimated error ([\d.]+) cm", res).group(1))
    lk = re.search(r"looks (\d+)", res)
    r.update(t=p["t"], xy=p["odom_xy"], yaw=p["odom_yaw"], box=p["box_est"], seen=p["seen"], cmd=p["cmd"], t_succ=t_succ,
             e_est=e_est, looks=int(lk.group(1)) if lk else None, rel={k: v - t_push for k, v in first.items()}, result=res,
             ctl_t=t - t_push, q_des=ctl["q_des"])
    r["dist"] = np.linalg.norm(r["box"][:, :2] - GOAL, axis=1)
    # after the push the log stops: integrate the commanded back-off (vx, vy, wz in the body frame) from the last pose
    ct, cmd = r["ctl_t"], ctl["command"]
    m = ct >= r["t"][-1]
    if m.any():
        x, y, yaw = float(r["xy"][-1][0]), float(r["xy"][-1][1]), float(r["yaw"][-1])
        q = ctl["quat"]  # w, x, y, z
        imu_yaw = np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
        k0 = int(np.flatnonzero(m)[0])
        pt, pxy, pyaw = [], [], []
        for k in np.flatnonzero(m):
            dt = ct[k] - (pt[-1] if pt else r["t"][-1])
            yaw = r["yaw"][-1] + imu_yaw[k] - imu_yaw[k0]
            vx, vy, wz = cmd[k, :3]
            x += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
            y += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
            pt.append(ct[k]), pxy.append((x, y)), pyaw.append(yaw)
        r["post_t"], r["post_xy"], r["post_yaw"] = np.array(pt), np.array(pxy), np.array(pyaw)
    gf = os.path.splitext(r["video"])[0] + ".goal.json"  # goal footprint in the phone video (scripts/phone_goal.py)
    if os.path.exists(gf):
        r["goal_px"] = json.load(open(gf))["frames"]
        r["pts"] = np.array(json.load(open(os.path.splitext(r["video"])[0] + ".pts.json")))
    if r.get("camera"):
        wall0 = float(p["wall"][0]) if "wall" in p else t_push
        r["cam_t"], r["cam"] = read_camera(r["camera"], wall0 + r["rel"]["STAND"] - 2.0, wall0 + r["rel"]["LIE"] + 8.0)
        r["cam_t"] = r["cam_t"] - wall0  # push time
    return r


def state_at(r, tp):
    """Index of the logged step at push time tp (held between logged steps: the log pauses while looking)."""
    return int(np.clip(np.searchsorted(r["t"], tp, side="right") - 1, 0, len(r["t"]) - 1))


def phase(r, tp):
    rel = r["rel"]
    if tp < rel["POLICY"]:
        return "Standing up", INK2
    if tp < 0:
        return "Policy on: settling", INK2
    if tp < r["t_succ"]:
        i = state_at(r, tp)
        if tp - r["t"][i] > 0.35:
            return "Checking: backs off to read the box tag again", ACC
        return "Pushing (policy in control)", INK
    if tp < rel["LIE"]:
        return "Goal reached: backs off", GOAL_C
    return "Lying down", INK2


def panel_title(im, x, y, txt):
    put(im, (x, y), upper(txt), 19, INK2, True)


def pose_at(r, tp):
    """Robot (x, y, yaw), box (x, y, yaw) and flags at push time tp, interpolated between logged steps so the top
    view moves at the video rate. While the log pauses (look-back) the last pose is held (stale); after the push the
    robot pose comes from the commanded back-off (estimated)."""
    t = r["t"]
    if tp < 0:
        return (0.0, 0.0, 0.0), tuple(r["box"][0]), False, False
    if tp > t[-1] and "post_t" in r:
        j = int(np.clip(np.searchsorted(r["post_t"], tp), 0, len(r["post_t"]) - 1))
        return (*r["post_xy"][j], r["post_yaw"][j]), tuple(r["box"][-1]), False, True
    i = state_at(r, tp)
    stale = tp < r["t_succ"] and tp - t[i] > 0.35
    if i + 1 < len(t) and t[i + 1] - t[i] < 0.35 and not stale:
        a = (tp - t[i]) / (t[i + 1] - t[i])
        xy = (1 - a) * r["xy"][i] + a * r["xy"][i + 1]
        dyaw = (r["yaw"][i + 1] - r["yaw"][i] + math.pi) % (2 * math.pi) - math.pi
        b0, b1 = r["box"][i], r["box"][i + 1]
        dby = (b1[2] - b0[2] + math.pi) % (2 * math.pi) - math.pi
        box = (b0[0] + a * (b1[0] - b0[0]), b0[1] + a * (b1[1] - b0[1]), b0[2] + a * dby)
        return (xy[0], xy[1], r["yaw"][i] + a * dyaw), box, stale, False
    return (*r["xy"][i], float(r["yaw"][i])), tuple(r["box"][i]), stale, False


SS = 3  # supersampling of the drawn panels


def topview(r, tp, w, h, box=True, robot=True):
    """Top view, forward up: robot path (LiDAR), box estimate (AprilTag), goal pose (square with the desired heading).
    Drawn at SS x the size and scaled down, for smooth lines."""
    S = SS
    im = Image.new("RGB", (w * S, h * S), BG)
    d = ImageDraw.Draw(im)
    px = (h - 24) / 2.9 * S  # pixels per metre: -0.3 .. 2.6 m
    ox, oy = w * S / 2, (h - 12) * S - 0.3 * px

    def P(x, y):
        return (ox - px * y, oy - px * x)

    for gx in np.arange(0.0, 2.51, 0.5):
        d.line([P(gx, w * S / 2 / px), P(gx, -w * S / 2 / px)], fill=GRID, width=S)
    for gy in np.arange(-2.0, 2.01, 0.5):
        d.line([P(-0.4, gy), P(2.7, gy)], fill=GRID, width=S)
    for gx in (0.0, 1.0, 2.0):
        y = P(gx, 0)[1] - 30 * S
        d.rectangle([4 * S, y + 4 * S, (14 + width(f"${gx:.0f}$ m", 22)) * S, y + 28 * S], fill=BG)
        put(im, (8 * S, y + 0.3 * 22 * S), f"${gx:.0f}$ m", 22 * S, INK3)

    def square(cx, cy, yaw, sz, **kw):
        c, sn = math.cos(yaw), math.sin(yaw)
        pts = [(cx + c * a - sn * b, cy + sn * a + c * b) for a, b in ((sz, sz), (-sz, sz), (-sz, -sz), (sz, -sz))]
        d.polygon([P(*q) for q in pts], **kw)

    # goal: the box pose wanted at the end, with a tick on the side that must face forward
    square(GOAL[0], GOAL[1], 0.0, BOX_SIZE / 2, outline=GOAL_C, width=3 * S)
    d.line([P(GOAL[0] + BOX_SIZE / 2, GOAL[1]), P(GOAL[0] + BOX_SIZE / 2 + 0.08, GOAL[1])], fill=GOAL_C, width=3 * S)
    (x, y, yaw), (bx, by, byaw), stale, est = pose_at(r, tp)
    i = state_at(r, tp)
    if tp >= 0:
        path = [P(*q) for q in r["xy"][:i + 1]] + ([] if stale or est else [P(x, y)])
        if len(path) > 1:
            d.line(path, fill=ACC, width=3 * S, joint="curve")
        if est:
            m = r["post_t"] <= tp
            post = [P(*q) for q in r["post_xy"][m]]
            for k in range(0, len(post) - 1, 4):  # dashed: estimated from the commands
                d.line(post[k:k + 3], fill=ACC_L, width=3 * S)
    if box:
        seen_recent = tp >= 0 and bool(r["seen"][max(0, i - 2):i + 1].any()) and (not stale or tp >= r["t_succ"])
        square(bx, by, byaw, BOX_SIZE / 2, fill=BOX_F if seen_recent else BOX_D, outline=BOX_E, width=2 * S)
    if robot:
        c, sn = math.cos(yaw), math.sin(yaw)
        body = [(0.28, 0.12), (-0.30, 0.12), (-0.30, -0.12), (0.28, -0.12)]
        hollow = stale or est
        d.polygon([P(x + c * a - sn * b, y + sn * a + c * b) for a, b in body], fill=None if hollow else ACC_L,
                  outline=INK3 if stale else ACC, width=2 * S)
        hx, hy = x + c * 0.28, y + sn * 0.28
        d.polygon([P(hx + c * a - sn * b, hy + sn * a + c * b) for a, b in ((0.07, 0.0), (0.0, 0.07), (0.0, -0.07))],
                  fill=INK3 if stale else ACC)
        note = "Pose not logged while backing off" if stale else ("After the goal: pose from the commands" if est else None)
        if note:
            put(im, (8 * S, (h - 34) * S + 0.3 * 22 * S), note, 22 * S, INK3)
    d.rectangle([0, 0, w * S - 1, h * S - 1], outline=RULE, width=S)
    return im.resize((w, h), Image.LANCZOS)


def legend(im, x, y):
    d = ImageDraw.Draw(im)
    d.line([(x, y + 15), (x + 30, y + 15)], fill=ACC, width=4)
    put(im, (x + 42, y), "Robot path (LiDAR)", 24, INK2)
    d.rectangle([x + 6, y + 40, x + 24, y + 58], fill=BOX_F, outline=BOX_E, width=2)
    put(im, (x + 42, y + 34), "Box (AprilTag; light: estimated)", 24, INK2)
    d.rectangle([x + 6, y + 74, x + 24, y + 92], outline=GOAL_C, width=2)
    put(im, (x + 42, y + 68), rf"Goal pose (within ${100 * POS_TOL:.0f}$ cm)", 24, INK2)


def dist_plot(r, tp, w, h):
    """Box-goal distance against time, drawn at SS x and scaled down."""
    S = SS
    im = Image.new("RGB", (w * S, h * S), BG)
    d = ImageDraw.Draw(im)
    T, D = max(16.0, r["t_succ"] + 1.0), 2.0
    x0, x1, y0, y1 = 50 * S, (w - 8) * S, 10 * S, (h - 32) * S

    def P(t, v):
        return (x0 + (x1 - x0) * t / T, y1 - (y1 - y0) * min(v, D) / D)

    for v in (0.5, 1.0, 1.5):
        d.line([P(0, v), P(T, v)], fill=GRID, width=S)
    d.rectangle([x0, y0, x1, y1], outline=INK3, width=S)
    d.line([P(0, POS_TOL), P(T, POS_TOL)], fill=GOAL_C, width=S)
    o = 0.3 * 21 * S
    put(im, (x0 - 6 * S, y0 - 8 * S + o), "$2$ m", 21 * S, INK3, align="right")
    put(im, (x0 - 6 * S, y1 - 16 * S + o), "$0$", 21 * S, INK3, align="right")
    put(im, (x0, y1 + 3 * S + o), "$0$", 21 * S, INK3)
    put(im, (x1, y1 + 3 * S + o), f"${T:.0f}$ s", 21 * S, INK3, align="right")
    if tp > 0:
        m = r["t"] <= tp
        tt, dd = list(r["t"][m]), list(r["dist"][m])
        if tp < r["t"][-1] and len(tt):  # reach the current time smoothly
            tt.append(tp), dd.append(float(np.interp(tp, r["t"], r["dist"])))
        pts = [P(t, v) for t, v in zip(tt, dd)]
        if len(pts) > 1:
            d.line(pts, fill=INK, width=3 * S, joint="curve")
        cx = P(min(tp, T), 0)[0]
        d.line([(cx, y0), (cx, y1)], fill=INK3, width=S)
    return im.resize((w, h), Image.LANCZOS)


def camera_inset(r, tp, w, draw_tags=1.0):
    """Onboard RealSense frame closest to push time tp, with the detected tag outlines (partly drawn if draw_tags < 1)."""
    k = int(np.clip(np.searchsorted(r["cam_t"], tp, side="right") - 1, 0, len(r["cam_t"]) - 1))
    frame, tags = r["cam"][k]
    s = w / frame.width
    im = frame.resize((w, round(frame.height * s)), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for tg in tags:
        c = [(x / 2 * s, y / 2 * s) for x, y in tg["c"]]  # corners recorded at full resolution
        c = c + c[:1]
        n = draw_tags * 4
        pts = [c[0]]
        for j in range(4):
            f = min(max(n - j, 0.0), 1.0)
            if f <= 0:
                break
            pts.append((c[j][0] + (c[j + 1][0] - c[j][0]) * f, c[j][1] + (c[j + 1][1] - c[j][1]) * f))
        if len(pts) > 1:
            d.line(pts, fill=(60, 140, 255), width=3, joint="curve")
    return im, len(tags)


def draw_goal(r, src, tv):
    """Goal footprint on the floor of the phone video (projected with the box tags, tracked as the phone moves)."""
    if "goal_px" not in r:
        return src
    k = int(np.clip(np.searchsorted(r["pts"], tv - 1e-3), 0, len(r["pts"]) - 1))
    poly = r["goal_px"][k]
    if poly is None:
        return src
    S = 2
    base = src.convert("RGBA")
    ov = Image.new("RGBA", (base.width * S, base.height * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    pp = [(x * S, y * S) for x, y in poly]
    d.polygon(pp, fill=GOAL_C + (70,))
    d.line(pp + pp[:1], fill=GOAL_C + (255,), width=3 * S, joint="curve")
    ov = ov.resize(base.size, Image.LANCZOS)
    out = Image.alpha_composite(base, ov).convert("RGB")
    lx = max(x for x, _ in poly) + 10
    ly = min(y for _, y in poly) - 4
    if 0 < lx < out.width - 60 and 0 < ly < out.height:
        ImageDraw.Draw(out).rectangle([lx - 5, ly - 5, lx + width("Goal", 22, True) + 1, ly + 25], fill=BG)
        put(out, (lx, ly), "Goal", 22, GOAL_C, True)
    return out


def real_frame(r, src, tv, speed):
    tp = tv - r["T_PUSH"]
    src = draw_goal(r, src, tv)
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, r["kicker"], "The Go2 pushes a cardboard box 2 m with its head",
           rf"Box $23\times23\times9$ cm $\cdot$ goal $2.0$ m ahead of the start pose $\cdot$ {r['note']}")
    RX = 1400
    RW = W - MX - RX  # right column
    vid, (vx, vy) = fit(src, (MX, 200, RX - 40 - MX, 760), sharpen=True)
    vy = 200
    im.paste(vid, (vx, vy))
    txt, col = phase(r, tp)
    right = rf"${speed:g}\times$ speed"
    if "cam" in r:  # picture-in-picture, top right of the phone video (the wall is there)
        ci, n = camera_inset(r, tp, 420)
        ix, iy = vx + vid.width - ci.width - 20, vy + 20
        d.rectangle([ix - 3, iy - 3, ix + ci.width + 2, iy + ci.height + 2], fill=BG)
        im.paste(ci, (ix, iy))
        right = rf"Inset: robot camera, ${n}$ tag{'' if n == 1 else 's'} detected $\cdot$ " + right
    label_under(im, vx, vy + vid.height + 14, vid.width, txt, right, col, mark=col)
    bottom = vy + vid.height
    tt = max(0.0, tp)
    put(im, (RX, vy - 10), rf"$t = {tt:.1f}$ s", 38, INK, True)
    y = vy + 48
    dh = 120  # distance plot
    th = bottom - (y + 28) - 104 - (26 + dh) - 16  # top view fills the rest
    panel_title(im, RX, y, "Top view from the robot logs")
    im.paste(topview(r, tp, RW, th), (RX, y + 28))
    y += 28 + th + 12
    legend(im, RX, y)
    y += 104
    panel_title(im, RX, y, "Box to goal distance")
    im.paste(dist_plot(r, tp, RW, bottom - (y + 26)), (RX, y + 26))
    if tp >= r["t_succ"]:
        lk = r["looks"]
        extra = "" if lk is None else (" $\\cdot$ no look-backs" if lk == 0 else f" $\\cdot$ ${lk}$ look-back to read the tag again")
        footer(im, rf"Success in ${r['t_succ']:.1f}$ s $\cdot$ estimated final error ${r['e_est']:.1f}$ cm (box tag, LiDAR pose){extra}")
    return im


# ----------------------------------------------------------------------------------------------- "how it works" scenes
PHOTO_T = 12.5  # phone-video second of the photo (robot standing behind the box)
PHOTO_PTS = dict(cam=(404, 246), box=(560, 352), lidar=(350, 186))  # points in the 848 x 478 frame


def how_task(s, D, r, task_clip):
    """The idea, shown in simulation: one push of the 23 cm box to a goal pose (Isaac Lab, policy 3n)."""
    im = canvas()
    header(im, r"How it works $\cdot$ 1 of 4", "The task: push a box to a goal, using only the head")
    frames, t_goal = task_clip
    n_play = min(len(frames) - 1, int(t_goal * 10) + 25)  # up to ~2.5 s after the goal
    speed = n_play / 10 / max(1.0, D - 1.5)
    k = min(n_play, int(s * speed * 10))
    vid, _ = fit(frames[k], (MX, 200, 1120, 630), sharpen=True)
    im.paste(vid, (MX, 200))
    put(im, (MX, 200 + vid.height + 16), r"Simulation (Isaac Lab)", 27, INK2)
    put(im, (MX + vid.width, 200 + vid.height + 16), rf"${speed:.1f}\times$ speed", 27, INK3, align="right")
    x = MX + 1120 + 50
    items = [("Box", r"cardboard, $23\times23\times9$ cm, about $1$ kg", INK),
             ("Goal", "a position and a heading (green square)", GOAL_C),
             ("Head only", "touching the box with legs or trunk is penalized", ACC),
             ("Camera on the head", "the box is lost from view as the head reaches it", INK)]
    for j, (name, what, col) in enumerate(items):
        a = ease((s - 0.8 - 1.2 * j) / 0.7)
        if a <= 0:
            continue
        y = 230 + 140 * j
        put(im, (x, y), name, 32, col, True, alpha=a)
        put(im, (x, y + 48), what, 26, INK2, alpha=a)
    put(im, (MX, 905), "The box slides and turns, and it vanishes from the camera right when the head reaches it.", 30, INK2,
        alpha=ease((s - 4.5) / 0.8))
    return im


def how_sense(s, D, r):
    im = canvas()
    header(im, r"How it works $\cdot$ 2 of 4", "What the robot measures, and what it remembers")
    cw, gap, y0 = 540, 66, 220
    xs = [MX + i * (cw + gap) for i in range(3)]
    t1, t2, t3 = 0.4, D * 0.30, D * 0.58
    d = ImageDraw.Draw(im)
    # 1. camera: tags light up one corner at a time
    a = ease((s - t1) / 0.7)
    if a > 0:
        put(im, (xs[0], y0), "1", 40, mix(ACC, a), True)
        put(im, (xs[0] + 40, y0 + 6), "Camera on the head", 32, INK, True, alpha=a)
        ci, n = camera_inset(r, 0.3, cw, draw_tags=ease((s - t1 - 0.8) / 1.5))
        paste_a(im, ci, (xs[0], y0 + 64), a)
        put(im, (xs[0], y0 + 90 + ci.height), "AprilTags on the lid give the box pose", 27, INK2, alpha=a)
        put(im, (xs[0], y0 + 132 + ci.height), r"$(x_b,\ y_b,\ \psi_b)$ relative to the robot", 30, INK, alpha=a)
    # 2. LiDAR: the path draws itself
    a = ease((s - t2) / 0.7)
    if a > 0:
        put(im, (xs[1], y0), "2", 40, mix(ACC, a), True)
        put(im, (xs[1] + 40, y0 + 6), "LiDAR on the back", 32, INK, True, alpha=a)
        tp = r["t_succ"] * ease((s - t2 - 0.5) / 3.0)
        paste_a(im, topview(r, tp, cw, 304, box=False), (xs[1], y0 + 64), a)
        put(im, (xs[1], y0 + 394), "Odometry gives the robot pose", 27, INK2, alpha=a)
        put(im, (xs[1], y0 + 436), r"$(x,\ y,\ \psi)$ in the start frame", 30, INK, alpha=a)
    # 3. memory: the box is often out of view
    a = ease((s - t3) / 0.7)
    if a > 0:
        put(im, (xs[2], y0), "3", 40, mix(ACC, a), True)
        put(im, (xs[2] + 40, y0 + 6), "Memory", 32, INK, True, alpha=a)
        ci, _ = camera_inset(r, 2.4, cw)
        paste_a(im, ci, (xs[2], y0 + 64), a)
        put(im, (xs[2] + 14, y0 + 74), "box under the head: no tags", 24, BG, True, alpha=a)
        # seen / not seen strip over the push
        sy, sh = y0 + 430, 34
        T = r["t_succ"]
        prog = ease((s - t3 - 0.5) / 2.5)
        for j in range(len(r["t"]) - 1):
            if r["t"][j] > T * prog:
                break
            x0 = xs[2] + cw * r["t"][j] / T
            x1 = xs[2] + cw * min(r["t"][j + 1], T) / T
            d.rectangle([x0, sy, max(x0 + 1, x1 - 1), sy + sh], fill=ACC if r["seen"][j] else (225, 225, 225))
        d.rectangle([xs[2], sy, xs[2] + cw, sy + sh], outline=mix(INK3, a), width=1)
        frac = 100 * float(np.mean(r["seen"][r["t"] < T]))
        put(im, (xs[2], sy + sh + 10), rf"Box seen in ${frac:.0f}\%$ of the policy steps", 27, INK2, alpha=a)
        put(im, (xs[2], sy + sh + 50), "Out of view: last estimate + odometry", 27, INK2,
            alpha=ease((s - t3 - 2.0) / 0.8))
        d.rectangle([xs[2], sy - 30, xs[2] + 16, sy - 14], fill=mix(ACC, a))
        put(im, (xs[2] + 24, sy - 38), "seen", 22, INK2, alpha=a)
        d.rectangle([xs[2] + 96, sy - 30, xs[2] + 112, sy - 14], fill=mix((225, 225, 225), a), outline=mix(INK3, a))
        put(im, (xs[2] + 120, sy - 38), "not seen", 22, INK2, alpha=a)
    return im


def plot_strip(im, x, y, w, h, t, v, tnow, T, lim, label, color):
    d = ImageDraw.Draw(im)
    d.rectangle([x, y, x + w, y + h], outline=RULE, width=1)
    zy = y + h / 2
    d.line([(x, zy), (x + w, zy)], fill=GRID)
    m = t <= tnow
    pts = [(x + w * ti / T, zy - (h / 2 - 4) * np.clip(vi / lim, -1, 1)) for ti, vi in zip(t[m], v[m])]
    if len(pts) > 1:
        d.line(pts, fill=color, width=3)
    put(im, (x - 12, y + h / 2 - 14), label, 30, INK, align="right")


def how_policies(s, D, r, frames):
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, r"How it works $\cdot$ 3 of 4", "Two learned policies: one decides where to go, the other walks")
    T = r["t_succ"]
    tp = T * ((s - 1.0) / max(1.0, D - 2.0)) % T if s > 1.0 else 0.0
    by, bh = 230, 170
    blocks = [(MX, 300, "Measurements", [r"box $(x_b, y_b, \psi_b)$", r"goal, robot velocity"], INK3),
              (MX + 410, 380, "Push policy", ["decides how the body moves", r"$10$ Hz"], ACC),
              (MX + 900, 380, "Locomotion policy", ["turns that into steps", r"$50$ Hz, frozen"], ACC),
              (MX + 1390, 338, "Motors", [r"PD control, $12$ joints", "targets become torques"], INK3)]
    appear = [0.3, 1.0, 1.7, 2.4]
    for (x, w, title, lines, col), t0 in zip(blocks, appear):
        a = ease((s - t0) / 0.6)
        if a <= 0:
            continue
        d.rectangle([x, by, x + w, by + bh], fill=mix(ACC_BG if col == ACC else (247, 247, 247), a), outline=mix(col, a), width=2)
        put(im, (x + 22, by + 18), title, 32, INK, True, alpha=a)
        for j, ln in enumerate(lines):
            put(im, (x + 22, by + 68 + 40 * j), ln, 27, INK2, alpha=a)
    # arrows with pulses: one per decision, at the real ratio 10 : 50 Hz (slowed down 10x)
    links = [(MX + 300, MX + 410, r"$\mathbf{o}_t$", 1.0, 1.0), (MX + 790, MX + 900, r"$\mathbf{c}_t$", 1.0, 1.7),
             (MX + 1280, MX + 1390, r"$\mathbf{q}^\star$", 5.0, 2.4)]
    ay = by + bh / 2
    for x0, x1, lab, rate, t0 in links:
        a = ease((s - t0) / 0.6)
        if a <= 0:
            continue
        arrow(d, (x0 + 6, ay), (x1 - 4, ay), fill=mix(INK2, a), w=3)
        put(im, ((x0 + x1) / 2, ay - 56), lab, 34, INK, align="center", alpha=a)
        if s > t0 + 0.6:
            for kq in range(int(rate) + 1):
                f = ((s - t0) * rate + kq / max(rate, 1)) % 1.0 if rate > 1 else ((s - t0) * rate) % 1.0
                cx = x0 + 6 + (x1 - x0 - 26) * f
                d.ellipse([cx - 6, ay - 6, cx + 6, ay + 6], fill=ACC)
                if rate <= 1:
                    break
    # the command vector, spelled out
    a = ease((s - 3.2) / 0.8)
    put(im, (MX + 410, 440), r"$\mathbf{c}_t = (v_x,\ v_y,\ \omega_z,\ h,\ \theta)$", 36, INK, alpha=a)
    put(im, (MX + 410, 490), "forward and sideways speed, turning rate, body height and pitch", 26, INK2, alpha=a)
    # live signals from the real run
    a = ease((s - 4.2) / 0.8)
    if a > 0:
        py0 = 560
        panel_title(im, MX + 410, py0, "Commands in the real push")
        plot_strip(im, MX + 410, py0 + 30, 380, 120, r["t"], r["cmd"][:, 0], tp, T, 0.7, r"$v_x$", ACC)
        plot_strip(im, MX + 410, py0 + 166, 380, 120, r["t"], r["cmd"][:, 2], tp, T, 1.0, r"$\omega_z$", ACC)
        panel_title(im, MX + 900, py0, "Joint targets (12)")
        j = int(np.clip(np.searchsorted(r["ctl_t"], tp), 0, len(r["ctl_t"]) - 1))
        m = (r["ctl_t"] >= 0) & (r["ctl_t"] <= T)
        q0 = r["q_des"][m].mean(0)
        dq = r["q_des"][j] - q0
        bx0, bw, bh2, cy = MX + 900, 380, 256, py0 + 30 + 128
        d.rectangle([bx0, py0 + 30, bx0 + bw, py0 + 30 + bh2], outline=RULE, width=1)
        d.line([(bx0, cy), (bx0 + bw, cy)], fill=GRID)
        for q in range(12):
            x = bx0 + 12 + q * (bw - 24) / 12
            v = float(np.clip(dq[q] / 0.6, -1, 1)) * (bh2 / 2 - 8)
            d.rectangle([x + 4, min(cy, cy - v), x + (bw - 24) / 12 - 4, max(cy, cy - v)], fill=ACC_L if q % 3 else ACC)
        put(im, (bx0, py0 + 296), r"deviation from the mean pose (full scale $0.6$ rad)", 22, INK3)
        # the robot itself, at the same instant
        panel_title(im, MX + 1390, py0, rf"The robot at $t = {tp:.1f}\,\mathrm{{s}}$")
        fr = min(frames, key=lambda f: abs(f[0] - (r["T_PUSH"] + tp)))[1]
        ph, _ = fit(fr, (0, 0, 338, 400))
        im.paste(ph, (MX + 1390, py0 + 30))
    return im


def how_sim(s, D, isaac):
    im = canvas()
    header(im, r"How it works $\cdot$ 4 of 4", "Learned by trial and error, in simulation")
    f = isaac[int(s * 15) % len(isaac)]
    vid, _ = fit(f, (MX, 200, 860, 484))
    im.paste(vid, (MX, 200))
    put(im, (MX, 700), r"Isaac Lab: thousands of robots in parallel, new box every episode", 26, INK2)
    x = MX + 940
    a = ease((s - 0.6) / 0.8)
    put(im, (x, 210), "Reward", 32, INK, True, alpha=a)
    put(im, (x, 262), r"$r = r_{\mathrm{progress}} + r_{\mathrm{head}} + r_{\mathrm{goal}}"
                      r" - r_{\mathrm{contact}} - r_{\mathrm{jerk}}$", 40, INK, alpha=a)
    terms = [("+", "the box gets closer to the goal", GOAL_C), ("+", "the box stays in front of the head", GOAL_C),
             ("+", "bonus when it arrives", GOAL_C), ("−", "the trunk or legs touch the box", NEG),
             ("−", "jerky commands", NEG)]
    for j, (sg, txt, col) in enumerate(terms):
        b = ease((s - 1.6 - 0.7 * j) / 0.6)
        put(im, (x, 350 + 48 * j), "$+$" if sg == "+" else "$-$", 34, col, alpha=b)
        put(im, (x + 40, 352 + 48 * j), txt, 29, INK2, alpha=b)
    a = ease((s - 5.4) / 0.8)
    put(im, (x, 630), "Randomized in every episode", 32, INK, True, alpha=a)
    for j, ln in enumerate([r"box size $0.15$ to $0.60$ m, mass up to $5$ kg", "friction, center of mass",
                            "camera field of view, sensor noise and delay"]):
        put(im, (x, 680 + 42 * j), ln, 28, INK2, alpha=ease((s - 5.8 - 0.4 * j) / 0.6))
    a = ease((s - D + 3.0) / 0.8)
    if a > 0:
        d = ImageDraw.Draw(im)
        d.rectangle([MX, 860, W - MX, 940], fill=mix(ACC_BG, a), outline=mix(ACC, a), width=2)
        put(im, (W / 2, 875), r"Then both policies are frozen and copied to the robot: no tuning on the hardware", 32,
            ACC, True, align="center", alpha=a)
    return im


ROBOT_PHOTO, ROBOT_ZOOM = "medidas/IMG_20261207_223830.jpg", "medidas/IMG_20261207_223852.jpg"
# callout points in the photo scaled to 1020 x 768
THEORY = [  # (equation, what it says), revealed one by one
    (r"$\mathbf{c}_t = \pi_\theta(\mathbf{o}_t)$", r"Push policy, $10$ Hz: a neural network maps what the robot measures to a body command"),
    (r"$\mathbf{o}_t = (\hat{\mathbf{x}}_b,\ \nu_t,\ \mathbf{x}_g,\ \mathbf{v},\ \boldsymbol{\omega},\ \mathbf{g},\ \mathbf{c}_{t-5:t-1})$",
     r"Box pose estimate and in-view flag, goal pose, body velocity, gravity, last commands"),
    (r"$\hat{\mathbf{x}}_b \leftarrow \mathbf{T}(-\mathbf{v}\,\Delta t,\ -\omega_z \Delta t)\ \hat{\mathbf{x}}_b \quad \mathrm{if}\ \nu_t = 0$",
     "Box out of view: its last pose is carried forward with the robot's own motion"),
    (r"$\mathbf{q}^\star_t = \pi_{\mathrm{loco}}(\mathbf{s}_t,\ \mathbf{c}_t), \quad \boldsymbol{\tau} = K_p(\mathbf{q}^\star - \mathbf{q}) - K_d\,\dot{\mathbf{q}}$",
     r"Locomotion policy, $50$ Hz: $12$ joint targets, turned into torques by a PD loop"),
    (r"$J(\theta) = \mathrm{E}\left[\sum_t \gamma^t\, r_t\right], \quad \theta \leftarrow \theta + \alpha\, \nabla_\theta J$",
     "PPO over thousands of randomized worlds; the critic also sees the true box pose"),
]
LOOP = [("Push policy", r"$\pi_\theta$"), ("Locomotion", r"$\pi_{\mathrm{loco}}$"), ("Motors", "PD"),
        ("Robot and box", "world"), ("Camera, LiDAR", "sensors")]
LOOP_EDGES = [r"$\mathbf{c}_t$", r"$\mathbf{q}^\star$", r"$\boldsymbol{\tau}$", "", r"$\mathbf{o}_t$"]
LOOP_FOR_ITEM = [0, 4, 4, 1, 0]  # block highlighted while each equation is new


def theory_scene(s, D):
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, r"How it works $\cdot$ the model", "What each network sees, and what it does")
    n = len(THEORY)
    t_item = [D * (0.04 + 0.86 * k / n) for k in range(n)]
    y = 240
    cur = 0
    for k, (eq, txt) in enumerate(THEORY):
        a = ease((s - t_item[k]) / 0.6)
        if a > 0:
            cur = k
        put(im, (MX, y), eq, 40, mix(INK, a), alpha=a)
        put(im, (MX, y + 62), txt, 26, mix(INK2, a), alpha=a)
        y += 150
    # the loop, on the right: blocks on a circle, the active one filled
    cx, cy, R = 1500, 560, 250
    pos = [(cx + R * math.sin(2 * math.pi * k / len(LOOP)), cy - R * math.cos(2 * math.pi * k / len(LOOP))) for k in range(len(LOOP))]
    act = LOOP_FOR_ITEM[cur] if s >= t_item[0] else -1
    for k, ((ax, ay), (bx, by)) in enumerate(zip(pos, pos[1:] + pos[:1])):
        ang = math.atan2(by - ay, bx - ax)
        p0 = (ax + 120 * math.cos(ang), ay + 50 * math.sin(ang))
        p1 = (bx - 120 * math.cos(ang), by - 50 * math.sin(ang))
        arrow(d, p0, p1, fill=INK3, w=3)
        if LOOP_EDGES[k]:
            mx_, my_ = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
            ox, oy = (mx_ - cx), (my_ - cy)
            L = math.hypot(ox, oy) or 1
            put(im, (mx_ + 34 * ox / L, my_ + 34 * oy / L - 12), LOOP_EDGES[k], 30, INK, align="center")
    for k, ((x, y_), (name, sym)) in enumerate(zip(pos, LOOP)):
        on = k == act
        d.rectangle([x - 115, y_ - 46, x + 115, y_ + 46], fill=ACC_BG if on else BG, outline=ACC if on else RULE, width=3 if on else 2)
        put(im, (x, y_ - 30), name, 26, INK, True, align="center")
        put(im, (x, y_ + 6), sym, 26, INK2, align="center")
    put(im, (cx, cy - 12), r"$10$ Hz loop", 24, INK3, align="center")
    return im


def map_panel(w, h, a_goal):
    """LiDAR occupancy map of the room (Dec 8) with the robot where the map was made and a goal picked on it."""
    S = SS
    mp = np.load("logs/real/F_mapa/mapa1_map.npz")
    res, occ, org = 0.04, mp["occ"], mp["origin"]
    ii, jj = np.nonzero(occ)
    xs, ys = org[0] + (ii + 0.5) * res, org[1] + (jj + 0.5) * res
    im = Image.new("RGB", (w * S, h * S), BG)
    d = ImageDraw.Draw(im)
    x0, x1, y0, y1 = xs.min() - 0.2, xs.max() + 0.2, ys.min() - 0.2, ys.max() + 0.2
    k = min(w * S / (x1 - x0), h * S / (y1 - y0))
    ox, oy = (w * S - k * (x1 - x0)) / 2, (h * S - k * (y1 - y0)) / 2

    def P(x, y):
        return (ox + k * (x - x0), h * S - (oy + k * (y - y0)))

    c = 0.5 * res * k
    for x, y in zip(xs, ys):
        px, py = P(x, y)
        d.rectangle([px - c, py - c, px + c, py + c], fill=(70, 70, 70))
    # robot where the map was made
    px, py = P(0, 0)
    d.ellipse([px - 7 * S, py - 7 * S, px + 7 * S, py + 7 * S], fill=ACC)
    arrow(d, (px, py), P(0.4, 0.0), fill=ACC, w=4 * S, head=14 * S)
    put(im, (px - 10 * S, py + 16 * S), "Robot", 22 * S, ACC)
    # goal picked on the map: footprint, then the heading dragged out
    if a_goal > 0:
        gx, gy, hb = 1.2, 0.65, 0.115
        col = mix(GOAL_C, min(1.0, a_goal * 2))
        d.rectangle([*P(gx - hb, gy + hb), *P(gx + hb, gy - hb)], outline=col, width=4 * S)
        ah = min(1.0, max(0.0, a_goal * 2 - 1))
        if ah > 0:
            arrow(d, P(gx + hb, gy), P(gx + hb + 0.35 * ah, gy), fill=col, w=4 * S, head=12 * S)
        gxp, gyp = P(gx - hb, gy - hb)
        put(im, (gxp, gyp + 10 * S), "Goal", 22 * S, col)
    d.rectangle([0, 0, w * S - 1, h * S - 1], outline=RULE, width=S)
    return im.resize((w, h), Image.LANCZOS)


def goal_scene(s, D):
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, r"Real robot $\cdot$ the goal", "Where should the box go?",
           "The robot tracks its own pose with the LiDAR, so a goal can be given in the room")
    # left: these trials
    lx, lw, top, ph = MX, 760, 250, 600
    panel_title(im, lx, top, "In these trials")
    S = SS
    pl = Image.new("RGB", (lw * S, ph * S), BG)
    dl = ImageDraw.Draw(pl)
    k = ph * S / 3.0

    def P(x, y):  # forward is up
        return (lw * S / 2 - k * y, ph * S - 0.35 * k - k * x)

    for gx in np.arange(0.0, 2.6, 0.5):
        dl.line([P(gx, -1.2), P(gx, 1.2)], fill=GRID, width=S)
    a1 = ease(s / 1.5)
    px, py = P(0, 0)
    dl.polygon([P(0.28, 0.0), P(-0.1, 0.12), P(-0.1, -0.12)], fill=ACC)
    hb = 0.115
    dl.rectangle([*P(1.0 + hb, hb), *P(1.0 - hb, -hb)], fill=BOX_F, outline=BOX_E, width=2 * S)
    L = 2.0 * a1
    for j in np.arange(0.3, max(0.3, L - 0.12), 0.12):
        dl.line([P(j, 0), P(min(j + 0.06, L - 0.12), 0)], fill=INK3, width=3 * S)
    if a1 >= 1:
        dl.rectangle([*P(2.0 + hb, hb), *P(2.0 - hb, -hb)], outline=GOAL_C, width=4 * S)
    pl = pl.resize((lw, ph), Image.LANCZOS)
    im.paste(pl, (lx, top + 30))
    d.rectangle([lx, top + 30, lx + lw - 1, top + 30 + ph - 1], outline=RULE)
    put(im, (lx + lw / 2 + 60, top + 30 + ph - 0.35 * ph / 3.0 - 2.0 * ph / 3.0 - 16), r"Goal, $2$ m ahead", 26, GOAL_C)
    put(im, (lx + lw / 2 + 60, top + 30 + ph - 0.35 * ph / 3.0 - 1.0 * ph / 3.0 - 16), "Box", 26, INK2)
    put(im, (lx + lw / 2 + 40, top + 30 + ph - 0.35 * ph / 3.0 - 16), "Start mark", 26, ACC)
    put(im, (lx, top + 30 + ph + 20), "Goal fixed in the start frame; LiDAR odometry keeps it in place", 26, INK2)
    # right: on the map
    rx = lx + lw + 80
    rw = W - MX - rx
    a2 = ease((s - D * 0.45) / 0.8)
    if a2 > 0:
        panel_title(im, rx, top, "Or picked on the room map")
        mp = map_panel(rw, ph, ease((s - D * 0.55) / 1.6))
        paste_a(im, mp, (rx, top + 30), a2)
        put(im, (rx, top + 30 + ph + 20), "LiDAR map: tap the goal and its heading; the robot relocalizes first", 26, mix(INK2, a2))
    return im


ROBOT_PTS = dict(cam=(748, 148), lidar=(690, 182), jetson=(520, 250), motor=(330, 285))
SENSORS = [("cam", "Intel RealSense D435i", "RGB camera tilted to the floor: reads the box tags"),
           ("lidar", "Livox Mid-360", "3D LiDAR: where the robot is (odometry)"),
           ("jetson", "NVIDIA Jetson Orin NX", "onboard computer: runs everything"),
           ("motor", r"$12$ motors and an IMU", "joint angles, body orientation")]


def robot_scene(s, D, photo):
    im = canvas()
    header(im, "The robot", "Unitree Go2 EDU, with sensors we mounted and software we wrote")
    ph, (px, py) = fit(photo, (MX, 200, 980, 740))
    py = 200
    im.paste(ph, (px, py))
    k = ph.width / 1020
    d = ImageDraw.Draw(im)
    x = MX + 1040
    step = (D - 6.0) / len(SENSORS)
    for j, (key, name, what) in enumerate(SENSORS):
        a = ease((s - 0.8 - step * j) / 0.6)
        if a <= 0:
            continue
        y = 220 + 120 * j
        p = (px + ROBOT_PTS[key][0] * k, py + ROBOT_PTS[key][1] * k)
        q = (x - 16, y + 22)
        c = mix(ACC, a)
        d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], outline=c, width=3)
        e = ease(a * 1.4)
        d.line([p, (p[0] + (q[0] - p[0]) * e, p[1] + (q[1] - p[1]) * e)], fill=c, width=2)
        put(im, (x, y), name, 32, INK, True, alpha=a)
        put(im, (x, y + 46), what, 27, INK2, alpha=a)
    a = ease((s - (D - 5.5)) / 0.8)
    if a > 0:
        d.rectangle([x - 10, 720, W - MX, 940], fill=mix(ACC_BG, a), outline=mix(ACC, a), width=2)
        put(im, (x + 14, 742), "Nothing here is factory software", 32, ACC, True, alpha=a)
        for j, ln in enumerate(["Perception, odometry, both policies and the joint",
                                r"control at $50$ Hz are our own code. Only the motor",
                                "drivers come from Unitree."]):
            put(im, (x + 14, 796 + 40 * j), ln, 28, INK, alpha=a)
    return im


class Clip:
    """Looping reader of a video file, one frame per call, optionally cropping a top bar (old captions)."""

    def __init__(self, path, crop_top=0, start=0.0):
        self.path, self.crop, self.start = path, crop_top, start
        self._open()

    def _open(self):
        self.rd = imageio.get_reader(self.path)
        self.fps = self.rd.get_meta_data()["fps"]
        self.acc = 0.0
        for _ in range(int(self.start * self.fps)):
            self.rd.get_next_data()
        if not hasattr(self, "last"):
            img = Image.fromarray(self.rd.get_next_data())
            self.last = img.crop((0, self.crop, img.width, img.height)) if self.crop else img

    def next(self):
        self.acc += self.fps / FPS
        f = None
        while self.acc >= 1.0:
            try:
                f = self.rd.get_next_data()
            except (IndexError, StopIteration):
                self._open()
                f = self.rd.get_next_data()
            self.acc -= 1.0
        if f is not None:
            img = Image.fromarray(f)
            self.last = img.crop((0, self.crop, img.width, img.height)) if self.crop else img
        return self.last


TRAIN_CLIPS = [("videos/etapa1c2_real_model2999.mp4", 0, "Locomotion: follow speed, height and pitch commands"),
               ("videos/etapa1b_posture_model1499.mp4", 0, "Locomotion: crouch and tilt the body on command"),
               (args.isaac, 0, "Pushing: boxes of many sizes and masses"),
               (args.isaac, 0, "Pushing: the goal has a position and a heading")]
TRAIN_START = [3.0, 3.0, 0.0, 80.0]  # seconds into each clip


def train_grid(s, frames):
    im = canvas()
    header(im, r"Training $\cdot$ Isaac Lab", r"Thousands of robots learn at once, $2048$ in parallel",
           "First to walk on command, then to push")
    gw, gh, gap = (W - 2 * MX - 24) // 2, 0, 24
    gh = round(gw * 9 / 16)
    gh = min(gh, (H - 230 - 60 - gap) // 2 - 40)
    gw2 = round(gh * 16 / 9)
    x0 = (W - 2 * gw2 - gap) // 2
    for j, (fr, (_, _, lab)) in enumerate(zip(frames, TRAIN_CLIPS)):
        cx, cy = x0 + (j % 2) * (gw2 + gap), 196 + (j // 2) * (gh + 44 + gap)
        a = ease((s - 0.25 * j) / 0.5)
        th = fr.copy()
        th = th.crop(_cover(th.width, th.height, gw2, gh)).resize((gw2, gh), Image.LANCZOS)
        paste_a(im, th, (cx, cy), a)
        put(im, (cx, cy + gh + 8), lab, 26, INK2, alpha=a)
    return im


def _cover(w, h, tw, th):
    """Centred crop box of a w x h image with the aspect of tw x th."""
    if w / h > tw / th:
        nw = h * tw / th
        return (round((w - nw) / 2), 0, round((w + nw) / 2), h)
    nh = w * th / tw
    return (0, round((h - nh) / 2), w, round((h + nh) / 2))


MJ_PUSH = 8.74  # MuJoCo video second of the push start (sim time at policy start + 1 s, from recta.truth.npy and recta.npz)


def sim_vs_real(sim, real, tp, r):
    im = canvas()
    header(im, "Simulation and reality", "Same policy, same task: push the box 2 m straight ahead",
           "Left: MuJoCo, with the robot's deployment code. Right: the real Go2. Box start poses differ slightly.")
    gap = 32
    w = (W - 2 * MX - gap) // 2
    h = round(w * 9 / 16)
    for j, (fr, lab) in enumerate(((sim, "Simulation (MuJoCo)"), (real, "Real robot"))):
        x = MX + j * (w + gap)
        th = fr.crop(_cover(fr.width, fr.height, w, h)).resize((w, h), Image.LANCZOS)
        if j == 1:
            th = th.filter(ImageFilter.UnsharpMask(radius=1.2, percent=40, threshold=2))
        put(im, (x, 214), lab, 32, INK, True)
        im.paste(th, (x, 262))
    put(im, (MX, 262 + h + 20), rf"$t = {max(tp, 0.0):.1f}$ s after the push starts", 30, INK2)
    put(im, (W - MX, 262 + h + 20), r"$1\times$ speed", 30, INK3, align="right")
    return im


# ----------------------------------------------------------------------------------------------- video plumbing
@functools.lru_cache(maxsize=1)
def corner_logos(h=54):
    """Logo strip shown at the bottom centre of every frame."""
    lgs = [lg for lg in (logo(n) for n in ("raptor", "tamiu", "itch")) if lg is not None]
    lgs = [lg.resize((round(lg.width * h / lg.height), h), Image.LANCZOS) for lg in lgs]
    strip = Image.new("RGBA", (sum(lg.width for lg in lgs) + 36 * (len(lgs) - 1), h), (255, 255, 255, 0))
    x = 0
    for lg in lgs:
        strip.paste(lg, (x, 0), lg)
        x += lg.width + 36
    return strip


def brand(im):
    s = corner_logos()
    im = im.copy()
    im.paste(s, ((W - s.width) // 2, H - 16 - s.height), s)
    return im


class Writer:
    def __init__(self, path):
        self.w = imageio.get_writer(path, fps=FPS, codec="libx264", quality=None, macro_block_size=8, pixelformat="yuv420p",
                                    output_params=["-crf", "16", "-preset", "slow", "-tune", "film"])
        self.n = 0

    brand = True  # logos at the bottom centre (off for the title and closing cards)

    def add(self, im, secs=None, frames=1):
        a = np.asarray(brand(im) if self.brand else im)
        for _ in range(frames if secs is None else round(secs * FPS)):
            self.w.append_data(a)
            self.n += 1

    def fade(self, a, b, secs=0.5):
        a, b = np.asarray(a).astype(np.float32), np.asarray(b).astype(np.float32)
        k = round(secs * FPS)
        for i in range(k):
            s = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / k)
            self.add(Image.fromarray(((1 - s) * a + s * b).astype(np.uint8)))


def video_frames(path):
    """(time, frame); phone videos have a <name>.pts.json with the true frame times (they drop frames)."""
    rd = imageio.get_reader(path)
    fps = rd.get_meta_data()["fps"]
    pf = os.path.splitext(path)[0] + ".pts.json"
    pts = json.load(open(pf)) if os.path.exists(pf) else None
    for i, f in enumerate(rd):
        yield (pts[i] if pts is not None and i < len(pts) else i / fps), Image.fromarray(f)


def resample(path, schedule):
    """schedule: list of (t0, t1, speed) in source seconds; yields (src_time, frame, speed) at the output rate."""
    want = []
    for t0, t1, sp in schedule:
        n = int((t1 - t0) * FPS / sp)
        want += [(t0 + j * sp / FPS, sp) for j in range(n)]
    gen, (ts, fr) = video_frames(path), (None, None)
    nxt = next(gen)
    for tw, sp in want:
        while nxt is not None and nxt[0] <= tw:
            ts, fr = nxt
            nxt = next(gen, None)
        if fr is not None:
            yield ts, fr, sp


def sim_frame(src, kicker, title, sub, top, bottom, speed=r"$1\times$"):
    im = canvas()
    header(im, kicker, title, sub)
    vid, (vx, vy) = fit(src, (MX, 200, W - 2 * MX, 790))
    vy = 200
    im.paste(vid, (vx, vy))
    cy = vy + vid.height + 14
    right = (top + r" $\cdot$ " if (bottom and top) else "") + f"{speed} speed"
    if bottom:
        label_under(im, vx, cy, vid.width, bottom, right, GOAL_C, mark=GOAL_C)
    else:
        label_under(im, vx, cy, vid.width, top or "", right, INK)
    return im


SIM2REAL = [  # policy 3n, box 23x23x9 cm (logs/3p/eval_3n_b23_*.json, logs/3q/mujoco/3n_*.ctrl.log, real trials)
    ("Isaac Lab", "ideal box detection", "$960$", r"$99.7\%$", r"$7.6$ cm", "median"),
    ("Isaac Lab", "tag failures measured on the robot", "$960$", r"$97.3\%$", r"$7.3$ cm", "median"),
    ("MuJoCo", "deployment code, rendered camera", "$4$", "$4/4$", r"$2.6$ to $9.9$ cm", "ground truth"),
    ("Real Go2", "seven trials in a row", "$7$", "$7/7$", r"$7$ cm", "mean, estimated"),
]


def results_card(runs_tab=None):
    """From simulation to the robot: the same policy at every step, one row each."""
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, "Simulation to reality", "The same policy, from training to the robot",
           r"Push policy $\cdot$ box $23\times23\times9$ cm $\cdot$ nothing retuned between rows")
    cols = [MX, 820, 1110, 1380]
    y0, rh = 250, 128
    for x, t in zip(cols, ("Where", "Trials", "Success", "Final error")):
        put(im, (x, y0), t.upper(), 24, INK3)
    d.line([(MX, y0 + 44), (W - MX, y0 + 44)], fill=INK, width=2)
    for k, (where, how, n, succ, err, note) in enumerate(SIM2REAL):
        y = y0 + 64 + k * rh
        if where == "Real Go2":
            d.rectangle([MX - 16, y - 14, W - MX + 16, y + rh - 22], fill=ACC_BG)
        put(im, (cols[0], y), where, 40, ACC if where == "Real Go2" else INK, True)
        put(im, (cols[0], y + 54), how, 26, INK2)
        put(im, (cols[1], y + 4), n, 40, INK)
        put(im, (cols[2], y + 4), succ, 40, INK, True)
        put(im, (cols[3], y + 4), err, 40, INK)
        put(im, (cols[3], y + 54), note, 26, INK2)
        if k < len(SIM2REAL) - 1:
            d.line([(MX, y + rh - 30), (W - MX, y + rh - 30)], fill=RULE, width=1)
    yb = y0 + 64 + len(SIM2REAL) * rh + 10
    put(im, (MX, yb), r"Isaac Lab: random starts $0.8$ to $3$ m from the goal, box mass $0.5$ to $1.5$ kg, no falls. "
        r"MuJoCo: straight, rotated box, offset box, goal to the side.", 26, INK2)
    return im


TABLE = [("$1$", "$1.00,\\ +0.05$", "$8.0$", "$9$", "$5$"), ("$2$", "$0.64,\\ +0.39$", "$8.1$", "$8$", "$15$"),
         ("$3$", "$0.82,\\ +0.19$", "$7.4$", "$5$", "$30^\\ast$"), ("$4$", "$1.06,\\ -0.10$", "$8.9$", "$6$", "--"),
         ("$5$", "$1.01,\\ -0.12$", "$8.7$", "$8$", "good"), ("$6$", "$1.06,\\ +0.03$", "$7.6$", "$8$", "--"),
         ("$7$ (untethered)", "$0.93,\\ +0.05$", "$15.0$", "$7.5$", "--")]


LOGO_DIRS = ("videos/paper/logos", "medidas/logos")
AUTHORS = [("Gerardo Flores", "1,2"), ("Abraham Rodríguez-Mata", "2")]
AFFIL = [r"$^1$ RAPTOR Lab, Texas A&M International University, Laredo, TX, USA",
         r"$^2$ Tecnológico Nacional de México / Instituto Tecnológico de Chihuahua, Mexico"]


def authors_line(im, x, y, size):
    for i, (n, sup) in enumerate(AUTHORS):
        x += put(im, (x, y), n, size) + (70 if i < len(AUTHORS) - 1 else 0)


def logo(name):
    for d in LOGO_DIRS:
        for ext in (".png", ".jpg"):
            f = os.path.join(d, name + ext)
            if os.path.exists(f):
                return Image.open(f).convert("RGBA")
    return None


def logo_row(im, x, y, h=96):
    for name, txt in (("raptor", "RAPTOR Lab"), ("tamiu", "TAMIU"), ("itch", "IT Chihuahua")):
        lg = logo(name)
        if lg is not None:
            lg = lg.resize((round(lg.width * h / lg.height), h), Image.LANCZOS)
            im.paste(lg, (x, y), lg)
            x += lg.width + 72
        else:
            x += put(im, (x, y + h / 2 - 24), txt, 40, INK, True) + 72


TITLE = "Pushing Boxes with the Head"
SUBTITLE = "Hierarchical reinforcement learning on a quadruped, from simulation to the real robot"


def cover_crop(img, w, h, c=None, zoom=1.0):
    """Crop img to w x h (cover fit), centred on c (pixels of img) when given."""
    r = max(w / img.width, h / img.height) * zoom
    im = img.resize((round(img.width * r), round(img.height * r)), Image.LANCZOS)
    cx, cy = (c[0] * r, c[1] * r) if c else (im.width / 2, im.height / 2)
    x = int(min(max(cx - w / 2, 0), im.width - w))
    y = int(min(max(cy - h / 2, 0), im.height - h))
    return im.crop((x, y, x + w, y + h))


def intro_card(shots=None):
    """Title text on the left; on the right, the same push in Isaac Lab, MuJoCo and on the real Go2."""
    im = canvas()
    d = ImageDraw.Draw(im)
    x = 120
    put(im, (x, 250), "Pushing Boxes", 92, INK, True)
    put(im, (x, 356), "with the Head", 92, INK, True)
    put(im, (x, 492), "Hierarchical reinforcement learning on a quadruped,", 34, INK2)
    put(im, (x, 538), "from simulation to the real robot", 34, INK2)
    authors_line(im, x, 650, 36)
    logo_row(im, x, 760, h=88)
    if shots:
        sx, sw, sh, g = 1130, 690, 300, 36
        y = (H - 3 * sh - 2 * g) // 2
        for k, (img, lab) in enumerate(shots):
            yy = y + k * (sh + g)
            im.paste(img.resize((sw, sh), Image.LANCZOS) if img.size != (sw, sh) else img, (sx, yy))
            put(im, (sx - 20, yy + sh // 2 - 18), lab, 28, INK2, align="right")
    return im


def cover_shots(photo):
    """Isaac Lab, MuJoCo and real frames for the title card."""
    sw, sh = 690, 300
    isaac = Image.fromarray(imageio.get_reader(args.task_clip).get_data(110))
    mj = Image.fromarray(imageio.get_reader(args.mujoco).get_data(int((MJ_PUSH + 1.8) * 25)))
    bx, by = PHOTO_PTS["box"]
    cx, cy = PHOTO_PTS["cam"]
    return [(cover_crop(isaac, sw, sh, None, 1.25), "Isaac Lab"), (cover_crop(mj, sw, sh, None, 1.0), "MuJoCo"),
            (cover_crop(photo, sw, sh, ((bx + cx) / 2 - 40, (by + cy) / 2), 1.1), "Real Go2")]


def end_card():
    """Closing slide: title, authors, logos, code."""
    im = canvas()
    d = ImageDraw.Draw(im)
    x = 200
    put(im, (x, 250), TITLE, 76, INK, True)
    put(im, (x, 352), SUBTITLE, 34, INK2)
    authors_line(im, x, 470, 40)
    logo_row(im, x, 580, h=96)
    d.line([(x, 790), (W - 200, 790)], fill=RULE, width=1)
    put(im, (x, 812), "github.com/gfloresc/go2-push", 32, INK2)
    put(im, (W - 200, 812), "Thank you", 32, INK2, align="right")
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
                assert w.getframerate() == sr, f"{key}.wav must be {sr} Hz"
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
                    "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out],
                   check=True)
    os.remove(wav)


def run_schedule(r):
    """From 2 s before the push to 2 s after it lies down; standing up is cut (it is silent and slow)."""
    return [(max(0.0, r["T_PUSH"] - 2.0), r["T_PUSH"] + r["rel"]["LIE"] + 2.0, 1.0)]


def how_assets(r):
    frames = [(ts, f) for ts, f in video_frames(r["video"]) if r["T_PUSH"] - 0.2 <= ts <= r["T_PUSH"] + r["t_succ"] + 0.2]
    photo = min(frames + [(ts, f) for ts, f in video_frames(r["video"]) if abs(ts - PHOTO_T) < 0.05],
                key=lambda x: abs(x[0] - PHOTO_T))[1]
    rd = imageio.get_reader(args.isaac)
    isaac = [Image.fromarray(f) for i, f in enumerate(rd) if i < 450 and i % 2 == 0]
    from PIL import ImageOps

    robot = ImageOps.exif_transpose(Image.open(ROBOT_PHOTO)).resize((2040, 1536), Image.LANCZOS)
    tc = os.path.splitext(args.task_clip)[0]
    task = ([Image.fromarray(f) for i, f in enumerate(imageio.get_reader(args.task_clip)) if i >= 2],  # frame 0-1: empty scene
            json.load(open(tc + ".json"))["episodes"][0]["t_goal"])
    return frames, (photo, task), isaac, robot


SCENES = [("robot", robot_scene), ("how1", how_task), ("how2", how_sense), ("how3", how_policies), ("theory", theory_scene),
          ("how4", how_sim)]


def scene(fn, s, D, r, frames, photo, isaac, robot):
    if fn is robot_scene:
        return robot_scene(s, D, robot)
    if fn is how_task:
        return how_task(s, D, r, photo[1])
    if fn is how_sense:
        return how_sense(s, D, r)
    if fn is how_policies:
        return how_policies(s, D, r, frames)
    if fn is theory_scene:
        return theory_scene(s, D)
    return how_sim(s, D, isaac)


def main():
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    runs = [load_run(dict(r)) for r in RUNS]
    hr = runs[HOW]
    frames, photo, isaac, robot = how_assets(hr)
    intro = intro_card(cover_shots(photo[0]))
    dur = json.load(open(os.path.join(args.narration, "durations.json")))
    if args.preview:
        base = os.path.splitext(args.out)[0]
        intro.save(base + "_intro.png")
        section_card("03", "Real robot", r"Unitree Go2 EDU $\cdot$ policies on the onboard Jetson $\cdot$ no fine-tuning").save(
            base + "_section.png")
        results_card(TABLE).save(base + "_results.png")
        goal_scene(9.0, 12.0).save(base + "_goal.png")
        end_card().save(base + "_end.png")
        for key, fn in SCENES:
            D = dur.get(key, 12.0) + 1.0
            for frac in (0.5, 1.0):
                scene(fn, D * frac, D, hr, frames, photo, isaac, robot).save(base + f"_{key}_{frac:.1f}.png")
        for r in runs:
            tp = 2.0
            tv = r["T_PUSH"] + tp
            f = next(fr for ts, fr in video_frames(r["video"]) if ts >= tv)
            real_frame(r, f, tv, 1.0).save(base + f"_{r['cue']}.png")
        rd = imageio.get_reader(args.mujoco)
        sim_frame(Image.fromarray(rd.get_data(150)), r"Sim-to-sim $\cdot$ MuJoCo", "Same task as the real test",
                  "The robot's deployment code against MuJoCo physics", "Inset: simulated camera image", None).save(
            base + "_mujoco.png")
        clips = [Clip(p, c, t0 + 3.0) for (p, c, _), t0 in zip(TRAIN_CLIPS, TRAIN_START)]
        train_grid(2.0, [c.next() for c in clips]).save(base + "_train.png")
        sim = Clip(args.mujoco, 0, MJ_PUSH + 2.0).next()
        real = next(fr for ts, fr in video_frames(hr["video"]) if ts >= hr["T_PUSH"] + 2.0)
        sim_vs_real(sim, real, 2.0, hr).save(base + "_simreal.png")
        print("[PAPER] preview stills written")
        return

    silent = os.path.splitext(args.out)[0] + "_silent.mp4"
    wr = Writer(silent)
    say = Narration(args.narration, wr)
    say("intro", 0.6)
    wr.brand = False
    wr.add(intro, 1.0)
    say.hold_until_done(intro, 0.8)
    wr.brand = True
    last = intro
    for key, fn in SCENES:  # each scene lasts its narration cue
        D = dur.get(key, 10.0) + 1.2
        first = scene(fn, 0.0, D, hr, frames, photo, isaac, robot)
        wr.fade(last, first, 0.5)
        say(key, 0.2)
        for i in range(round(D * FPS)):
            last = scene(fn, i / FPS, D, hr, frames, photo, isaac, robot)
            wr.add(last)

    # 1. Isaac Lab
    sec = section_card("01", "Training in simulation", r"Isaac Lab $\cdot$ thousands of robots in parallel $\cdot$ boxes of many sizes and masses")
    wr.fade(last, sec)
    wr.add(sec, 2.0)
    clips = [Clip(p, c, t0) for (p, c, _), t0 in zip(TRAIN_CLIPS, TRAIN_START)]
    D = dur.get("train", 10.0) + 1.5
    say("train", 0.3)
    for i in range(round(D * FPS)):
        fr = train_grid(i / FPS, [c.next() for c in clips])
        if i == 0:
            wr.fade(sec, fr, 0.5)
        wr.add(fr)
        last = fr
    if os.path.exists(args.isaac_eps):
        say("isaac", 0.3)
        meta = json.load(open(os.path.splitext(args.isaac_eps)[0] + ".json"))
        eps = meta["episodes"]
        rd = imageio.get_reader(args.isaac_eps)
        acc, said_end = 0.0, False
        keep = [eps[j] for j in ISAAC_EPS if j < len(eps)]
        for i, f in enumerate(rd):
            ep = next((e for e in keep if e["start"] <= i < e["end"]), None)
            if ep is None:
                if i >= max(e["end"] for e in keep):
                    break
                continue
            if ep is keep[-1] and i == ep["start"]:
                say("isaac_big", 0.0)
            sx, sy, sz = ep["box"]
            top = rf"Box ${100 * sx:.0f}\times{100 * sy:.0f}\times{100 * sz:.0f}$ cm, ${ep['mass']:.1f}$ kg"
            bottom = None
            if ep["t_goal"] is not None and i >= ep["end"] - 2 * meta["fps"]:
                bottom = rf"At the goal in ${ep['t_goal']:.1f}$ s (within $10$ cm and $8^\circ$), then backs off"
            # "backs off" is said when an episode reaches its goal after the first cue is over
            if not said_end and ep is keep[-1] and ep["t_goal"] is not None and wr.n / FPS > say.busy and \
                    i >= ep["start"] + ep["t_goal"] * meta["fps"] - 3:
                say("isaac_end", 0.0)
                said_end = True
            last = sim_frame(Image.fromarray(f), r"Simulation $\cdot$ Isaac Lab", "Push policy 3n, the one running on the robot",
                             "The goal has a position and a heading; the box is seen through the simulated camera", top, bottom,
                             rf"${ISAAC_SPEED:g}\times$")
            acc += FPS / meta["fps"] / ISAAC_SPEED
            wr.add(last, frames=int(acc))
            acc -= int(acc)
        say.hold_until_done(last, 0.5)
    # 2. MuJoCo
    sec2 = section_card("02", "Sim-to-sim check", r"MuJoCo $\cdot$ rendered camera images and the real AprilTag detector")
    wr.fade(last, sec2)
    say("mujoco", 0.5)
    wr.add(sec2, 2.5)
    said_mid = False
    for ts, f, sp in resample(args.mujoco, [(5.0, 18.0, 1.0)]):
        if not said_mid and ts >= MJ_PUSH:
            say("mujoco_mid", 0.0)
            said_mid = True
        last = sim_frame(f, r"Sim-to-sim $\cdot$ MuJoCo", r"Same task as the real test: box $23\times23\times9$ cm, goal $2$ m ahead",
                         r"The robot's deployment code (ONNX policies, $50$ Hz control loop) against MuJoCo physics",
                         "Top left: rendered camera image with the AprilTag detections", None)
        wr.add(last)
    say.hold_until_done(last, 0.3)
    # 3. real
    sec3 = section_card("03", "Real robot", r"Unitree Go2 EDU $\cdot$ policies on the onboard Jetson $\cdot$ no fine-tuning")
    wr.fade(last, sec3)
    say("real", 0.3)
    wr.add(sec3, 2.5)
    say.hold_until_done(sec3, -0.5)
    D = dur.get("goal", 12.0) + 1.2
    first = goal_scene(0.0, D)
    wr.fade(sec3, first, 0.5)
    say("goal", 0.2)
    for i in range(round(D * FPS)):
        last = goal_scene(i / FPS, D)
        wr.add(last)
    for r in runs:
        first, said_mid = True, False
        for ts, f, sp in resample(r["video"], run_schedule(r)):
            fr = real_frame(r, f, ts, sp)
            if first:
                wr.fade(last, fr, 0.4)
                say(r["cue"], 0.2)
                first = False
            if not said_mid and ts - r["T_PUSH"] > 1.5:
                say(r["cue"] + "_mid", 0.0)
                said_mid = True
            wr.add(fr)
            last = fr
        wr.add(last, 0.5)
        say.hold_until_done(last, 0.3)
    # sim and real side by side, after the real trials (they come first)
    simc = Clip(args.mujoco, 0, MJ_PUSH - 1.0)
    L = max(10.0, dur.get("simreal", 8.0) + 1.5)
    reals = [(ts, f) for ts, f in video_frames(hr["video"]) if hr["T_PUSH"] - 1.2 <= ts <= hr["T_PUSH"] + L]
    first = True
    for i in range(round(L * FPS)):
        tp = -1.0 + i / FPS
        rf_ = min(reals, key=lambda x: abs(x[0] - (hr["T_PUSH"] + tp)))[1]
        fr = sim_vs_real(simc.next(), rf_, tp, hr)
        if first:
            wr.fade(last, fr, 0.5)
            say("simreal", 0.2)
            first = False
        wr.add(fr)
        last = fr
    say.hold_until_done(last, 0.3)
    res = results_card(TABLE)
    wr.fade(last, res)
    say("results", 0.5)
    wr.add(res, 9.0)
    say.hold_until_done(res, 1.5)
    end = end_card()
    wr.fade(res, end)
    wr.brand = False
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
