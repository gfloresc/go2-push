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
parser.add_argument("--short", action="store_true", help="Condensed cut (about 2 min) with its own s_* narration cues.")
args = parser.parse_args()

W, H, FPS = 1920, 1080, 30
BG, INK, INK2, INK3, RULE, GRID = (255, 255, 255), (17, 17, 17), (80, 80, 80), (150, 150, 150), (214, 214, 214), (236, 236, 236)
ACC, ACC_L, ACC_BG = (0, 82, 155), (150, 180, 214), (238, 244, 251)  # robot / accent
RULE_V = (205, 205, 205)  # gray rule between logos
# pastel blocks (fill, border), as on a clean diagram slide: blue, green, yellow, lavender, gray
BLOCKS = {"blue": ((233, 243, 254), (180, 210, 244)), "green": ((231, 247, 237), (170, 222, 188)),
          "yellow": ((255, 249, 224), (240, 222, 150)), "lilac": ((242, 241, 254), (204, 200, 242)),
          "gray": ((246, 246, 246), (215, 215, 215))}


def block(d, box, kind="blue", a=1.0, r=14):
    """Rounded pastel block; a fades it in from the white background."""
    f, e = BLOCKS[kind]
    d.rounded_rectangle(box, radius=r, fill=mix(f, a), outline=mix(e, a), width=2)
GOAL_C = (0, 122, 94)  # goal
NEG = (150, 40, 40)  # penalties
BOX_E, BOX_F, BOX_D = (40, 40, 40), (200, 200, 200), (238, 238, 238)  # box edge, fill when seen, fill when estimated
MX = 96  # left/right margin
# Text in Inter (static instances of Google Fonts' Inter[opsz,wght].ttf, OFL, in videos/paper/fonts); formulas in
# Computer Modern, as LaTeX sets them. Math that is only a number ($960$, $8/10$, $23\times23$) is set as Inter text.
from matplotlib import font_manager as _fm  # noqa: E402

FONT_DIR = "videos/paper/fonts"
_INTER = {}
for _w in ("Regular", "Medium", "SemiBold"):
    _fm.fontManager.addfont(os.path.join(FONT_DIR, f"Inter-{_w}.ttf"))
    _INTER[_w] = _fm.FontProperties(fname=os.path.join(FONT_DIR, f"Inter-{_w}.ttf"), math_fontfamily="cm")
matplotlib.rcParams.update({"mathtext.fontset": "cm"})
_NUM_MATH = re.compile(r"^[\d\s.,/%+\-:()]*$")
_NUM_SUB = [(r"\times", "×"), (r"\cdot", "·"), (r"\%", "%"), (r"^\circ", "°"), (r"^{\circ}", "°"), (r"\ ", " "),
            (r"\,", " "), (r"\;", " "), ("{", ""), ("}", ""), ("-", "−")]


def plain_numbers(s):
    """$...$ pieces that are only numbers and units become plain text (Inter digits); real formulas stay math."""
    parts = s.split("$")
    for i in range(1, len(parts), 2):
        q = parts[i]
        for a, b in _NUM_SUB:
            q = q.replace(a, b)
        if _NUM_MATH.match(q.replace("×", "").replace("·", "").replace("°", "").replace("−", "")):
            parts[i] = "\x00" + re.sub(r"(?<=\d)×(?=\d)", " × ", q) + "\x00"
    return "".join(p if i % 2 == 0 else "$" + p + "$" for i, p in enumerate(parts)).replace("$\x00", "").replace("\x00$", "")


def lm_font(px, bold=False):
    return _INTER["Medium" if bold else "Regular"]


_ACCENTS = {}  # Latin Modern has the accented letters

# ----------------------------------------------------------------------------------------------- text (Computer Modern)
@functools.lru_cache(maxsize=16384)
def tex(s, px, color=INK, bold=False):
    """Text with $math$ in Computer Modern, px = em size in pixels. RGBA image of fixed height 2.1 px with the
    baseline at 1.35 px from the top (room for brackets and sums), so pieces of one line share a baseline whatever their accents or descenders."""
    for k, v in _ACCENTS.items():
        s = s.replace(k, v)
    s = plain_numbers(s)
    hp, base = math.ceil(2.1 * px), 1.35 * px
    fig = Figure(figsize=(1, hp / 100), dpi=100, facecolor="none")
    t = fig.text(0, 0, s, fontproperties=lm_font(px, bold), fontsize=px * 0.68, color=tuple(c / 255 for c in color),
                 va="baseline")
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    cv = FigureCanvasAgg(fig)
    wpx = math.ceil(t.get_window_extent(cv.get_renderer()).width) + 6
    fig.set_size_inches(wpx / 100, hp / 100)
    t.set_position((2 / wpx, 1 - base / hp))
    cv.draw()
    return Image.fromarray(np.asarray(cv.buffer_rgba()).copy())


def put(im, xy, s, px, color=INK, bold=False, align="left", alpha=1.0, cap=True):
    """Paste text at xy (top-left; align centre/right moves x); returns its width.
    cap: start with a capital letter (False for the second line of a wrapped sentence)."""
    if alpha <= 0:
        return 0
    if cap and s[:1].islower():
        s = s[0].upper() + s[1:]
    if os.environ.get("PUT_LOG"):
        with open(os.environ["PUT_LOG"], "a") as f:
            f.write(s + "\n")
    t = tex(s, px, color, bold)
    x, y = xy
    y -= 0.5 * px  # top of the image is 0.5 em above the cap height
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


HEADER_STYLE = "F"  # "caps" brings back the v21 header
SECTION_NUM = {"Introduction": "1", "Experimental setup": "2", "How it works": "3", "Training": "4",
               "Real robot": "5", "Simulation and reality": "6", "Simulation to reality": "6"}


def header(im, kicker, title, sub=None):
    d = ImageDraw.Draw(im)
    if args.short:  # the short cut skips step 4, so no "k of 4"
        kicker = re.sub(r" \$\\cdot\$ \d of 4", "", kicker)
    if HEADER_STYLE == "caps":  # v21 header: upper-case kicker above the title
        put(im, (MX, 44), upper(kicker), 27, ACC, True)
        put(im, (MX, 92), title, 46, INK, True)
        if sub:
            put(im, (MX, 152), sub, 27, INK2)
        return
    # "F": large light section number at left, sentence-case kicker, title, light subtitle
    num = SECTION_NUM.get(kicker.split(" $")[0].strip(), "")
    if num:
        put(im, (MX, 34), num, 120, (205, 222, 240), True)
    x = MX + 110
    put(im, (x, 42), kicker, 24, ACC)
    put(im, (x, 80), title, 48, INK, True)
    if sub:
        put(im, (x, 148), sub, 22, (120, 120, 120))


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
V9 = "videos_raw/paper_sel/WhatsApp Video 2026-12-09 at "
MORE = [  # section 04: harder real tests, push policy 3r, goals picked on the room map (2026-12-09)
    dict(video=V9 + "5.50.43 PM.mp4", log="logs/real/R_3r_mapa33/run1", T_PUSH=2.9, cue="more_side", speed=1.0,
         kicker=r"Real robot $\cdot$ goal to the side", title="Goal 39° to the right, picked on the room map",
         sub=r"Box $23\times23\times9$ cm, $3.4$ kg $\cdot$ push policy 3r, retrained in simulation only $\cdot$ untethered"),
    dict(video=V9 + "6.07.08 PM.mp4", log="logs/real/R_3r_mapa33/run4", T_PUSH=12.2, cue="more_left", speed=1.5,
         kicker=r"Real robot $\cdot$ another start", title="From the other side of the room, goal to the left",
         sub=r"The robot finds itself on the LiDAR map, so the start pose is free $\cdot$ untethered"),
    dict(video=V9 + "6.45.39 PM.mp4", log="logs/real/R_3r_fuera/run2", T_PUSH=6.4, cue="more_oov", speed=1.5,
         kicker=r"Real robot $\cdot$ box out of view", title="The box starts out of sight, to the robot's left",
         sub=r"Only a rough hint of where it is ($0.9$ m to the left), as in training $\cdot$ untethered"),
    dict(video=V9 + "7.15.11 PM.mp4", log="logs/real/R_3r_grande/run6", T_PUSH=11.9, cue="more_big", speed=1.0,
         box_size=(0.52, 0.31), kicker=r"Real robot $\cdot$ a bigger box", title="A box twice as long, same policy",
         sub=r"Box $52\times31\times21$ cm, about $2$ kg $\cdot$ tags printed on one letter sheet $\cdot$ untethered"),
    dict(video=V9 + "7.31.18 PM.mp4", log="logs/real/R_3r_grande2/run3", T_PUSH=2.3, cue="more_basket", speed=1.0,
         box_size=(0.52, 0.31), no_goal_px=True, kicker=r"Real robot $\cdot$ a household object",
         title="A wicker basket, with the tag sheet on top",
         sub=r"Its real size was never given (the robot assumed the $52$ cm box) $\cdot$ goal not drawn in this video"),
]
HARDER = [  # (condition, trials, success, note): real 3r trials of 2026-12-09 (the 0.4 kg box, 0/2, is left for the paper)
    ("Goals to the side, 10° to 39°", "$10$", "$8/10$", "goals picked on a LiDAR map of the room"),
    ("Box out of view at the start", "$2$", "$2/2$", "turns, finds it in about 1 s"),
    (r"Bigger box, $52\times31\times21$ cm", "$3$", "$3/3$", "same policy, nothing retuned"),
    ("Wicker basket, size not given", "$3$", "$2/3$", "its size is never told to the robot"),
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
    r["goal"] = np.asarray(p["goal"][-1], float) if "goal" in p else np.array([GOAL[0], GOAL[1], 0.0])
    r.setdefault("box_size", (BOX_SIZE, BOX_SIZE))
    r["dist"] = np.linalg.norm(r["box"][:, :2] - r["goal"][:2], axis=1)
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
    if os.path.exists(gf) and not r.get("no_goal_px"):
        gt = os.path.splitext(r["video"])[0] + ".goal_trk.json"  # steadier: fused with the floor motion
        r["goal_px"] = json.load(open(gt if os.path.exists(gt) else gf))["frames"]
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
            return "Box out of view: steps back to find it again", ACC
        return "Pushing (policy in control)", INK
    if tp < rel["LIE"]:
        return "Goal reached: backs off", GOAL_C
    return "Lying down", INK2


def panel_title(im, x, y, txt):
    put(im, (x, y), upper(txt), 19, INK2, True)


# ----------------------------------------------------------------------------------------------- MATLAB-style plots
# matplotlib axes made to look like MATLAB figures: full box, ticks inside on all four sides, light grid, MATLAB blue.
M_BLUE, M_LBLUE, M_PURPLE, M_INK = "#0072BD", "#4DBEEE", "#7E2F8E", "#262626"
M_GOAL = "#%02X%02X%02X" % GOAL_C
M_INK_RGB = (38, 38, 38)
matplotlib.rcParams.update({"font.family": "Inter", "axes.unicode_minus": False, "legend.fancybox": False,
                            "legend.edgecolor": M_INK, "legend.framealpha": 0.92, "patch.linewidth": 0.8})


def mfig(w, h, left=58, bottom=50, right=12, top=10):
    """Figure of w x h pixels; margins in pixels around the axes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(w / 100, h / 100), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=left / w, bottom=bottom / h, right=1 - right / w, top=1 - top / h)
    return fig


def mstyle(ax, fs=13):
    for sp in ax.spines.values():
        sp.set_linewidth(0.9)
        sp.set_color(M_INK)
    ax.tick_params(direction="in", top=True, right=True, length=5, width=0.8, labelsize=fs, colors=M_INK, pad=5)
    ax.grid(True, color=M_INK, alpha=0.13, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_size(fs + 1)
    ax.yaxis.label.set_size(fs + 1)


def mimg(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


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
    """Top view, forward up: robot path (LiDAR), box estimate (AprilTag), goal pose (box outline with a tick on the
    side that must face forward). MATLAB-style axes in metres, legend inside."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon

    fig = mfig(w, h, left=56, bottom=50)
    ax = fig.add_subplot(111)
    mstyle(ax, 12)
    gx_, gy_, gyaw_ = r["goal"]
    x_lo, x_hi = -0.35, max(2.65, gx_ + 0.45)
    aw, ah = w - 56 - 12, h - 50 - 10
    half = (x_hi - x_lo) * aw / ah / 2
    cy = float(np.clip(gy_ / 2, -half + 0.4, half - 0.4)) if abs(gy_) > 0.3 else 0.0
    ax.set_xlim(cy + half, cy - half)  # left of the robot on the left
    ax.set_ylim(x_lo, x_hi)
    ax.set_xlabel(r"$y$ (m)", labelpad=2)
    ax.set_ylabel(r"$x$ (m)", labelpad=2)
    hx_, hy_ = r["box_size"][0] / 2, r["box_size"][1] / 2

    def rect(cx, c_y, yaw, a, b):
        c, sn = math.cos(yaw), math.sin(yaw)
        return [(c_y + sn * p + c * q, cx + c * p - sn * q) for p, q in ((a, b), (-a, b), (-a, -b), (a, -b))]

    ax.add_patch(Polygon(rect(gx_, gy_, gyaw_, hx_, hy_), closed=True, fill=False, ec=M_GOAL, lw=2.0, zorder=3))
    ax.plot([gy_ + math.sin(gyaw_) * hx_, gy_ + math.sin(gyaw_) * (hx_ + 0.08)],
            [gx_ + math.cos(gyaw_) * hx_, gx_ + math.cos(gyaw_) * (hx_ + 0.08)], color=M_GOAL, lw=2.0, zorder=3)
    (x, y, yaw), (bx, by, byaw), stale, est = pose_at(r, tp)
    i = state_at(r, tp)
    if tp >= 0:
        xs = list(r["xy"][:i + 1, 0]) + ([] if stale or est else [x])
        ys = list(r["xy"][:i + 1, 1]) + ([] if stale or est else [y])
        ax.plot(ys, xs, color=M_BLUE, lw=2.0, zorder=4, solid_capstyle="round")
        if est:
            m = r["post_t"] <= tp
            ax.plot(r["post_xy"][m, 1], r["post_xy"][m, 0], color=M_BLUE, lw=1.6, ls=(0, (3, 2)), zorder=4)
    if box:
        seen_recent = tp >= 0 and bool(r["seen"][max(0, i - 2):i + 1].any()) and (not stale or tp >= r["t_succ"])
        ax.add_patch(Polygon(rect(bx, by, byaw, hx_, hy_), closed=True, fc="#C8C8C8" if seen_recent else "#EEEEEE",
                             ec=M_INK, lw=1.2, zorder=5))
    if robot:
        hollow = stale or est
        col = "#969696" if stale else M_BLUE
        ax.add_patch(Polygon(rect(x + math.cos(yaw) * -0.01, y + math.sin(yaw) * -0.01, yaw, 0.29, 0.12), closed=True,
                             fc="none" if hollow else M_LBLUE, ec=col, lw=1.4, zorder=6))
        c, sn = math.cos(yaw), math.sin(yaw)
        hx, hy = x + c * 0.28, y + sn * 0.28
        tri = [(hy + sn * a + c * b, hx + c * a - sn * b) for a, b in ((0.08, 0.0), (0.0, 0.07), (0.0, -0.07))]
        ax.add_patch(Polygon(tri, closed=True, fc=col, ec=col, lw=0.8, zorder=6))
        note = "Pose not logged while backing off" if stale else ("After the goal: pose from the commands" if est else None)
        if note:
            ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=10.5, color="#646464",
                    bbox=dict(fc="white", ec="none", pad=1.5), zorder=8)
    hs = [Line2D([], [], color=M_BLUE, lw=2.0, label="Robot path (LiDAR)")]
    if box:
        hs.append(Patch(fc="#C8C8C8", ec=M_INK, lw=1.0, label="Box (AprilTag)"))
        hs.append(Patch(fc="#EEEEEE", ec=M_INK, lw=1.0, label="Box (estimated)"))
    hs.append(Patch(fc="none", ec=M_GOAL, lw=1.8, label=rf"Goal (within ${100 * POS_TOL:.0f}$ cm)"))
    ax.legend(handles=hs, loc="lower right" if gy_ > 0.3 else "lower left", fontsize=10, handlelength=1.4,
              borderpad=0.4, labelspacing=0.3, handletextpad=0.5, borderaxespad=0.4).set_zorder(9)
    return mimg(fig)


def dist_plot(r, tp, w, h):
    """Box-goal distance against time, MATLAB-style."""
    fig = mfig(w, h, left=56, bottom=46, top=8)
    ax = fig.add_subplot(111)
    mstyle(ax, 12)
    T = max(16.0, r["t_succ"] + 1.0)
    ax.set_xlim(0, T)
    ax.set_ylim(0, 2.2)
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("Time (s)", labelpad=1)
    ax.set_ylabel("Dist. (m)", labelpad=2)
    ax.axhline(POS_TOL, color=M_GOAL, lw=1.4, ls=(0, (4, 2)))
    if tp > 0:
        m = r["t"] <= tp
        tt, dd = list(r["t"][m]), list(r["dist"][m])
        if tp < r["t"][-1] and len(tt):  # reach the current time smoothly
            tt.append(tp), dd.append(float(np.interp(tp, r["t"], r["dist"])))
        ax.plot(tt, dd, color=M_BLUE, lw=2.0)
        ax.axvline(min(tp, T), color="#969696", lw=0.9)
    return mimg(fig)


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
    sub = r["sub"] if "sub" in r else rf"Box $23\times23\times9$ cm $\cdot$ goal $2.0$ m ahead of the start pose $\cdot$ {r['note']}"
    header(im, r["kicker"], r.get("title", "The Go2 pushes a cardboard box 2 m with its head"), sub)
    RX = 1400
    RW = W - MX - RX  # right column
    vid, (vx, vy) = fit(src, (MX, 200, RX - 40 - MX, 760), sharpen=True)
    vy = 200
    im.paste(vid, (vx, vy))
    txt, col = phase(r, tp)
    if tp >= r["t_succ"]:
        lk = r["looks"]
        extra = "" if not lk else rf" $\cdot$ ${lk}$ look-back"
        txt = rf"Success in ${r['t_succ']:.1f}$ s $\cdot$ estimated final error ${r['e_est']:.1f}$ cm{extra}"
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
    dh = 150  # distance plot
    th = bottom - (y + 28) - (26 + dh) - 22  # top view fills the rest
    panel_title(im, RX, y, "Top view from the robot logs")
    im.paste(topview(r, tp, RW, th), (RX, y + 28))
    y += 28 + th + 22
    panel_title(im, RX, y, "Box to goal distance")
    im.paste(dist_plot(r, tp, RW, bottom - (y + 26)), (RX, y + 26))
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
    if args.short:
        speed = min(speed, 1.5)  # short cut: real-looking pace, at most 1.5x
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


JOINT_C = (M_BLUE, M_LBLUE, M_PURPLE)  # hip, thigh, calf


def command_plot(r, tnow, w, h):
    """v_x and omega_z commands of the push, the part so far in blue over the whole trace in grey."""
    fig = mfig(w, h, left=74, bottom=50, top=10)
    T = r["t_succ"]
    axs = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0.12)
    for ax, k, lab, lim in zip(axs, (0, 2), (r"$v_x$ (m/s)", r"$\omega_z$ (rad/s)"), (0.8, 1.0)):
        mstyle(ax, 12)
        t, v = r["t"], r["cmd"][:, k]
        ax.step(t, v, where="post", color="#C8C8C8", lw=1.4)
        m = t <= tnow
        if m.any():
            ax.step(list(t[m]) + [tnow], list(v[m]) + [v[m][-1]], where="post", color=M_BLUE, lw=2.0)
            ax.plot([tnow], [v[m][-1]], "o", color=M_BLUE, ms=5)
        ax.set_ylim(-lim if k else -0.2, lim)
        ax.set_xlim(0, T)
        ax.set_ylabel(lab, labelpad=3)
    axs[1].set_xlabel("Time (s)", labelpad=1)
    return mimg(fig)


def joint_plot(r, tnow, w, h):
    """The 12 joint targets of the locomotion policy, as deviation from their mean over the push."""
    from matplotlib.patches import Patch

    fig = mfig(w, h, left=74, bottom=50, top=10)
    ax = fig.add_subplot(111)
    mstyle(ax, 12)
    j = int(np.clip(np.searchsorted(r["ctl_t"], tnow), 0, len(r["ctl_t"]) - 1))
    m = (r["ctl_t"] >= 0) & (r["ctl_t"] <= r["t_succ"])
    dq = r["q_des"][j] - r["q_des"][m].mean(0)
    xs = [q + q // 3 * 0.6 for q in range(12)]
    ax.bar(xs, np.clip(dq, -0.6, 0.6), width=0.8, color=[JOINT_C[q % 3] for q in range(12)], edgecolor=M_INK, lw=0.6)
    ax.axhline(0, color=M_INK, lw=0.8)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlim(-0.8, xs[-1] + 0.8)
    ax.set_xticks([xs[3 * k + 1] for k in range(4)], ["FR", "FL", "RR", "RL"])
    ax.set_ylabel(r"$q^\star - \bar{q}$ (rad)", labelpad=3)
    ax.set_xlabel("Leg", labelpad=1)
    ax.legend(handles=[Patch(fc=c, ec=M_INK, lw=0.6, label=n) for c, n in zip(JOINT_C, ("Hip", "Thigh", "Calf"))],
              loc="upper right", ncol=3, fontsize=10, handlelength=1.0, columnspacing=0.8, borderpad=0.35,
              handletextpad=0.4)
    return mimg(fig)


@functools.lru_cache(maxsize=1)
def mj_run():
    """The MuJoCo push (same deployment code): its push log, its 50 Hz joint targets and the video around it."""
    base = os.path.splitext(args.mujoco)[0]
    p, n = np.load(base + ".push.npz"), np.load(base + ".npz")
    r = dict(t=p["t"], cmd=p["cmd"], ctl_t=n["t"] - p["wall"][0], q_des=n["q_des"], t_succ=float(p["t"][-1]) + 0.1)
    rd = imageio.get_reader(args.mujoco)
    fps = rd.get_meta_data()["fps"]
    frames = []
    for k, f in enumerate(rd):
        ts = k / fps
        if ts > MJ_PUSH + r["t_succ"] + 0.3:
            break
        if ts >= MJ_PUSH - 0.3:
            frames.append((ts - MJ_PUSH, Image.fromarray(f).crop((440, 272, 1080, 720))))  # robot, box and goal; no inset
    return r, frames


def how_policies(s, D):
    r, frames = mj_run()
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, r"How it works $\cdot$ 3 of 4", "Two learned policies: one decides where to go, the other walks")
    T = r["t_succ"]
    tp = ((s - 1.0) * 0.5) % T if s > 1.0 else 0.0  # the push replayed at half speed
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
        block(d, [x, by, x + w, by + bh], {"Measurements": "gray", "Push policy": "blue", "Locomotion policy": "green",
                                           "Motors": "lilac"}[title], a)
        put(im, (x + 22, by + 18), title, 32, INK, True, alpha=a)
        for jj, ln in enumerate(lines):
            put(im, (x + 22, by + 68 + 40 * jj), ln, 27, INK2, alpha=a)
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
    a = ease((s - 3.2) / 0.8)
    put(im, (MX + 410, 440), r"$\mathbf{c}_t = (v_x,\ v_y,\ \omega_z,\ h,\ \theta)$", 36, INK, alpha=a)
    put(im, (MX + 410, 490), "forward and sideways speed, turning rate, body height and pitch", 26, INK2, alpha=a)
    # live signals from the MuJoCo push, next to the simulated robot at the same instant
    a = ease((s - 4.2) / 0.8)
    if a > 0:
        py0, ph = 556, 372
        panel_title(im, MX, py0, r"Push policy output $\mathbf{c}_t$")
        paste_a(im, command_plot(r, tp, 560, ph), (MX, py0 + 30), a)
        panel_title(im, MX + 600, py0, r"Locomotion output $\mathbf{q}^\star$ ($12$ joints)")
        paste_a(im, joint_plot(r, tp, 560, ph), (MX + 600, py0 + 30), a)
        sx = MX + 1200
        panel_title(im, sx, py0, rf"MuJoCo at $t = {tp:.1f}\,\mathrm{{s}}$ ($0.5\times$ speed)")
        fr = min(frames, key=lambda f: abs(f[0] - tp))[1]
        sw = W - MX - sx
        th = fr.crop(_cover(fr.width, fr.height, sw, ph)).resize((sw, ph), Image.LANCZOS)
        paste_a(im, th, (sx, py0 + 30), a)
        d.rectangle([sx, py0 + 30, sx + sw - 1, py0 + 30 + ph - 1], outline=mix(M_INK_RGB, a))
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
        block(d, [MX, 860, W - MX, 940], "yellow", a)
        put(im, (W / 2, 875), r"Then both policies are frozen and copied to the robot: no tuning on the hardware", 32,
            INK, True, align="center", alpha=a)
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
    (r"$J(\theta) = \mathrm{E}\left[\sum \gamma^t\, r_t\right], \quad \theta \leftarrow \theta + \alpha\, \nabla_\theta J$",
     "PPO over thousands of randomized worlds; the critic also sees the true box pose"),
]
LOOP = [("Push policy", r"$\pi_\theta$"), ("Locomotion", r"$\pi_{\mathrm{loco}}$"), ("Motors", "PD"),
        ("Robot and box", "world"), ("Camera, LiDAR", "sensors")]
LOOP_EDGES = [r"$\mathbf{c}_t$", r"$\mathbf{q}^\star$", r"$\boldsymbol{\tau}$", "", r"$\mathbf{o}_t$"]
LOOP_FOR_ITEM = [0, 4, 4, 1, 0]  # block highlighted while each equation is new


ZOOM_CROP = (430, 130, 1000, 470)  # close-up photo (1020 x 768 units): LiDAR and camera on their mount
ZOOM_PTS = dict(cam=(764, 212), lidar=(652, 282))
NETS = [  # (name, layer sizes, input groups, output labels)
    (r"Push policy $\pi_\theta$", (83, 256, 256, 128, 5),
     ["box pose", "box in view", "goal pose", "body velocity", "gravity", "last commands"],
     [r"$v_x$", r"$v_y$", r"$\omega_z$", r"$h$", r"$\theta$"]),
    (r"Locomotion policy $\pi_{\mathrm{loco}}$", (47, 256, 256, 128, 12),
     ["body velocity", "gravity", r"command $\mathbf{c}_t$", "joint angles", "joint speeds", "last action"],
     [r"$\mathbf{q}^\star$, $12$ joints"]),
]


def net_diagram(s, w, h, net, hot, backward=False):
    """A multilayer perceptron, drawn at SS x: inputs on the left (grouped), hidden layers, outputs on the right.
    Hot: activity waves run through it (backward = gradients flowing back, for training)."""
    name, sizes, ins, outs = net
    S = SS
    im = Image.new("RGB", (w * S, h * S), BG)
    d = ImageDraw.Draw(im)
    shown = [len(ins), 8, 8, 6, len(outs) if len(outs) > 1 else 6]
    lx0, lx1 = 190, w - (90 if len(outs) > 1 else 170)
    xs = [lx0 + (lx1 - lx0) * k / (len(shown) - 1) for k in range(len(shown))]
    top, bot = 28, h - 44
    ys = [[top + (bot - top) * (q + 0.5) / n for q in range(n)] for n in shown]
    r_ = 11
    for k in range(len(shown) - 1):
        for ya in ys[k]:
            for yb in ys[k + 1]:
                d.line([(xs[k] * S, ya * S), (xs[k + 1] * S, yb * S)], fill=(222, 226, 232), width=S)
    for k, (x, col) in enumerate(zip(xs, ys)):
        for q, y in enumerate(col):
            if hot:
                ph = 2 * math.pi * (1.1 * s + (k if backward else -k) * 0.22) + 1.7 * q + 0.9 * k
                act = 0.5 + 0.5 * math.sin(ph)
            else:
                act = 0.0
            fill = mix(ACC, 0.15 + 0.85 * act) if hot else (246, 246, 246)
            d.ellipse([(x - r_) * S, (y - r_) * S, (x + r_) * S, (y + r_) * S], fill=fill, outline=ACC if hot else INK3,
                      width=2 * S)
    im = im.resize((w, h), Image.LANCZOS)
    for q, y in enumerate(ys[0]):
        put(im, (xs[0] - r_ - 12, y - 13), ins[q], 22, INK2, align="right")
    if len(outs) > 1:
        for q, y in enumerate(ys[-1]):
            put(im, (xs[-1] + r_ + 12, y - 15), outs[q], 26, INK)
    else:
        put(im, (xs[-1] + r_ + 14, (top + bot) / 2 - 15), outs[0], 26, INK)
    for k in range(1, len(sizes) - 1):
        put(im, (xs[k], bot + 6), f"${sizes[k]}$", 21, INK3, align="center")
    put(im, (xs[0], bot + 6), f"${sizes[0]}$", 21, INK3, align="center")
    put(im, (xs[-1], bot + 6), f"${sizes[-1]}$", 21, INK3, align="center")
    return im


def theory_scene(s, D, zoom=None):
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, r"How it works $\cdot$ the model", "What each network sees, and what it does")
    n = len(THEORY)
    t_item = [D * (0.04 + 0.86 * k / n) for k in range(n)]
    y = 236
    cur = -1
    for k, (eq, txt) in enumerate(THEORY):
        a = ease((s - t_item[k]) / 0.6)
        if a > 0:
            cur = k
        on = k == cur
        put(im, (MX, y), eq, 36, mix(INK if on else INK2, a), alpha=a)
        put(im, (MX, y + 64), txt, 24, mix(INK2 if on else INK3, a), alpha=a)
        y += 146
    RX, RW = 1130, W - MX - 1130
    # sensors: close-up of the mount, camera and LiDAR called out (lit while the observation is explained)
    if zoom is not None:
        x0, y0, x1, y1 = ZOOM_CROP
        ph = zoom.crop((x0 * 2, y0 * 2, x1 * 2, y1 * 2))  # zoom is 2040 x 1536
        pw = 430
        ph = ph.resize((pw, round(ph.height * pw / ph.width)), Image.LANCZOS)
        px, py = RX + RW - pw, 214
        im.paste(ph, (px, py))
        sens = cur in (1, 2)
        k = pw / (x1 - x0)
        for key, lab, ly in (("cam", "Camera", py + 40), ("lidar", "LiDAR", py + 150)):
            p = (px + (ZOOM_PTS[key][0] - x0) * k, py + (ZOOM_PTS[key][1] - y0) * k)
            c = ACC if sens else INK3
            d.ellipse([p[0] - 11, p[1] - 11, p[0] + 11, p[1] + 11], outline=c, width=3)
            d.line([(p[0] - 12, p[1]), (RX + 150, ly + 16)], fill=c, width=2)
            put(im, (RX, ly), lab, 28, c, True)
        put(im, (RX, py + 202), "camera: box tags", 22, INK2)
        put(im, (RX, py + 232), "LiDAR: robot pose", 22, INK2)
        if cur == 2:
            put(im, (RX, py + 262), "box lost: memory", 22, ACC, True)
    # the network itself; it switches to the locomotion policy while that line is new, and runs backward for PPO
    net = NETS[1] if cur == 3 else NETS[0]
    hot = cur >= 0
    ny = 560
    d.line([(RX, ny - 22), (W - MX, ny - 22)], fill=RULE, width=1)
    put(im, (RX, ny - 6), net[0], 30, INK, True)
    if cur == 4:
        put(im, (W - MX, ny - 2), r"training: $\theta \leftarrow \theta + \alpha\,\nabla_\theta J$", 24, ACC, align="right")
    else:
        put(im, (W - MX, ny - 2), "fully connected, ELU", 22, INK3, align="right")
    im.paste(net_diagram(s, RW, 380, net, hot, backward=cur == 4), (RX, ny + 40))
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
SENSORS = [("cam", "Intel RealSense D435i", "Camera on the head: reads the box tags"),
           ("lidar", "Livox Mid-360", "3D LiDAR: room map and odometry"),
           ("jetson", "NVIDIA Jetson Orin NX", "Onboard computer: runs everything"),
           ("motor", r"$12$ motors and an IMU", "Joint angles, body orientation")]
THUMB_W, THUMB_H = 200, 112
THUMBS = {}  # sensor key -> picture next to its name (filled by robot_thumbs)


def jetson_drawing(w, h):
    """Schematic of the Jetson Orin NX module on its carrier: board, heatsink fins, connectors (an illustration)."""
    S = 4
    im = Image.new("RGB", (w * S, h * S), (246, 246, 246))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([10 * S, 14 * S, (w - 10) * S, (h - 12) * S], radius=6 * S, fill=(28, 62, 44))  # carrier
    d.rounded_rectangle([34 * S, 24 * S, (w - 50) * S, (h - 22) * S], radius=4 * S, fill=(52, 52, 56))  # module
    for k in range(9):  # heatsink fins
        x = (44 + k * ((w - 104) / 8)) * S
        d.line([(x, 30 * S), (x, (h - 28) * S)], fill=(150, 150, 156), width=3 * S)
    for k in range(3):  # ports on the carrier edge
        d.rectangle([(w - 42) * S, (26 + k * 22) * S, (w - 14) * S, (38 + k * 22) * S], fill=(190, 190, 196))
    return im.resize((w, h), Image.LANCZOS)


THUMB_DIR = "videos/paper/thumbs"  # representative photos from Wikimedia Commons (CC BY / BY-SA), see credits.json
THUMB_SRC = {"cam": ("realsense_d435.jpg", (230, 220, 800, 540)), "lidar": ("lidar_cloud.png", None),
             "jetson": ("jetson_orin_nx.jpg", (300, 150, 860, 465))}


def robot_thumbs(r):
    """Representative pictures: the camera, a LiDAR point cloud, the computer; the joint targets of a push."""
    def frame(img):
        return img.crop(_cover(img.width, img.height, THUMB_W, THUMB_H)).resize((THUMB_W, THUMB_H), Image.LANCZOS)
    for key, (f, box) in THUMB_SRC.items():
        img = Image.open(os.path.join(THUMB_DIR, f)).convert("RGB")
        THUMBS[key] = frame(img.crop(box) if box else img)
    if "q_des" in r:
        THUMBS["motor"] = frame(joint_plot(r, r["t_succ"] * 0.4, 2 * THUMB_W, 2 * THUMB_H).convert("RGB"))


def robot_scene(s, D, photo):
    im = canvas()
    header(im, "Experimental setup", "The Go2 EDU we used in every real experiment",
           "Unitree Go2 EDU, with sensors we mounted and software we wrote")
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
        y = 210 + 128 * j
        p = (px + ROBOT_PTS[key][0] * k, py + ROBOT_PTS[key][1] * k)
        q = (x - 16, y + THUMB_H / 2)
        c = mix(ACC, a)
        d.ellipse([p[0] - 8, p[1] - 8, p[0] + 8, p[1] + 8], outline=c, width=3)
        e = ease(a * 1.4)
        d.line([p, (p[0] + (q[0] - p[0]) * e, p[1] + (q[1] - p[1]) * e)], fill=c, width=2)
        tx = x
        if key in THUMBS:
            paste_a(im, THUMBS[key], (x, y), a)
            d.rounded_rectangle([x, y, x + THUMB_W - 1, y + THUMB_H - 1], radius=4, outline=mix(RULE_V, a), width=1)
            tx = x + THUMB_W + 22
        put(im, (tx, y + 22), name, 30, INK, True, alpha=a)
        put(im, (tx, y + 66), what, 24, INK2, alpha=a)
    a = ease((s - (D - 5.5)) / 0.8)
    if a > 0:
        block(d, [x - 10, 720, W - MX, 940], "blue", a)
        put(im, (x + 14, 742), "Nothing here is factory software", 32, INK, True, alpha=a)
        for j, ln in enumerate(["Perception, odometry, both policies and the joint",
                                r"control at $50$ Hz are our own code. Only the motor",
                                "drivers come from Unitree."]):
            put(im, (x + 14, 796 + 40 * j), ln, 28, INK, alpha=a, cap=j == 0)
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


TRAIN_TXT = [  # what is trained in each panel, shown while its narration cue plays
    r"Locomotion: random speed commands $(v_x, v_y, \omega_z)$; reward for tracking them without falling",
    r"Locomotion: body height $h$ and pitch $\theta$ on command, so the head reaches a low box",
    r"Pushing, locomotion frozen: random box size ($0.15$ to $0.60$ m), mass (up to $5$ kg), friction and start pose",
    r"Pushing: the goal also has a heading; the box must arrive in place and turned the right way",
]
TRAIN_CUES = ["train", "train1", "train2", "train3", "train4"]


def train_grid(s, frames, k=None, prev=None, a_k=1.0):
    """2 x 2 grid of training clips. k: panel being explained (bright, outlined; the others greyed out)."""
    im = canvas()
    sub = "First to walk on command, then to push" if k is None else TRAIN_TXT[k]
    header(im, r"Training $\cdot$ Isaac Lab", r"Thousands of robots learn at once, $2048$ in parallel")
    if k is None:
        put(im, (MX, 146), sub, 27, INK2)
    else:
        put(im, (MX, 146), sub, 27, ACC, True, alpha=a_k)
    d = ImageDraw.Draw(im)
    gw, gap = (W - 2 * MX - 24) // 2, 24
    gh = round(gw * 9 / 16)
    gh = min(gh, (H - 230 - 100 - gap) // 2 - 40)
    gw2 = round(gh * 16 / 9)
    x0 = (W - 2 * gw2 - gap) // 2
    for j, (fr, (_, _, lab)) in enumerate(zip(frames, TRAIN_CLIPS)):
        cx, cy = x0 + (j % 2) * (gw2 + gap), 196 + (j // 2) * (gh + 44 + gap)
        a = ease((s - 0.25 * j) / 0.5)
        th = fr.crop(_cover(fr.width, fr.height, gw2, gh)).resize((gw2, gh), Image.LANCZOS)
        if k is not None:  # dim = how far this panel is greyed out
            dim = 0.0 if j == k else (0.62 * a_k if (j == prev or prev is None) else 0.62)
            if dim > 0:
                th = Image.blend(th, Image.new("RGB", th.size, BG), dim)
        paste_a(im, th, (cx, cy), a)
        on = k is None or j == k
        if k is not None and j == k:
            d.rectangle([cx - 5, cy - 5, cx + gw2 + 4, cy + gh + 4], outline=mix(ACC, a_k), width=4)
        put(im, (cx, cy + gh + 10), lab, 26, INK if (k is not None and j == k) else (INK2 if on else INK3),
            k is not None and j == k, alpha=a)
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
           r"Left: MuJoCo running the robot's deployment code (inset: rendered camera with the tag detections) $\cdot$ right: the real Go2")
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
LOGO_ORDER = ("tamiu", "raptor", "itch")  # TAMIU left, RAPTOR Lab in the middle, IT Chihuahua right


@functools.lru_cache(maxsize=1)
def corner_logos(h=70, gap=60):
    """Logo strip shown at the bottom centre of every frame, logos split by thin gray rules."""
    lgs = [lg for lg in (logo(n) for n in LOGO_ORDER) if lg is not None]
    lgs = [lg.resize((round(lg.width * h / lg.height), h), Image.LANCZOS) for lg in lgs]
    strip = Image.new("RGBA", (sum(lg.width for lg in lgs) + (2 * gap + 2) * (len(lgs) - 1), h), (255, 255, 255, 0))
    d = ImageDraw.Draw(strip)
    x = 0
    for k, lg in enumerate(lgs):
        strip.paste(lg, (x, 0), lg)
        x += lg.width
        if k < len(lgs) - 1:
            d.line([(x + gap, h * 0.15), (x + gap, h * 0.85)], fill=RULE_V + (255,), width=2)
            x += 2 * gap + 2
    return strip


def brand(im):
    s = corner_logos()
    im = im.copy()
    im.paste(s, ((W - s.width) // 2, H - 10 - s.height), s)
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
    vid, (vx, vy) = fit(src, (MX, 200, W - 2 * MX, 700))  # caption clear of the logo strip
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
           r"Push policy 3n $\cdot$ box $23\times23\times9$ cm $\cdot$ nothing retuned between rows")
    cols = [MX, 820, 1110, 1380]
    y0, rh = 250, 128
    for x, t in zip(cols, ("Where", "Trials", "Success", "Final error")):
        put(im, (x, y0), t.upper(), 24, INK3)
    d.line([(MX, y0 + 44), (W - MX, y0 + 44)], fill=INK, width=2)
    for k, (where, how, n, succ, err, note) in enumerate(SIM2REAL):
        y = y0 + 64 + k * rh
        if where == "Real Go2":
            block(d, [MX - 16, y - 14, W - MX + 16, y + rh - 22], "blue", r=12)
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


def harder_card():
    """Every harder real trial (section 04), failures included."""
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, r"Real robot $\cdot$ harder trials", "Harder tests on the real robot",
           r"Push policy 3r, trained in simulation only $\cdot$ one checkpoint for every trial $\cdot$ nothing retuned")
    cols = [MX, 980, 1180]
    y0, rh = 250, 118
    for x, t in zip(cols, ("Test", "Trials", "Success")):
        put(im, (x, y0), t.upper(), 24, INK3)
    d.line([(MX, y0 + 44), (W - MX, y0 + 44)], fill=INK, width=2)
    for k, (cond, n, succ, note) in enumerate(HARDER):
        y = y0 + 64 + k * rh
        fail = succ.startswith("$0/")
        put(im, (cols[0], y), cond, 38, INK, True)
        if args.short:  # finished-paper cut: no "what comes next"
            note = note.replace(": needs retraining", "")
        put(im, (cols[0], y + 50), note, 26, INK2)
        put(im, (cols[1], y + 4), n, 38, INK)
        put(im, (cols[2], y + 4), succ, 38, ACC if not fail else INK2, True)
        if k < len(HARDER) - 1:
            d.line([(MX, y + rh - 26), (W - MX, y + rh - 26)], fill=RULE, width=1)
    put(im, (MX, y0 + 64 + len(HARDER) * rh - 6), r"Success: box within $10$ cm of the goal position (heading not scored), confirmed by three consecutive "
        r"onboard tag readings $\cdot$ no external ground truth", 24, INK3)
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


LOGO_NAMES = {"tamiu": ["Texas A&M International", "University"], "raptor": ["RAPTOR Lab"],
              "itch": ["Tecnológico Nacional de México", "IT Chihuahua"]}


def logo_row(im, x, y, h=96, names=False):
    """Logos left to right; names=True writes each institution's name centred under its logo (cover only)."""
    for name, txt in zip(LOGO_ORDER, ("TAMIU", "RAPTOR Lab", "IT Chihuahua")):
        lg = logo(name)
        if lg is not None:
            lg = lg.resize((round(lg.width * h / lg.height), h), Image.LANCZOS)
            gap = 72
            if names:
                lw = max(width(t, 22) for t in LOGO_NAMES[name])
                cx = x + max(lg.width, lw) / 2
                im.paste(lg, (round(cx - lg.width / 2), y), lg)
                for j, t in enumerate(LOGO_NAMES[name]):
                    put(im, (cx, y + h + 26 + 30 * j), t, 22, INK2, align="center")
                x += max(lg.width, lw) + 28
                if name != LOGO_ORDER[-1]:
                    ImageDraw.Draw(im).line([(x, y + h * 0.1), (x, y + h * 0.9)], fill=RULE_V, width=2)
                x += 28
                continue
            im.paste(lg, (x, y), lg)
            x += lg.width + gap // 2
            if name != LOGO_ORDER[-1]:
                ImageDraw.Draw(im).line([(x, y + h * 0.1), (x, y + h * 0.9)], fill=RULE_V, width=2)
            x += gap // 2
        else:
            x += put(im, (x, y + h / 2 - 24), txt, 40, INK, True) + 72


TITLE = "HeadPush"
SUBTITLE = "Sim-to-Real Reinforcement Learning for Animal-Inspired Quadruped Manipulation"
COVER_BG = "videos/paper/cover_bg.jpg"  # real push with the bigger box; wall outlets removed by inpainting


def cover_card():
    """Full-bleed real push, navy gradient from the left, white type, logos with names on a white pill."""
    W_, H_ = W, H
    bg = Image.open(COVER_BG).convert("RGB")
    r = max(W_ / bg.width, H_ / bg.height) * 1.25
    bg = bg.resize((round(bg.width * r), round(bg.height * r)), Image.LANCZOS)
    x0 = int(min(max(bg.width * 0.40 - W_ / 2, 0), bg.width - W_))
    y0 = int(min(max(bg.height * 0.55 - H_ / 2, 0), bg.height - H_))
    im = bg.crop((x0, y0, x0 + W_, y0 + H_))
    a = np.clip(0.93 - 0.93 * np.linspace(0, 1, W_) / 0.72, 0, 1)
    mask = Image.fromarray((np.tile(a, (H_, 1)) * 255).astype(np.uint8))
    im = Image.composite(Image.new("RGB", (W_, H_), (11, 31, 58)), im, mask)
    x, white = 110, (255, 255, 255)
    put(im, (x, 210), TITLE, 120, white, True)
    put(im, (x, 360), "Sim-to-Real Reinforcement Learning for", 50, (215, 226, 242))
    put(im, (x, 422), "Animal-Inspired Quadruped Manipulation", 50, (215, 226, 242))
    put(im, (x, 512), "Box pushing with the head, from simulation to reality", 30, (170, 190, 215))
    for i, (n, sup) in enumerate(AUTHORS):
        x += put(im, (x, 610), n, 34, white) + (60 if i < len(AUTHORS) - 1 else 0)
    tmp = Image.new("RGB", (1400, 300), white)
    logo_row(tmp, 10, 10, h=110, names=True)
    bb = Image.eval(tmp.convert("L"), lambda v: 255 - v).getbbox()
    tmp = tmp.crop(bb)
    pad = 26
    ImageDraw.Draw(im).rounded_rectangle([110, 700, 110 + tmp.width + 2 * pad, 700 + tmp.height + 2 * pad], radius=18, fill=white)
    im.paste(tmp, (110 + pad, 700 + pad))
    return im


def cover_crop(img, w, h, c=None, zoom=1.0):
    """Crop img to w x h (cover fit), centred on c (pixels of img) when given."""
    r = max(w / img.width, h / img.height) * zoom
    im = img.resize((round(img.width * r), round(img.height * r)), Image.LANCZOS)
    cx, cy = (c[0] * r, c[1] * r) if c else (im.width / 2, im.height / 2)
    x = int(min(max(cx - w / 2, 0), im.width - w))
    y = int(min(max(cy - h / 2, 0), im.height - h))
    return im.crop((x, y, x + w, y + h))


PROBLEM = [  # (block colour, heading, lines): the opening slide, problem -> approach -> uses
    ("yellow", "The problem", ["An arm adds weight, cost and power.", "",
                               "Pushing with the head is hard: the box", "slides, spins and leaves the camera",
                               "view at contact."]),
    ("blue", "Our approach", ["A push policy picks the body motion;", "a walking policy moves the legs.", "",
                              "Trained only in simulation, it runs", "on the real Go2 with no tuning."]),
    ("green", "Where it helps", [("shelf", "Warehouses: moving boxes"), ("path", "Clearing obstacles from a path"),
                                 ("home", "Homes and service robots"), ("rescue", "Search and rescue: moving debris"),
                                 ("dog", "Low-cost robots with no arm")]),
]
INTRO_IMGS = {}  # "sim", "real": frames for the approach block (filled in main)


def _rgb(c):
    return tuple(v / 255 for v in c)


PROBLEM_BG = "videos/paper/problem_bg.jpg"  # real push with the side goal: the box at the head, already turned


@functools.lru_cache(maxsize=None)
def problem_fig(w, h):
    """A real frame at contact, annotated: the box slides and spins, and drops out of the camera's field of view."""
    from PIL import ImageFilter
    k = 3
    src = Image.open(PROBLEM_BG).convert("RGB")
    X0, Y0, X1 = 300, 236, 704  # crop in source pixels
    sc = w * k / (X1 - X0)
    Y1 = Y0 + h * k / sc
    im = src.crop((X0, Y0, X1, round(Y1))).resize((w * k, h * k), Image.LANCZOS).filter(
        ImageFilter.UnsharpMask(radius=2 * k, percent=60, threshold=2))
    P = lambda x, y: ((x - X0) * sc, (y - Y0) * sc)  # source pixel -> canvas
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    cam = P(480, 288)
    hd = math.atan2(0.30, 1.0)  # heading in the image
    L = 420 * k
    pts = [cam] + [(cam[0] + L * math.cos(hd - math.radians(t)), cam[1] + L * math.sin(hd - math.radians(t)))
                   for t in np.linspace(-6, 30, 20)]
    d.polygon(pts, fill=(77, 190, 238, 70))
    for t in (-6, 30):
        e = (cam[0] + L * math.cos(hd - math.radians(t)), cam[1] + L * math.sin(hd - math.radians(t)))
        for f in np.arange(0, 1, 0.06):  # dashed edge
            q0 = (cam[0] + (e[0] - cam[0]) * f, cam[1] + (e[1] - cam[1]) * f)
            q1 = (cam[0] + (e[0] - cam[0]) * (f + 0.035), cam[1] + (e[1] - cam[1]) * (f + 0.035))
            d.line([q0, q1], fill=ACC + (255,), width=2 * k)
    d.ellipse([cam[0] - 5 * k, cam[1] - 5 * k, cam[0] + 5 * k, cam[1] + 5 * k], fill=ACC + (255,))
    red = NEG + (255,)

    def arrow(p0, p1, wd=4 * k, hl=16 * k):
        d.line([p0, p1], fill=red, width=wd)
        ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        d.polygon([p1, (p1[0] - hl * math.cos(ang - 0.45), p1[1] - hl * math.sin(ang - 0.45)),
                   (p1[0] - hl * math.cos(ang + 0.45), p1[1] - hl * math.sin(ang + 0.45))], fill=red)
    c = P(538, 388)
    r = 62 * sc / 1.0
    arc = [(c[0] + r * math.cos(math.radians(t)), c[1] + r * 0.62 * math.sin(math.radians(t))) for t in np.linspace(-50, 60, 30)]
    d.line(arc, fill=red, width=4 * k, joint="curve")
    arrow(arc[-3], arc[-1])
    arrow(P(497, 410), P(462, 432))
    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB").resize((w, h), Image.LANCZOS)

    def tag(xy, txt, col):
        tw = width(txt, 21)
        x, y = xy
        ImageDraw.Draw(im).rounded_rectangle([x - 10, y - 4, x + tw + 10, y + 30], radius=8, fill=(255, 255, 255))
        put(im, (x, y), txt, 21, col, True)
    q = lambda x, y: ((x - X0) * sc / k, (y - Y0) * sc / k)
    tag((q(586, 360)[0], q(586, 360)[1] - 10), "spins", NEG)
    tag((q(392, 412)[0], q(392, 412)[1] - 4), "slides", NEG)
    tag((q(600, 300)[0], q(600, 300)[1] - 30), "camera view", ACC)
    m = Image.new("L", im.size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w - 1, h - 1], radius=12, fill=255)
    out = Image.new("RGB", im.size, BLOCKS["yellow"][0])
    out.paste(im, (0, 0), m)
    return out


@functools.lru_cache(maxsize=None)
def use_icon(name, px=64):
    """Small line icons for the uses (drawn at 4x and reduced)."""
    k = 4
    S = px * k
    im = Image.new("RGB", (S, S), BLOCKS["green"][0])
    d = ImageDraw.Draw(im)
    c, lw = GOAL_C, 3 * k
    d.ellipse([lw, lw, S - lw, S - lw], fill=(255, 255, 255), outline=BLOCKS["green"][1], width=2 * k)
    u = S / 64

    def R(x0, y0, x1, y1, **kw):
        d.rectangle([x0 * u, y0 * u, x1 * u, y1 * u], **kw)

    def L(*pts, w=lw):
        d.line([(x * u, y * u) for x, y in pts], fill=c, width=w, joint="curve")
    if name == "shelf":
        L((17, 16), (17, 48)); L((47, 16), (47, 48)); L((17, 33), (47, 33)); L((17, 48), (47, 48))
        R(21, 22, 30, 31, fill=c); R(33, 24, 43, 31, fill=c); R(21, 38, 33, 46, fill=c)
    elif name == "path":
        for y in range(14, 52, 8):
            L((22, y), (22, y + 4), w=2 * k); L((42, y), (42, y + 4), w=2 * k)
        R(27, 27, 37, 37, outline=c, width=lw)
        L((38, 32), (52, 32)); L((47, 27), (52, 32), (47, 37))
    elif name == "home":
        L((14, 31), (32, 15), (50, 31)); L((19, 27), (19, 49), (45, 49), (45, 27)); R(28, 37, 36, 49, fill=c)
    elif name == "rescue":
        d.polygon([(14 * u, 49 * u), (24 * u, 36 * u), (32 * u, 49 * u)], fill=c)
        d.polygon([(28 * u, 49 * u), (38 * u, 40 * u), (50 * u, 49 * u)], fill=c)
        R(34, 15, 40, 33, fill=c); R(28, 21, 46, 27, fill=c)
    elif name == "dog":
        d.rounded_rectangle([15 * u, 27 * u, 42 * u, 36 * u], radius=4 * u, fill=c)
        L((40, 30), (45, 22)); d.rounded_rectangle([42 * u, 16 * u, 52 * u, 24 * u], radius=2 * u, fill=c)
        L((17, 29), (12, 23))
        for x0, x1 in ((18, 16), (24, 26), (35, 33), (40, 42)):
            L((x0, 35), (x1, 48))
    return im.resize((px, px), Image.LANCZOS)


def approach_fig(x, y, w, a, im, d):
    """Isaac Lab frame -> real Go2 frame, and the two policies as a chain."""
    iw = (w - 70) // 2
    ih = round(iw * 0.68)
    for j, key in enumerate(("sim", "real")):
        if key in INTRO_IMGS:
            paste_a(im, cover_crop(INTRO_IMGS[key], iw, ih), (x + j * (iw + 70), y), a)
            d.rectangle([x + j * (iw + 70), y, x + j * (iw + 70) + iw - 1, y + ih - 1], outline=mix(BLOCKS["blue"][1], a), width=1)
        put(im, (x + j * (iw + 70) + iw / 2, y + ih + 8), ("Isaac Lab" if j == 0 else "Real Go2"), 22, INK2, align="center", alpha=a)
    ax0, ay = x + iw + 12, y + ih / 2
    d.line([(ax0, ay), (ax0 + 44, ay)], fill=mix(ACC, a), width=3)
    d.polygon([(ax0 + 46, ay), (ax0 + 34, ay - 8), (ax0 + 34, ay + 8)], fill=mix(ACC, a))
    cy = y + ih + 56
    chips = [("Push", "10 Hz"), ("Walk", "50 Hz"), ("Joints", "PD")]
    cw, g = (w - 2 * 36) // 3, 36
    for j, (t, f) in enumerate(chips):
        cx = x + j * (cw + g)
        d.rounded_rectangle([cx, cy, cx + cw, cy + 66], radius=10, fill=mix((255, 255, 255), a), outline=mix(ACC_L, a), width=2)
        put(im, (cx + cw / 2, cy + 6), t, 24, INK, True, align="center", alpha=a)
        put(im, (cx + cw / 2, cy + 36), f, 20, INK2, align="center", alpha=a)
        if j < 2:
            xa = cx + cw + 4
            d.line([(xa, cy + 33), (xa + g - 10, cy + 33)], fill=mix(ACC, a), width=2)
            d.polygon([(xa + g - 8, cy + 33), (xa + g - 16, cy + 27), (xa + g - 16, cy + 39)], fill=mix(ACC, a))
    return cy + 66


def problem_scene(s, D):
    """Opening slide: what the problem is, how we solve it, where it is useful (blocks appear with the narration)."""
    im = canvas()
    d = ImageDraw.Draw(im)
    header(im, "Introduction", "Moving objects without an arm")
    gap = 40
    bw = (W - 2 * MX - 2 * gap) // 3
    y0, y1 = 230, 900
    for k, (kind, head, lines) in enumerate(PROBLEM):
        a = ease((s - (0.3 + k * D * 0.3)) / 0.6)
        if a <= 0:
            continue
        x = MX + k * (bw + gap)
        block(d, [x, y0, x + bw, y1], kind, a)
        put(im, (x + 32, y0 + 30), head, 38, INK, True, alpha=a)
        if k == 0:
            fw, fh = bw - 48, round((bw - 48) * 0.52)
            paste_a(im, problem_fig(fw, fh), (x + 24, y0 + 100), a)
            ty = y0 + 100 + fh + 26
        elif k == 1:
            ty = approach_fig(x + 32, y0 + 104, bw - 64, a, im, d) + 30
        if k < 2:
            for j, ln in enumerate(lines):
                if ln:
                    put(im, (x + 32, ty + 44 * j), ln, 27, INK2, alpha=a, cap=j == 0 or not lines[j - 1])
            continue
        for j, (ic, ln) in enumerate(lines):
            b = ease((s - (0.3 + k * D * 0.3) - 0.25 * j) / 0.5)
            if b <= 0:
                continue
            yy = y0 + 110 + 112 * j
            paste_a(im, use_icon(ic, 72), (x + 30, yy), b)
            put(im, (x + 122, yy + 20), ln, 27, INK2, alpha=b)
    return im


def intro_card(shots=None):
    """Title text on the left; on the right, the same push in Isaac Lab, MuJoCo and on the real Go2."""
    im = canvas()
    d = ImageDraw.Draw(im)
    x = 120
    put(im, (x, 250), "Pushing Boxes", 92, INK, True)
    put(im, (x, 356), "with the Head", 92, INK, True, cap=False)
    put(im, (x, 490), "Hierarchical reinforcement learning on a quadruped,", 40, INK2)
    put(im, (x, 544), "from simulation to the real robot", 40, INK2, cap=False)
    authors_line(im, x, 650, 36)
    logo_row(im, x, 720, h=190, names=True)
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
    logo_row(im, x, 570, h=150)
    d.line([(x, 790), (W - 200, 790)], fill=RULE, width=1)
    put(im, (x, 812), "Code: github.com/gfloresc/go2-push", 32, INK2)
    put(im, (W - 200, 812), "Thanks for watching", 32, INK2, align="right")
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


ROBOT_CUT = "medidas/robot_recorte_pies.png"  # ROBOT_PHOTO with the room removed (GrabCut; feet redrawn under the cable), RGBA


def robot_cutout():
    """The robot on the white background, with a soft contact shadow under the feet."""
    from PIL import ImageOps

    if not os.path.exists(ROBOT_CUT):
        return ImageOps.exif_transpose(Image.open(ROBOT_PHOTO)).resize((2040, 1536), Image.LANCZOS)
    cut = Image.open(ROBOT_CUT).convert("RGBA")
    bg = Image.new("RGB", cut.size, BG)
    sh = Image.new("L", cut.size, 0)
    ImageDraw.Draw(sh).ellipse([180, 1250, 1720, 1330], fill=90)
    sh = sh.filter(ImageFilter.GaussianBlur(28))
    bg.paste(Image.new("RGB", cut.size, (120, 120, 120)), (0, 0), sh)
    bg.paste(cut, (0, 0), cut)
    return bg


def how_assets(r):
    frames = [(ts, f) for ts, f in video_frames(r["video"]) if r["T_PUSH"] - 0.2 <= ts <= r["T_PUSH"] + r["t_succ"] + 0.2]
    photo = min(frames + [(ts, f) for ts, f in video_frames(r["video"]) if abs(ts - PHOTO_T) < 0.05],
                key=lambda x: abs(x[0] - PHOTO_T))[1]
    rd = imageio.get_reader(args.isaac)
    isaac = [Image.fromarray(f) for i, f in enumerate(rd) if i < 450 and i % 2 == 0]
    from PIL import ImageOps

    from PIL import ImageOps

    robot = (robot_cutout(), ImageOps.exif_transpose(Image.open(ROBOT_ZOOM)).resize((2040, 1536), Image.LANCZOS))
    tc = os.path.splitext(args.task_clip)[0]
    task = ([Image.fromarray(f) for i, f in enumerate(imageio.get_reader(args.task_clip)) if i >= 2],  # frame 0-1: empty scene
            json.load(open(tc + ".json"))["episodes"][0]["t_goal"])
    return frames, (photo, task), isaac, robot


SCENES = [("robot", robot_scene), ("how1", how_task), ("how2", how_sense), ("how3", how_policies), ("theory", theory_scene),
          ("how4", how_sim)]


def scene(fn, s, D, r, frames, photo, isaac, robot):
    if fn is robot_scene:
        return robot_scene(s, D, robot[0])
    if fn is how_task:
        return how_task(s, D, r, photo[1])
    if fn is how_sense:
        return how_sense(s, D, r)
    if fn is how_policies:
        return how_policies(s, D)
    if fn is theory_scene:
        return theory_scene(s, D, robot[1])
    return how_sim(s, D, isaac)


def main():
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    runs = [load_run(dict(r)) for r in RUNS]
    hr = runs[HOW]
    frames, photo, isaac, robot = how_assets(hr)
    intro = cover_card()
    dur = json.load(open(os.path.join(args.narration, "durations.json")))
    if args.preview:
        base = os.path.splitext(args.out)[0]
        intro.save(base + "_intro.png")
        section_card("03", "Real robot", r"Unitree Go2 EDU $\cdot$ policies on the onboard Jetson $\cdot$ no fine-tuning").save(
            base + "_section.png")
        results_card(TABLE).save(base + "_results.png")
        harder_card().save(base + "_harder.png")
        section_card("04", "Harder tests", r"Retrained push policy $\cdot$ goals on the room map $\cdot$ other objects").save(
            base + "_section4.png")
        for r in [load_run(dict(m)) for m in MORE]:
            tv = r["T_PUSH"] + 3.0
            f = next(fr for ts, fr in video_frames(r["video"]) if ts >= tv)
            real_frame(r, f, tv, r["speed"]).save(base + f"_{r['cue']}.png")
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
        fr4 = [c.next() for c in clips]
        train_grid(2.0, fr4).save(base + "_train.png")
        train_grid(5.0, fr4, 2, 1, 1.0).save(base + "_train3.png")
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
    s_all = 0.0
    for ci, cue in enumerate(TRAIN_CUES):  # overview, then one panel per cue
        k, prev = (None, None) if ci == 0 else (ci - 1, None if ci == 1 else ci - 2)
        D = dur.get(cue, 4.0) + (0.8 if ci == 0 else 0.6)
        say(cue, 0.3 if ci == 0 else 0.15)
        for i in range(round(D * FPS)):
            fr = train_grid(s_all, [c.next() for c in clips], k, prev, ease(i / FPS / 0.5))
            s_all += 1.0 / FPS
            if ci == 0 and i == 0:
                wr.fade(sec, fr, 0.5)
            wr.add(fr)
            last = fr
    say.hold_until_done(last, 0.3)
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
    # 4. harder tests (policy 3r, 2026-12-09)
    sec4 = section_card("04", "Harder tests", r"Retrained push policy $\cdot$ goals on the room map $\cdot$ other objects")
    wr.fade(last, sec4)
    say("more", 0.3)
    wr.add(sec4, 2.5)
    say.hold_until_done(sec4, -0.3)
    last = sec4
    for m in MORE:
        r = load_run(dict(m))
        first = True
        sched = [(max(0.0, r["T_PUSH"] - 1.5), r["T_PUSH"] + r["t_succ"] + 2.5, r["speed"])]
        for ts, f, sp in resample(r["video"], sched):
            fr = real_frame(r, f, ts, sp)
            if first:
                wr.fade(last, fr, 0.4)
                say(r["cue"], 0.2)
                first = False
            wr.add(fr)
            last = fr
        say.hold_until_done(last, 0.3)
    hc = harder_card()
    wr.fade(last, hc)
    say("harder", 0.5)
    wr.add(hc, 6.0)
    say.hold_until_done(hc, 1.0)
    last = hc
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


SHORT_MORE = {"more_side": "s_side", "more_left": "s_left", "more_oov": "s_oov", "more_big": "s_big", "more_basket": "s_basket"}


def main_short():
    """About two minutes: title, robot, the two policies, training, sim and real, one real push, the harder tests at 1.5x,
    the honest table, end."""
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    runs = [load_run(dict(r)) for r in RUNS]
    hr = runs[HOW]
    frames, photo, isaac, robot = how_assets(hr)
    dur = json.load(open(os.path.join(args.narration, "durations.json")))
    silent = os.path.splitext(args.out)[0] + "_silent.mp4"
    wr = Writer(silent)
    say = Narration(args.narration, wr)
    intro = cover_card()
    say("s_intro", 0.3)
    wr.brand = False
    wr.add(intro, 1.0)
    say.hold_until_done(intro, 0.3)
    wr.brand = True
    last = intro

    def play(cue, draw, pad=0.4):
        nonlocal last
        D = dur.get(cue, 6.0) + pad
        first = draw(0.0, D)
        wr.fade(last, first, 0.4)
        say(cue, 0.1)
        for i in range(round(D * FPS)):
            last = draw(i / FPS, D)
            wr.add(last)

    robot_thumbs(hr)
    sh = cover_shots(photo[0])
    INTRO_IMGS.update(sim=sh[0][0], real=sh[2][0])
    play("s_problem", problem_scene)
    play("s_robot", lambda s, D: robot_scene(s + 1.5, D + 1.5, robot[0]))
    play("s_task", lambda s, D: how_task(s, D, hr, photo[1]))
    play("s_theory", lambda s, D: theory_scene(s, D, robot[1]))
    play("s_reward", lambda s, D: how_sim(s, D, isaac))
    clips = [Clip(p, c, t0) for (p, c, _), t0 in zip(TRAIN_CLIPS, TRAIN_START)]
    s_all = 0.0
    for ci, cue in ((0, "train"), (3, "train3")):  # overview, then the pushing panel only
        k, prev = (None, None) if ci == 0 else (ci - 1, None)
        D = dur.get(cue, 4.0) + 0.4
        for i in range(round(D * FPS)):
            fr = train_grid(s_all, [c.next() for c in clips], k, prev, ease(i / FPS / 0.5))
            s_all += 1.0 / FPS
            if ci == 0 and i == 0:
                wr.fade(last, fr, 0.4)
                say(cue, 0.1)
            elif i == 0:
                say(cue, 0.1)
            wr.add(fr)
            last = fr
    say.hold_until_done(last, 0.2)
    def real_clip(r, sched, cue):
        nonlocal last
        first = True
        for ts, f, sp in resample(r["video"], sched):
            fr = real_frame(r, f, ts, sp)
            if first:
                wr.fade(last, fr, 0.4)
                if cue:
                    say(cue, 0.1)
                first = False
            wr.add(fr)
            last = fr

    real_clip(hr, [(hr["T_PUSH"] - 1.0, hr["T_PUSH"] + hr["t_succ"] + 1.5, 1.0)], "s_real")
    say.hold_until_done(last, 0.2)
    sr = runs[1]
    # MuJoCo (deployment code, rendered camera, same tag detector) side by side with another real push (run 7: the first one was just shown)
    simc = Clip(args.mujoco, 0, MJ_PUSH - 1.0)
    L = dur.get("s_simreal", 11.0) + 0.8
    reals = [(ts, f) for ts, f in video_frames(sr["video"]) if sr["T_PUSH"] - 1.2 <= ts <= sr["T_PUSH"] + L]
    first = True
    for i in range(round(L * FPS)):
        tp = -1.0 + i / FPS
        rf_ = min(reals, key=lambda x: abs(x[0] - (sr["T_PUSH"] + tp)))[1]
        fr = sim_vs_real(simc.next(), rf_, tp, sr)
        if first:
            wr.fade(last, fr, 0.4)
            say("s_simreal", 0.1)
            first = False
        wr.add(fr)
        last = fr
    say.hold_until_done(last, 0.2)
    tab = results_card(SIM2REAL)
    wr.fade(last, tab)
    say("s_table", 0.3)
    wr.add(tab, 1.5)
    say.hold_until_done(tab, 0.3)
    last = tab
    for m in MORE:
        r = load_run(dict(m))
        cue = SHORT_MORE.get(m["cue"])
        src = r["t_succ"] + 1.5  # source seconds shown: 0.5 s before the push to 1 s after success
        sp = min(1.5, max(1.0, src / (dur.get(cue, 5.0) + 0.5)))  # clip lasts as long as its line: no silences
        real_clip(r, [(r["T_PUSH"] - 0.5, r["T_PUSH"] + r["t_succ"] + 1.0, round(sp, 1))], cue)
    say.hold_until_done(last, 0.2)
    hc = harder_card()
    wr.fade(last, hc)
    say("s_harder", 0.4)
    wr.add(hc, 4.0)
    say.hold_until_done(hc, 0.6)
    end = end_card()
    wr.fade(hc, end)
    wr.brand = False
    say("s_end", 0.4)
    wr.add(end, 4.0)
    say.hold_until_done(end, 1.0)
    wr.w.close()
    mux(silent, *say.track(wr.n), args.out)
    os.remove(silent)
    print(f"[PAPER] {args.out}: {wr.n} frames, {wr.n / FPS:.1f} s, {len(say.clips)} narration cues")


if __name__ == "__main__":
    main_short() if args.short else main()
