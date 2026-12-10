# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Goal footprint in a hand-held phone video of a real push, for the paper video.

1. Anchor frame (after the push, box at rest, robot backed off): the tag corner order (rotation) from the box lid tags
   (solvePnP, all visible corner tags at once, focal length assumed).
2. Every frame with >= 2 lid tags: camera pose from the tags; the logged box pose at that time ties the camera to the
   start frame of the push, so the goal footprint on the floor is projected. Only while the box pose is measured (box at
   rest, or seen by the robot camera); kept-from-memory estimates moved the goal. Gaps up to 5 s are interpolated.
   (Floor homographies were tried first: they latched onto the walls and onto the robot backing off.)
Writes <video>.goal.json: {"frames": [[[u, v] x 4] or null per frame], "anchor": frame index}. Needs OpenCV with aruco:

.. code-block:: bash

    ~/unitree/.venv/bin/python scripts/phone_goal.py "videos_raw/WhatsApp Video ... .mp4" logs/real/E_lidar/run6 20.6
    # big box, tags on one sheet; the goal comes from the log when it has one
    ~/unitree/.venv/bin/python scripts/phone_goal.py "<video>.mp4" logs/real/R_3r_grande/run6 11.9 --box 0.52 0.31 0.21 --lid sheet
"""

import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deploy"))
from go2_deploy.tags import CORNER_TAG, lid_tags  # noqa: E402

BOX = (0.23, 0.23, 0.09)
GOAL = np.array([2.0, 0.0, 0.0])
HFOV = math.radians(68.0)  # phone main camera, 16:9 crop (assumed)

video, log, t_push = sys.argv[1], sys.argv[2], float(sys.argv[3])
extra = sys.argv[4:]  # optional: --box DX DY DZ (default the small box), --lid corners|sheet (default corners)
if "--box" in extra:
    i = extra.index("--box")
    BOX = tuple(float(v) for v in extra[i + 1:i + 4])
LID = extra[extra.index("--lid") + 1] if "--lid" in extra else "corners"
pts = json.load(open(os.path.splitext(video)[0] + ".pts.json"))
cap = cv2.VideoCapture(video)
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
h, w = frames[0].shape
fx = w / 2 / math.tan(HFOV / 2)
K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])

p = np.load(log + ".push.npz", allow_pickle=True)
t_succ = float(p["t"][-1])
if "goal" in p:  # goal in the push start frame as the robot used it (map goals, side goals)
    GOAL = np.asarray(p["goal"][-1], float)
box_end = p["box_est"][-1]  # x, y, yaw in the push start frame
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
centres = lid_tags(BOX, LID)
half = CORNER_TAG / 2


def obj_corners(tid, rot):
    """3D corners (box frame, lid at z = box height) of tag tid in the detector's corner order, for one of 4 rotations."""
    cx, cy = centres[tid]
    loc = [(-half, half), (half, half), (half, -half), (-half, -half)]  # tag image TL, TR, BR, BL seen from above
    loc = loc[rot:] + loc[:rot]
    return [(cx + a, cy + b, BOX[2]) for a, b in loc]


# 1. anchor: the frame after success with the most lid tags, the box at rest
cands = [k for k, t in enumerate(pts) if t_push + t_succ + 1.0 <= t <= t_push + t_succ + 6.0]
best = None
for k in cands:
    c, ids, _ = det.detectMarkers(frames[k])
    if ids is None:
        continue
    tags = [(int(i), cc.reshape(4, 2)) for cc, i in zip(c, ids.ravel()) if int(i) in centres]
    if best is None or len(tags) > len(best[1]):
        best = (k, tags)
k_anchor, tags = best
fit = None
for rot in range(4):
    obj = np.array([q for tid, _ in tags for q in obj_corners(tid, rot)], dtype=np.float64)
    img = np.array([q for _, cc in tags for q in cc], dtype=np.float64)
    ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
    err = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, None)[0].reshape(-1, 2) - img, axis=1).mean()
    if fit is None or err < fit[0]:
        fit = (err, rv, tv, rot)
err, rv, tv, rot = fit
print(f"[GOAL] anchor frame {k_anchor} (t {pts[k_anchor]:.2f} s), {len(tags)} tags, reprojection {err:.1f} px, rotation {rot}")
# goal footprint (floor) in the box frame at the end of the push
bx, by, byaw = box_end
c, s = math.cos(-byaw), math.sin(-byaw)
gx, gy = c * (GOAL[0] - bx) - s * (GOAL[1] - by), s * (GOAL[0] - bx) + c * (GOAL[1] - by)
gyaw = GOAL[2] - byaw
hb, hw = BOX[0] / 2, BOX[1] / 2
foot = [(gx + math.cos(gyaw) * a - math.sin(gyaw) * b, gy + math.sin(gyaw) * a + math.cos(gyaw) * b, 0.0)
        for a, b in ((hb, hw), (-hb, hw), (-hb, -hw), (hb, -hw))]
poly_anchor = cv2.projectPoints(np.array(foot), rv, tv, K, None)[0].reshape(-1, 2)

# 2. every frame: camera pose from the lid tags (>= 2 tags) and the logged box pose at that time (box at rest before
# the push and after the goal; estimated in between), so the goal stays fixed on the floor without feature tracking
# (homographies latched onto the walls and onto the robot backing off). Short gaps are interpolated.
lt = np.asarray(p["t"], float)
seen = np.asarray(p["seen"], bool)
be = np.asarray(p["box_est"], float)


def box_at(tl):
    if tl <= lt[0]:
        return be[0]
    if tl >= lt[-1]:
        return be[-1]
    return np.array([np.interp(tl, lt, be[:, 0]), np.interp(tl, lt, be[:, 1]),
                     np.interp(tl, lt, np.unwrap(be[:, 2]))])


def goal_foot(bpose):
    bx, by, byaw = bpose
    c, s = math.cos(-byaw), math.sin(-byaw)
    gx, gy = c * (GOAL[0] - bx) - s * (GOAL[1] - by), s * (GOAL[0] - bx) + c * (GOAL[1] - by)
    gyaw = GOAL[2] - byaw
    return np.array([(gx + math.cos(gyaw) * a - math.sin(gyaw) * b, gy + math.sin(gyaw) * a + math.cos(gyaw) * b, 0.0)
                     for a, b in ((hb, hw), (-hb, hw), (-hb, -hw), (hb, -hw))])


out = [None] * len(frames)
for k, g in enumerate(frames):
    c, ids, _ = det.detectMarkers(g)
    if ids is None:
        continue
    tg = [(int(i), cc.reshape(4, 2)) for cc, i in zip(c, ids.ravel()) if int(i) in centres]
    if len(tg) < 2:
        continue
    obj = np.array([q for tid, _ in tg for q in obj_corners(tid, rot)], dtype=np.float64)
    img = np.array([q for _, cc in tg for q in cc], dtype=np.float64)
    ok, rvk, tvk = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
    e = np.linalg.norm(cv2.projectPoints(obj, rvk, tvk, K, None)[0].reshape(-1, 2) - img, axis=1).mean()
    if not ok or e > 3.0:
        continue
    tl = pts[k] - t_push
    i = min(int(np.searchsorted(lt, tl)), len(lt) - 1)
    if 0.5 < tl < lt[-1] and not (seen[max(0, i - 1)] and seen[i]):
        continue  # box pose not measured by the robot at that moment (kept from memory): unreliable here
    out[k] = cv2.projectPoints(goal_foot(box_at(pts[k] - t_push)), rvk, tvk, K, None)[0].reshape(-1, 2)
valid = [k for k, o in enumerate(out) if o is not None]
print(f"[GOAL] pose from the tags in {len(valid)}/{len(frames)} frames")
for a, b in zip(valid[:-1], valid[1:]):
    if 1 < b - a and pts[b] - pts[a] < 5.0:  # the phone moves little over a gap; longer gaps: no mark
        for k in range(a + 1, b):
            u = (pts[k] - pts[a]) / (pts[b] - pts[a])
            out[k] = (1 - u) * out[a] + u * out[b]
# light temporal smoothing (median of +-3 frames): hand-held shake stays, matching jitter goes
sm = []
for k in range(len(out)):
    win = [o for o in out[max(0, k - 3):k + 4] if o is not None]
    sm.append(None if out[k] is None else np.median(np.stack(win), axis=0).tolist())
out = sm
json.dump(dict(frames=out, anchor=k_anchor, size=[w, h]), open(os.path.splitext(video)[0] + ".goal.json", "w"))
print(f"[GOAL] {sum(o is not None for o in out)}/{len(out)} frames with a footprint")
