# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Goal footprint in a hand-held phone video of a real push, for the paper video.

1. Anchor frame (after the push, box at rest, robot backed off): camera pose from the box lid tags (solvePnP, all
   visible corner tags at once, focal length assumed). The logged box pose at that time ties the camera to the start
   frame of the push, so the goal footprint on the floor can be projected.
2. Every other frame: floor homography to the anchor from ORB matches (the phone moves), applied to that footprint.

Writes <video>.goal.json: {"frames": [[[u, v] x 4] or null per frame], "anchor": frame index}. Needs OpenCV with aruco:

.. code-block:: bash

    ~/unitree/.venv/bin/python scripts/phone_goal.py "videos_raw/WhatsApp Video ... .mp4" logs/real/E_lidar/run6 20.6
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
box_end = p["box_est"][-1]  # x, y, yaw in the push start frame
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters())
centres = lid_tags(BOX, "corners")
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
hb = BOX[0] / 2
foot = [(gx + math.cos(gyaw) * a - math.sin(gyaw) * b, gy + math.sin(gyaw) * a + math.cos(gyaw) * b, 0.0)
        for a, b in ((hb, hb), (-hb, hb), (-hb, -hb), (hb, -hb))]
poly_anchor = cv2.projectPoints(np.array(foot), rv, tv, K, None)[0].reshape(-1, 2)

# 2. other frames: homography to the anchor from ORB matches
orb = cv2.ORB_create(3000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
ka, da = orb.detectAndCompute(frames[k_anchor], None)
out, H_prev = [], None
for k, g in enumerate(frames):
    kp, dsc = orb.detectAndCompute(g, None)
    H = None
    if dsc is not None and len(kp) > 50:
        m = sorted(bf.match(da, dsc), key=lambda x: x.distance)[:600]
        if len(m) > 40:
            src = np.float32([ka[x.queryIdx].pt for x in m])
            dst = np.float32([kp[x.trainIdx].pt for x in m])
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            if H is None or inl.sum() < 40:
                H = None
    H = H if H is not None else H_prev
    H_prev = H
    out.append(None if H is None else cv2.perspectiveTransform(poly_anchor.reshape(-1, 1, 2), H).reshape(-1, 2).tolist())
json.dump(dict(frames=out, anchor=k_anchor, size=[w, h]), open(os.path.splitext(video)[0] + ".goal.json", "w"))
print(f"[GOAL] {sum(o is not None for o in out)}/{len(out)} frames with a footprint")
