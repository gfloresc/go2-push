# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Steadier goal footprint in a hand-held phone video, for the paper video.

phone_goal.py projects the goal in every frame from the box tags and the logged box pose; the logged pose is noisy
(mostly while the box moves), so the footprint wobbles on the floor. Here a complementary filter fuses it with the
floor motion: frame to frame, the footprint moves with the floor (homography, RANSAC, from Lucas-Kanade features on
the lower part of the picture, where the floor is; the robot and the box are outliers), and it is pulled slowly
towards the tag-based footprint (time constants TAU_PUSH, TAU_REST), which keeps it from drifting. Run forward and backward from the
anchor frame (box at rest at the goal, the best projection). Writes <video>.goal_trk.json, same format as
<video>.goal.json, which paper_video.py prefers when present.

.. code-block:: bash

    ~/unitree/.venv/bin/python scripts/phone_goal_track.py "videos_raw/WhatsApp Video ... .mp4"
"""

import json
import os
import sys

import cv2
import numpy as np

TAU_PUSH, TAU_REST = 4.0, 0.4  # s, pull towards the tag-based footprint: slow while the box moves (noisy logged
# pose), fast after the anchor (box at rest at the goal: the tag-based footprint is accurate)

video = sys.argv[1]
base = os.path.splitext(video)[0]
g = json.load(open(base + ".goal.json"))
meas = [None if p is None else np.array(p, float) for p in g["frames"]]
k0 = g["anchor"]
pts = json.load(open(base + ".pts.json"))
cap = cv2.VideoCapture(video)
frames = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
n = min(len(frames), len(meas))
h, w = frames[0].shape
FLOOR = np.zeros((h, w), np.uint8)
FLOOR[int(0.45 * h):, :] = 255  # lower part of the picture: mostly floor (the phone looks down at the robot)


def floor_motion(a, b):
    """Homography taking frame a to frame b, from the floor; None if not enough support."""
    pa = cv2.goodFeaturesToTrack(frames[a], 1500, 0.005, 10, mask=FLOOR)
    if pa is None or len(pa) < 12:
        return None
    pb, st, _ = cv2.calcOpticalFlowPyrLK(frames[a], frames[b], pa, None, winSize=(21, 21), maxLevel=4)
    ok = st.ravel() == 1
    if ok.sum() < 12:
        return None
    H, inl = cv2.findHomography(pa[ok], pb[ok], cv2.RANSAC, 2.0)
    return H if H is not None and inl.sum() >= 10 else None


out = [None] * n
out[k0] = meas[k0]
for rng in (range(k0 + 1, n), range(k0 - 1, -1, -1)):
    poly = meas[k0]
    for k in rng:
        prev = k - 1 if rng.step == 1 else k + 1
        H = floor_motion(prev, k)
        if H is not None:
            poly = cv2.perspectiveTransform(poly.reshape(-1, 1, 2), H).reshape(-1, 2)
        if meas[k] is not None:
            a = min(1.0, abs(pts[k] - pts[prev]) / (TAU_REST if k >= k0 else TAU_PUSH))
            poly = poly + a * (meas[k] - poly)
        out[k] = poly
json.dump({"frames": [None if (p is None or meas[k] is None) else p.round(1).tolist() for k, p in enumerate(out)],
           "anchor": k0}, open(base + ".goal_trk.json", "w"))
print(f"[TRACK] {os.path.basename(video)}: anchor {k0}, {n} frames")
