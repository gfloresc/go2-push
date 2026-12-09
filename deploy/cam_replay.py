"""Camera video of a real run, lined up with what the push policy saw and commanded.

tag_bridge.py --record DIR keeps every camera frame (half resolution) and its tag detections; onboard.sh records to
logs/NAME/camera. This draws the detections and, during a push, the policy step on each frame: time since A,
whether the box was seen that step, the box estimate in the robot frame and the command (vx, vy, wz, h, pitch)::

    ~/unitree/.venv/bin/python deploy/cam_replay.py logs/real/H_hoy/N_mapa --run 1      # -> N_mapa/run1_camera.mp4
    ~/unitree/.venv/bin/python deploy/cam_replay.py logs/real/H_hoy/N_mapa              # whole session, no overlay
"""

import argparse
import json
import os
import struct

import cv2
import imageio
import numpy as np

GREEN, RED, WHITE, GRAY = (0, 200, 0), (0, 0, 230), (255, 255, 255), (170, 170, 170)


def read_frames(path):
    with open(os.path.join(path, "camera.bin"), "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            t, n = struct.unpack("<dI", head)
            data = f.read(n)
            if len(data) < n:
                return
            yield t, cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def read_tags(path):
    out = {}
    with open(os.path.join(path, "camera_tags.jsonl")) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break
            out[r["t"]] = r["tags"]
    return out


def text(img, s, xy, color=WHITE, scale=0.5):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", help="run directory with camera/ and runN.npz, runN.push.npz")
    p.add_argument("--run", type=int, default=None, help="only this attempt, with the policy overlay")
    p.add_argument("--before", type=float, default=3.0, help="seconds kept before the push starts")
    p.add_argument("--after", type=float, default=3.0, help="seconds kept after it ends")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cam = os.path.join(args.dir, "camera")
    tags = read_tags(cam)
    steps, t0, t1, result = None, -np.inf, np.inf, ""
    if args.run is not None:
        base = os.path.join(args.dir, f"run{args.run}")
        ctrl = np.load(base + ".npz", allow_pickle=True)
        push = np.load(base + ".push.npz", allow_pickle=True)
        result = str(push["result"])
        pol = ctrl["t"][ctrl["mode"] == "POLICY"]
        if "wall" in push:
            wall = push["wall"]
        else:  # logs from before the wall clock was kept: the push ends with the policy mode
            wall = pol[-1] - (push["t"][-1] - push["t"])
        steps = dict(wall=wall, t=push["t"], seen=push["seen"], obs=push["obs"], cmd=push["cmd"])
        t0, t1 = (pol[0] if len(pol) else wall[0]) - args.before, ctrl["t"][-1] + args.after
    out = args.out or os.path.join(args.dir, f"run{args.run}_camera.mp4" if args.run is not None else "camera.mp4")

    times = [t for t in tags if t0 <= t <= t1]
    fps = 15.0 if len(times) < 2 else min(30.0, max(5.0, (len(times) - 1) / (times[-1] - times[0])))
    writer, n = None, 0
    for t, gray in read_frames(cam):
        if t < t0:
            continue
        if t > t1:
            break
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for tg in tags.get(t, []):
            c = (np.array(tg["c"]) / 2).astype(np.int32)  # recorded at half resolution
            cv2.polylines(img, [c], True, GREEN, 2)
            text(img, f"{tg['id']}", tuple(c.min(0) - [0, 4]), GREEN)
        h, w = img.shape[:2]
        text(img, f"{len(tags.get(t, []))} tags", (8, h - 10), GREEN if tags.get(t) else RED)
        if steps is not None:
            k = np.searchsorted(steps["wall"], t, side="right") - 1
            if k < 0:
                text(img, "before the push", (8, 20), GRAY)
            else:
                o, c = steps["obs"][k], steps["cmd"][k]
                seen = bool(steps["seen"][k])
                text(img, f"t {steps['t'][k]:5.1f} s", (8, 20))
                text(img, "box SEEN" if seen else "box NOT seen", (110, 20), GREEN if seen else RED)
                text(img, f"box est x {o[0]:.2f} y {o[1]:+.2f} m   goal x {o[6]:.2f} y {o[7]:+.2f} m", (8, 42))
                text(img, f"cmd vx {c[0]:+.2f} vy {c[1]:+.2f} wz {c[2]:+.2f}  h {c[3]:.2f} pitch {c[4]:+.2f}", (8, 64),
                     RED if abs(c[2]) > 0.97 else WHITE)
        if writer is None:
            writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=8)
        writer.append_data(img[:, :, ::-1])
        n += 1
    if writer is None:
        raise SystemExit("no frames in that time span")
    writer.close()
    print(f"{n} frames, {fps:.1f} fps -> {out}" + (f"\n{result}" if result else ""))


if __name__ == "__main__":
    main()
