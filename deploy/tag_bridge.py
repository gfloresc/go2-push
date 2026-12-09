"""PC side of the on-board camera: grayscale frames from the Jetson -> AprilTag detections -> run_push.py.

The Jetson runs ``jetson/stream_gray.py`` (raw V4L2, no OpenCV there); this script connects to it, detects the tags
with ``go2_deploy.tags.TagDetector`` and sends one ``go2_deploy.tag_link`` packet per frame to 127.0.0.1:OUT_PORT,
the same packets the MuJoCo sim sends, so ``run_push.py --tags OUT_PORT`` does not change::

    python tag_bridge.py --launch                      # copies and starts the streamer on the Jetson, then bridges
    python tag_bridge.py --launch --save ../logs/real/cam_test   # also keeps a video with the detections drawn
    python tag_bridge.py --launch --snapshot ../logs/real/frame.png   # one frame and exit
    python3 tag_bridge.py --local /dev/video4 --refine subpix     # on the Jetson itself: reads the camera directly

Intrinsics: nominal for the D435i RGB at 1280x720 (fx = fy = 920, centred) until they are calibrated.
"""

import argparse
import os
import signal
import socket
import struct
import subprocess
import time
import zlib

import cv2
import numpy as np

from go2_deploy import tag_link
from go2_deploy import tags as TG

HERE = os.path.dirname(os.path.abspath(__file__))
SSH = ["-i", os.path.expanduser("~/.ssh/go2_jetson"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=5"]
JETSON = "unitree@192.168.123.18"


def launch(port, dev, fps, extra=""):
    subprocess.run(["scp", "-q", *SSH, os.path.join(HERE, "jetson/stream_gray.py"), f"{JETSON}:/tmp/"], check=True)
    subprocess.run(["ssh", *SSH, JETSON, "pkill -f /tmp/stream_gray.py; true"], check=False)
    proc = subprocess.Popen(["ssh", *SSH, JETSON, f"exec python3 -u /tmp/stream_gray.py --dev {dev} --fps {fps} --port {port} {extra}"])
    return proc


def stop_remote(proc):
    subprocess.run(["ssh", *SSH, JETSON, "pkill -f /tmp/stream_gray.py; true"], check=False, timeout=10)
    if proc is not None:
        proc.send_signal(signal.SIGTERM)


def recv_exact(sock, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("stream closed")
        got += k
    return bytes(buf)


def frames(host, port, retries=20):
    for k in range(retries):
        try:
            sock = socket.create_connection((host, port), timeout=5.0)
            break
        except OSError:
            if k == retries - 1:
                raise
            time.sleep(0.5)
    sock.settimeout(5.0)
    while True:
        head = recv_exact(sock, 16)
        if head[:4] != b"GRY1":
            raise ConnectionError("bad packet")
        w, h, n = struct.unpack("<III", head[4:])
        yield np.frombuffer(zlib.decompress(recv_exact(sock, n)), np.uint8).reshape(h, w)


def local_frames(dev, fps, exposure, gain):
    """On the Jetson: frames straight from the camera (jetson/stream_gray.py's V4L2 reader), no TCP stream."""
    import sys
    sys.path.insert(0, os.path.join(HERE, "jetson"))
    from stream_gray import V4L2Gray
    cam = V4L2Gray(dev, 1280, 720, fps, exposure, gain)
    try:
        while True:
            g = cam.latest()
            if g is not None:
                yield g
    finally:
        cam.close()


def draw(gray, dets):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for tg in dets:
        c = tg.corners.astype(np.int32)
        cv2.polylines(img, [c], True, (0, 200, 0), 2)
        cv2.circle(img, tuple(c[0]), 5, (0, 0, 255), -1)
        cv2.putText(img, f"{tg.id} {np.linalg.norm(tg.t_ct):.2f}m", tuple(c.min(0) - [0, 8]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 200, 0), 2)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="192.168.123.18")
    p.add_argument("--port", type=int, default=9872, help="Jetson stream port")
    p.add_argument("--out_port", type=int, default=9871, help="run_push.py --tags port")
    p.add_argument("--launch", action="store_true", help="copy and start jetson/stream_gray.py over ssh")
    p.add_argument("--local", default=None, metavar="DEV", help="on the Jetson: read this camera directly (e.g. /dev/video4)")
    p.add_argument("--refine", default="apriltag", choices=["apriltag", "subpix"], help="corner refinement (Jetson: subpix)")
    p.add_argument("--dev", default="/dev/video4")
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--threads", type=int, default=2,
                   help="OpenCV threads: leave Jetson cores to the 50 Hz control loop (all 4: LowState went stale)")
    p.add_argument("--exposure", type=int, default=None, help="manual exposure [100 us units] (default auto)")
    p.add_argument("--gain", type=int, default=None)
    p.add_argument("--fx", type=float, default=920.0)
    p.add_argument("--fy", type=float, default=None)
    p.add_argument("--cx", type=float, default=None)
    p.add_argument("--cy", type=float, default=None)
    p.add_argument("--save", default=None, help="directory: video with the detections drawn")
    p.add_argument("--snapshot", default=None, help="save one frame (PNG) and exit")
    p.add_argument("--settle", type=float, default=3.0, help="--snapshot: wait this long for the auto-exposure [s]")
    args = p.parse_args()

    extra = (f" --exposure {args.exposure}" if args.exposure is not None else "") + (f" --gain {args.gain}" if args.gain is not None else "")
    cv2.setNumThreads(args.threads)
    proc = launch(args.port, args.dev, args.fps, extra) if args.launch else None
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    det, writer = None, None
    n, ids, t0 = 0, {}, time.monotonic()
    t_start = time.monotonic()
    try:
        src = local_frames(args.local, args.fps, args.exposure, args.gain) if args.local else frames(args.host, args.port)
        for gray in src:
            t = time.time()
            if det is None:
                h, w = gray.shape
                K = [[args.fx, 0, args.cx if args.cx is not None else w / 2],
                     [0, args.fy or args.fx, args.cy if args.cy is not None else h / 2], [0, 0, 1]]
                det = TagDetector(K, refine=args.refine)
                print(f"[BRIDGE] {w}x{h}, refine {args.refine}, K fx {K[0][0]:.0f} fy {K[1][1]:.0f} cx {K[0][2]:.0f} cy {K[1][2]:.0f}", flush=True)
            if args.snapshot and time.monotonic() - t_start > args.settle:
                os.makedirs(os.path.dirname(os.path.abspath(args.snapshot)), exist_ok=True)
                cv2.imwrite(args.snapshot, gray)
                dets = det.detect(gray)
                cv2.imwrite(os.path.splitext(args.snapshot)[0] + "_tags.png", draw(gray, dets))
                for tg in dets:
                    print(f"[BRIDGE] tag {tg.id}: {np.linalg.norm(tg.t_ct):.3f} m, reprojection {tg.err_px:.2f} px")
                print(f"[BRIDGE] saved {args.snapshot}", flush=True)
                break
            dets = det.detect(gray)
            tag_link.send(out, ("127.0.0.1", args.out_port), t, dets)
            if args.save:
                if writer is None:
                    import imageio
                    os.makedirs(args.save, exist_ok=True)
                    writer = imageio.get_writer(os.path.join(args.save, "camera.mp4"), fps=args.fps, codec="libx264",
                                                quality=7, macro_block_size=8)
                writer.append_data(draw(gray, dets)[:, :, ::-1])
            n += 1
            for tg in dets:
                ids[tg.id] = ids.get(tg.id, 0) + 1
            if time.monotonic() - t0 > 2.0:
                dt = time.monotonic() - t0
                seen = ", ".join(f"{i}:{100 * k / n:.0f}%" for i, k in sorted(ids.items())) or "none"
                print(f"[BRIDGE] {n / dt:.1f} frames/s, tags seen {seen}", flush=True)
                n, ids, t0 = 0, {}, time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.close()
        if args.launch:
            stop_remote(proc)


TagDetector = TG.TagDetector

if __name__ == "__main__":
    main()
