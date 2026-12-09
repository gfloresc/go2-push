"""Live RealSense view on the PC with the AprilTag detections drawn (same exposure and gain as the robot runs).

    python cam_view.py [--fps 15] [--exposure 100] [--gain 128] [--save DIR]    (close the window to quit)

Each tag shows its id, distance and reprojection error; the title bar the frame rate, the detection rate of each
tag over the last second and the image sharpness (variance of the Laplacian: motion blur lowers it).
"""
import argparse
import collections
import os
import time

import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

import tag_bridge as TB
from go2_deploy import tags as TG  # noqa: F401  (TagDetector lives in tag_bridge's imports)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--exposure", type=int, default=100)
    p.add_argument("--gain", type=int, default=128)
    p.add_argument("--port", type=int, default=9872)
    p.add_argument("--save", default=None, help="directory: also record camera.mp4 with the detections")
    a = p.parse_args()
    proc = TB.launch(a.port, "/dev/video4", a.fps, f" --exposure {a.exposure} --gain {a.gain}")
    det, writer, hist = None, None, collections.deque()
    root = tk.Tk()
    root.title("RealSense (close the window to quit)")
    label = tk.Label(root)
    label.pack()
    alive = {"on": True}
    root.protocol("WM_DELETE_WINDOW", lambda: alive.update(on=False))
    try:
        for gray in TB.frames(TB.JETSON.split("@")[1], a.port):
            if not alive["on"]:
                break
            now = time.monotonic()
            if det is None:
                h, w = gray.shape
                det = TB.TagDetector([[920.0, 0, w / 2], [0, 920.0, h / 2], [0, 0, 1]], refine="subpix")  # as on the robot
            dets = det.detect(gray)
            img = TB.draw(gray, dets)
            for tg in dets:
                c = tg.corners.mean(0).astype(int) if hasattr(tg, "corners") else (20, 40)
                cv2.putText(img, f"{np.linalg.norm(tg.t_ct):.2f} m  {tg.err_px:.1f} px", (int(c[0]) - 60, int(c[1]) + 45),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            hist.append((now, {tg.id for tg in dets}))
            while hist and now - hist[0][0] > 1.0:
                hist.popleft()
            n = len(hist)
            rate = {i: sum(i in s for _, s in hist) for i in (10, 11, 12, 13)}
            sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
            text = (f"{n} fps | " + "  ".join(f"{i}:{100 * k / n:.0f}%" for i, k in rate.items())
                    + f" | brightness {gray.mean():.0f} | sharpness {sharp:.0f}")
            cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            photo = ImageTk.PhotoImage(Image.fromarray(cv2.resize(img, (960, 540))[:, :, ::-1]))
            label.configure(image=photo)
            label.image = photo
            root.update()
            if a.save:
                if writer is None:
                    import imageio
                    os.makedirs(a.save, exist_ok=True)
                    writer = imageio.get_writer(os.path.join(a.save, "camera.mp4"), fps=a.fps, codec="libx264",
                                                quality=7, macro_block_size=8)
                writer.append_data(img[:, :, ::-1])
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.close()
        TB.stop_remote(proc)
        root.destroy()


if __name__ == "__main__":
    main()
