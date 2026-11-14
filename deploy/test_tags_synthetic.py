"""Check go2_deploy.tags on synthetic RealSense images of the printed tags at known poses (no robot needed).

Each case puts a tag on a box lid or on the floor, renders what the RGB camera sees (640x480, assumed
intrinsics, 1280x720) with the robot standing at a given height and pitch, adds blur and noise, and compares the
recovered box or goal pose with the truth.

    ~/unitree/.venv/bin/python test_tags_synthetic.py
"""

import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from go2_deploy import tags as T  # noqa: E402

# D435i RGB at 1280x720: ~69 x 42 deg (assumed intrinsics until the real ones are read from the camera)
K = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]])
W, H = 1280, 720
PNG = os.path.join(HERE, "..", "docs", "apriltags", "tag36h11_id{:05d}.png")


def tag_texture(i):
    """Printed tag image and the pixel corners of its black square (TL, TR, BR, BL)."""
    img = cv2.imread(PNG.format(i), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img < 128)
    x0, x1, y0 = xs.min(), xs.max() + 1, ys.min()
    y1 = y0 + (x1 - x0)  # the black square; the caption below it is also black
    pad = (x1 - x0) // 4  # white margin around the black square (2-3 cm on paper)
    canvas = np.full((img.shape[0] + 2 * pad, img.shape[1] + 2 * pad), 255, np.uint8)
    canvas[pad:pad + img.shape[0], pad:pad + img.shape[1]] = img
    return canvas, np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64) + pad


def render(i, p_w, yaw_w, base_h, pitch, rng):
    """Image of tag ``i`` lying flat at world p_w with its +y axis at yaw_w; robot base at (0, 0, base_h), yaw 0."""
    s = T.TAG_SIZE[i] / 2
    c, sn = math.cos(yaw_w), math.sin(yaw_w)
    ay = np.array([c, sn, 0.0])  # tag +y (toward the caption) along yaw_w
    ax = np.array([sn, -c, 0.0])  # tag +x: +y rotated by -90 deg (to the right seen from above)
    corners_w = [p_w + u * s * ax + v * s * ay for u, v in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    R_wb = T.rot_y(pitch)  # yaw 0, roll 0
    R_bc = T.camera_to_body()
    pts = []
    for q in corners_w:
        q_b = R_wb.T @ (q - np.array([0.0, 0.0, base_h]))
        q_c = R_bc.T @ (q_b - T.CAM_POS_B)
        if q_c[2] <= 0.05:
            return None
        pts.append(K @ q_c / q_c[2])
    pts = np.array(pts)[:, :2]
    tex, src = tag_texture(i)
    Hm = cv2.getPerspectiveTransform(src.astype(np.float32), pts.astype(np.float32))
    bg = np.full((H, W), 120, np.uint8)  # gray floor / cardboard
    warped = cv2.warpPerspective(tex, Hm, (W, H), borderValue=0)
    mask = cv2.warpPerspective(np.full(tex.shape, 255, np.uint8), Hm, (W, H), borderValue=0) > 0
    img = np.where(mask, warped, bg).astype(np.float64)
    img = cv2.GaussianBlur(img, (0, 0), 0.8) + rng.normal(0, 4.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), pts


def pitch_quat(pitch):
    return np.array([math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0])


def main():
    rng = np.random.default_rng(0)
    det = T.TagDetector(K)
    # (name, tag id, x, y, yaw [deg], base height, pitch [deg]); lid tags at the box height, floor tags at 0
    cases = [
        ("caja grande a 1.0 m", 0, 1.00, 0.00, 0, 0.27, 0),
        ("caja grande a 0.7 m, girada 30", 0, 0.70, -0.10, 30, 0.27, 0),
        ("caja grande empujando", 0, 0.62, 0.02, -8, 0.19, 6),
        ("caja chica a 1.3 m", 1, 1.30, 0.20, 0, 0.27, 0),
        ("caja chica empujando", 1, 0.48, 0.00, 5, 0.18, 6),
        ("META a 2.0 m", 3, 2.00, 0.30, 0, 0.27, 0),
        ("META a 1.2 m de lado", 3, 1.20, 0.60, 20, 0.27, 0),
        ("HOME a 1.0 m", 2, 1.00, -0.50, 0, 0.27, 0),
    ]
    print(f"{'caso':32s} | detectado | error x, y [cm] | error yaw [deg] | reproy. [px] | lado del tag [px]")
    for name, i, x, y, yaw, h, pitch in cases:
        z = T.BOX_TAGS[i][2] if i in T.BOX_TAGS else 0.0
        r = render(i, np.array([x, y, z]), math.radians(yaw), h, math.radians(pitch), rng)
        if r is None:
            print(f"{name:32s} | fuera de la imagen")
            continue
        img, pts = r
        inside = bool(np.all((pts >= 0) & (pts < [W, H])))
        found = [t for t in det.detect(img) if t.id == i]
        side = float(np.linalg.norm(pts[1] - pts[0]))
        if not found:
            print(f"{name:32s} | no ({'dentro' if inside else 'fuera'} de la imagen) | lado {side:.0f} px")
            continue
        t = found[0]
        q = pitch_quat(math.radians(pitch))
        if i == T.GOAL_TAG:
            gx, gy, gyaw = T.goal_pose(t, q)
            ex = x + T.GOAL_TAG_OFFSET * math.sin(math.radians(yaw))
            ey = y - T.GOAL_TAG_OFFSET * math.cos(math.radians(yaw))
            name += " (meta)"
        else:
            gx, gy, gyaw = T.box_pose(t, q)
            ex, ey = x, y
        dyaw = math.degrees((gyaw - math.radians(yaw) + math.pi) % (2 * math.pi) - math.pi)
        print(f"{name:32s} | sí        | {100 * (gx - ex):+5.1f}, {100 * (gy - ey):+5.1f}    | {dyaw:+6.1f}          "
              f"| {t.err_px:.2f}         | {side:.0f}")

    # range: tag straight ahead, robot standing (27 cm) and crouched by the box
    print("\nalcance (tag al frente, robot parado a 27 cm): distancia del robot al tag -> detectado / error cm, deg")
    for i, label in ((1, "tapa caja chica 9 cm"), (0, "tapa caja grande 21 cm"), (3, "piso, META")):
        z = T.BOX_TAGS[i][2] if i in T.BOX_TAGS else 0.0
        row = []
        for d in np.arange(0.4, 3.01, 0.2):
            r = render(i, np.array([d, 0.0, z]), 0.0, 0.27, 0.0, rng)
            hit = [t for t in det.detect(r[0]) if t.id == i] if r is not None else []
            if r is None or not np.all((r[1] >= 0) & (r[1] < [W, H])):
                row.append(f"{d:.1f}:fuera")
            elif not hit:
                row.append(f"{d:.1f}:no")
            else:
                x, y, yw = T.box_pose(hit[0], pitch_quat(0.0))
                row.append(f"{d:.1f}:{100 * math.hypot(x - d, y):.0f}cm/{abs(math.degrees(yw)):.0f}")
        print(f"  {label:24s} " + "  ".join(row))


if __name__ == "__main__":
    main()
