"""AprilTags (tag36h11) seen by the RealSense RGB camera: box and goal poses in the robot yaw frame.

Tags (docs/apriltags, docs/montaje): ID 0 on the lid of the 52x31x21 box, ID 1 on the 23x23x9 box (black square
12 cm), ID 2 HOME and ID 3 GOAL on the floor (15 cm). Every tag is laid with its printed caption (top of the sheet)
away from the robot, so the tag +y axis (toward the caption) is the push direction: it is the box x axis (the
52 cm side of box 0) and the goal yaw. The goal centre is 0.60 m to the right of the ID 3 centre (tag +x).

Frames: OpenCV optical (x right, y down, z forward); tag (x right, y toward the caption, z out of the paper; OpenCV's
tag36h11 corner order is rotated 180 deg from the printed images, checked on docs/apriltags/*.png);
body (x forward, y left, z up); yaw frame = body without roll and pitch (from the IMU), as in training.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

TAG_SIZE = {0: 0.12, 1: 0.12, 2: 0.15, 3: 0.15, 4: 0.12, 5: 0.12, 6: 0.12}  # black square side [m]
BOX_TAGS = {0: (0.52, 0.31, 0.21), 1: (0.23, 0.23, 0.09),  # tag id -> box size
            4: (0.30, 0.20, 0.12), 5: (0.40, 0.30, 0.15), 6: (0.35, 0.25, 0.25)}  # 4-6: test boxes for the MuJoCo sim

# Corner lid tags (stage 3m): four 8 cm tags per lid, one per corner, their centres CORNER_INSET in from both lid edges
# (1 cm white margin, 2 mm to the edge), all laid like the centre tag (caption away from the robot). The head hides a
# centre tag while pushing; one of the far corners stays in view (MuJoCo logs: 73-77% of the covered time vs 9-19%).
# Tag ids base + 0..3 at box-frame corners (+x +y), (+x -y), (-x +y), (-x -y); x = push direction, y = left.
CORNER_TAG, CORNER_INSET = 0.08, 0.052
SHEET_TAG_OFFSET = (0.085, 0.053)  # "sheet" layout: tag centres at (+-x, +-y) from the lid centre [m]
CORNER_BASE = {0: 20, 1: 10, 4: 30, 5: 40, 6: 50}  # centre tag id of the box -> first corner tag id
TAG_SIZE.update({b + k: CORNER_TAG for b in CORNER_BASE.values() for k in range(4)})


def lid_tags(size, layout="center"):
    """{tag id: (x, y) of its centre in the box frame} for a box of ``size``; None if the box has no tags.

    ``layout`` "center": the 12 cm tag at the lid centre. "corners": the four corner tags, plus the centre tag when it
    fits between them (the 52 x 31 box).
    """
    centre = next((i for i, sz in BOX_TAGS.items() if np.allclose(sz, size[:3])), None)
    if centre is None:
        return None
    if layout == "center":
        return {centre: (0.0, 0.0)}
    if layout == "sheet":
        # the four corner tags printed on one letter sheet taped at the lid centre, its long side along the box x
        # (docs/apriltags/imprimir_hoja.py): for lids too big to tape single tags at their corners
        sx, sy = SHEET_TAG_OFFSET
        return {CORNER_BASE[centre] + k: (a * sx, b * sy) for k, (a, b) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))}
    ox, oy = max(size[0] / 2 - CORNER_INSET, 0.0), max(size[1] / 2 - CORNER_INSET, 0.0)
    out = {CORNER_BASE[centre] + k: (sx * ox, sy * oy) for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))}
    if ox - CORNER_TAG / 2 - 0.01 > TAG_SIZE[centre] / 2 + 0.02:  # the centre sheet fits between the corner sheets
        out[centre] = (0.0, 0.0)
    return out
HOME_TAG, GOAL_TAG = 2, 3
GOAL_TAG_OFFSET = 0.60  # goal centre to the right of the GOAL tag [m]

# RealSense RGB lens in the body frame: CAM_X/CAM_Z as in training (go2_deploy.config), the RGB lens is at the
# left end of the D435i (~3 cm left of the body centre line). Tilt: recalibrate (calib_realsense_tilt.py).
CAM_POS_B = np.array([0.213, 0.03, 0.18])
CAM_TILT = math.radians(32.2)  # nose-down tilt of the optical axis relative to the body
_OPT_TO_BODY = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # level camera


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def camera_to_body(tilt=CAM_TILT, roll=0.0):
    """Rotation optical -> body for a camera pitched down by ``tilt`` (and rolled by ``roll``) [rad]."""
    c, s = math.cos(roll), math.sin(roll)
    about_optical_axis = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rot_y(tilt) @ _OPT_TO_BODY @ about_optical_axis


def quat_to_matrix(q_wxyz):
    w, x, y, z = q_wxyz
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def tilt_matrix(q_wxyz):
    """Body -> yaw frame: the IMU orientation with its yaw removed (roll and pitch only)."""
    R = quat_to_matrix(q_wxyz)
    yaw = math.atan2(R[1, 0], R[0, 0])
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R


@dataclass
class Tag:
    id: int
    R_ct: np.ndarray  # tag -> optical rotation
    t_ct: np.ndarray  # tag centre in the optical frame [m]
    err_px: float  # mean reprojection error of the 4 corners
    corners: np.ndarray  # 4x2 pixels: top-left, top-right, bottom-right, bottom-left of the black square


REFINE = {"apriltag": cv2.aruco.CORNER_REFINE_APRILTAG,  # most precise, ~10x slower (Jetson: ~200 ms per 1280x720 frame)
          "subpix": cv2.aruco.CORNER_REFINE_SUBPIX}  # Jetson ~20-40 ms; same pose within 3 mm and 0.2 deg on real frames


class TagDetector:
    def __init__(self, K, dist=None, sizes=None, refine="apriltag"):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64)
        self.sizes = TAG_SIZE if sizes is None else sizes
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = REFINE[refine]
        # box at the head: its tags fill a quarter of the image and run into the bottom edge. Threshold windows up
        # to 53 px (default 23) and no border margin: in real pushes (recorded frames) a tag was found in 77% of
        # the frames instead of 66%, with 58% more tags, for ~15% more time; far tags unchanged
        params.adaptiveThreshWinSizeMin, params.adaptiveThreshWinSizeMax, params.adaptiveThreshWinSizeStep = 3, 53, 25
        params.minDistanceToBorder = 0
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)

    def detect(self, gray):
        """Tags with a known size in a grayscale image, with their pose (IPPE for squares)."""
        corners, ids, _ = self.detector.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            s = self.sizes.get(int(i))
            if s is None:
                continue
            h = s / 2
            obj = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
            img = c.reshape(4, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            proj = cv2.projectPoints(obj, rvec, tvec, self.K, self.dist)[0].reshape(4, 2)
            out.append(Tag(int(i), cv2.Rodrigues(rvec)[0], tvec.ravel(), float(np.linalg.norm(proj - img, axis=1).mean()), img))
        return out


def tag_in_yaw_frame(tag, imu_quat_wxyz, tilt=CAM_TILT, roll=0.0, cam_pos_b=CAM_POS_B):
    """Tag centre (x, y, z) [m] and its x and y axes in the robot yaw frame (origin at the base)."""
    R_bc = camera_to_body(tilt, roll)
    T = tilt_matrix(imu_quat_wxyz)
    p = T @ (cam_pos_b + R_bc @ tag.t_ct)
    axes = T @ R_bc @ tag.R_ct
    return p, -axes[:, 0], -axes[:, 1]  # OpenCV's tag axes are rotated 180 deg from the printed ones


def planar(p, x_axis, y_axis):
    """(x, y, yaw of the tag +y axis) on the floor plane."""
    return float(p[0]), float(p[1]), math.atan2(y_axis[1], y_axis[0])


def box_pose(tag, imu_quat_wxyz, offset=(0.0, 0.0), **kw):
    """Box (x, y, yaw) in the yaw frame from a tag on its lid, its centre at ``offset`` (x, y) in the box frame."""
    x, y, yaw = planar(*tag_in_yaw_frame(tag, imu_quat_wxyz, **kw))
    c, s = math.cos(yaw), math.sin(yaw)
    return x - c * offset[0] + s * offset[1], y - s * offset[0] - c * offset[1], yaw


def goal_pose(tag, imu_quat_wxyz, **kw):
    """Goal (x, y, yaw) in the yaw frame from the GOAL floor tag: 0.60 m along the tag +x axis."""
    p, xa, ya = tag_in_yaw_frame(tag, imu_quat_wxyz, **kw)
    xa = xa[:2] / max(np.linalg.norm(xa[:2]), 1e-9)
    return float(p[0] + GOAL_TAG_OFFSET * xa[0]), float(p[1] + GOAL_TAG_OFFSET * xa[1]), math.atan2(ya[1], ya[0])
