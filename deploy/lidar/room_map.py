"""2D room map from the Mid-360 and relocalization in it (numpy only: runs on the PC and on the Jetson).

Frames: a cloud is first levelled (its ceiling plane made horizontal), then the band of heights between the floor and
the ceiling (walls, furniture) is projected to the floor plane. The map frame is the levelled LiDAR frame of the
mapping session at its start. Relocalizing a short stationary scan gives the levelled LiDAR pose (x, y, yaw) in it.

    python3 room_map.py build REC.npz MAP.npz [--seconds 15]        map from the first seconds of /cloud_registered
    python3 room_map.py test REC.npz MAP.npz                          relocalize every stop, compare with FAST-LIO
"""
import argparse
import json
import math
import os

import numpy as np

RES = 0.04          # grid cell (m)
BAND = (0.25, 0.35)  # keep points from floor + 0.25 m to ceiling - 0.35 m
SIGMA = 0.06        # likelihood field width (m)


# ----------------------------------------------------------------------------------------------- levelling
def rot_to_z(n):
    """Rotation that takes unit vector n to +z."""
    n = n / np.linalg.norm(n)
    v, c = np.cross(n, [0, 0, 1.0]), n[2]
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def mount_R():
    m = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mount.json")))
    t, r = math.radians(m["tilt_forward_deg"]), math.radians(m["roll_deg"])
    Ry = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return Ry @ Rx  # LiDAR -> body (robot standing level)


def plane_fit(p):
    c = p.mean(0)
    w, v = np.linalg.eigh(np.cov((p - c).T))
    n = v[:, 0]
    return n if n[2] > 0 else -n


def floor_ceiling(z):
    """Floor: densest height near the bottom; ceiling: densest height at least 1.5 m above the floor."""
    edges = np.arange(z.min(), z.max() + 0.05, 0.05)
    hist, edges = np.histogram(z, bins=edges)
    mid = edges[:-1] + 0.025
    low = mid < z.min() + 0.6
    floor = mid[low][np.argmax(hist[low])]
    up = mid > floor + 1.5
    ceiling = mid[up][np.argmax(hist[up])] if up.any() and hist[up].max() > 200 else floor + 2.4
    return floor, ceiling


def level(pts):
    """Rotation R (LiDAR -> levelled) from the ceiling plane, plus floor and ceiling heights in the levelled frame."""
    R = mount_R()
    for _ in range(3):
        q = pts @ R.T
        z = q[:, 2]
        _, zc = floor_ceiling(z)
        ceil = q[np.abs(z - zc) < 0.08]
        if len(ceil) < 200:
            break
        n_l = R.T @ plane_fit(ceil)  # ceiling normal in the LiDAR frame
        R = rot_to_z(n_l)
        # keep the heading of the mount rotation (only tilt is corrected)
        fwd = R @ (mount_R().T @ np.array([1.0, 0, 0]))
        a = math.atan2(fwd[1], fwd[0])
        Rz = np.array([[math.cos(-a), -math.sin(-a), 0], [math.sin(-a), math.cos(-a), 0], [0, 0, 1]])
        R = Rz @ R
    floor, ceiling = floor_ceiling((pts @ R.T)[:, 2])
    return R, floor, ceiling


def band_xy(pts, R, floor, ceiling):
    q = pts @ R.T
    m = (q[:, 2] > floor + BAND[0]) & (q[:, 2] < ceiling - BAND[1])
    return q[m, :2]


# ----------------------------------------------------------------------------------------------- grids
def occupancy(xy, origin, shape):
    ij = np.floor((xy - origin) / RES).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    g = np.zeros(shape, np.float32)
    np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1.0)
    return g


def distance_field(occ):
    """Chamfer distance (m) to the nearest occupied cell."""
    INF = 1e6
    d = np.where(occ > 0, 0.0, INF)
    a, b = 1.0, math.sqrt(2)
    for _ in range(2):
        for i in range(1, d.shape[0]):
            d[i] = np.minimum(d[i], d[i - 1] + a)
            d[i, 1:] = np.minimum(d[i, 1:], d[i - 1, :-1] + b)
            d[i, :-1] = np.minimum(d[i, :-1], d[i - 1, 1:] + b)
        for i in range(d.shape[0] - 2, -1, -1):
            d[i] = np.minimum(d[i], d[i + 1] + a)
            d[i, 1:] = np.minimum(d[i, 1:], d[i + 1, :-1] + b)
            d[i, :-1] = np.minimum(d[i, :-1], d[i + 1, 1:] + b)
        for j in range(1, d.shape[1]):
            d[:, j] = np.minimum(d[:, j], d[:, j - 1] + a)
        for j in range(d.shape[1] - 2, -1, -1):
            d[:, j] = np.minimum(d[:, j], d[:, j + 1] + a)
    return d * RES


def build(rec, seconds, out):
    d = np.load(rec)
    reg = d["reg"]
    pts = reg[reg[:, 0] < reg[0, 0] + seconds, 1:].astype(np.float64)
    R, floor, ceiling = level(pts)
    xy = band_xy(pts, R, floor, ceiling)
    origin = xy.min(0) - 1.0
    shape = tuple(np.ceil((xy.max(0) + 1.0 - origin) / RES).astype(int))
    occ = occupancy(xy, origin, shape)
    occ = (occ >= 3).astype(np.float32)  # drop isolated returns
    dist = distance_field(occ)
    np.savez_compressed(out, R=R, floor=floor, ceiling=ceiling, origin=origin, occ=occ, dist=dist)
    print(f"[MAP] {out}: {shape[0] * RES:.1f} x {shape[1] * RES:.1f} m, floor {floor:+.2f} m, ceiling {ceiling:+.2f} m "
          f"(levelled LiDAR frame), {int(occ.sum())} occupied cells")
    return out


# ----------------------------------------------------------------------------------------------- relocalization
def relocalize(scan_pts, mp, yaw_step=1.0):
    """Pose (x, y, yaw) of the levelled LiDAR frame of a stationary scan in the map frame, and a match score."""
    R, floor, ceiling = level(scan_pts)
    xy = band_xy(scan_pts, R, floor, ceiling)
    if len(xy) > 3000:
        xy = xy[np.random.default_rng(0).choice(len(xy), 3000, replace=False)]
    # coarse search on a 2x coarser likelihood (max-pooled), every 2 deg; the Gauss-Newton refine does the rest
    like = np.exp(-0.5 * (mp["dist"] / (2 * SIGMA)) ** 2)
    H0, W0 = like.shape[0] // 2 * 2, like.shape[1] // 2 * 2
    like = like[:H0, :W0].reshape(H0 // 2, 2, W0 // 2, 2).max(axis=(1, 3))
    res = 2 * RES
    H, Wd = like.shape
    F = np.fft.rfft2(like, s=(2 * H, 2 * Wd))
    best = (-1, None)
    for yaw in np.radians(np.arange(0, 360, 2 * yaw_step)):
        c, s = math.cos(yaw), math.sin(yaw)
        p = xy @ np.array([[c, s], [-s, c]])
        ij = np.floor(p / res).astype(int)
        m = ij.min(0)
        ij -= m
        img = np.zeros((2 * H, 2 * Wd))
        ok = (ij[:, 0] < 2 * H) & (ij[:, 1] < 2 * Wd)
        np.add.at(img, (ij[ok, 0], ij[ok, 1]), 1.0)
        corr = np.fft.irfft2(F * np.conj(np.fft.rfft2(img)), s=(2 * H, 2 * Wd))
        k = np.unravel_index(np.argmax(corr), corr.shape)
        if corr[k] > best[0]:
            sh = np.array([k[0] if k[0] < H else k[0] - 2 * H, k[1] if k[1] < Wd else k[1] - 2 * Wd])
            t = mp["origin"] + (sh - m) * res  # scan cell ij -> map cell ij + sh, and ij = floor(p / res) - m
            best = (corr[k], (yaw, t))
    yaw, t = best[1]
    pose = refine(xy, mp, np.array([t[0], t[1], yaw]))
    score = match_score(xy, mp, pose)
    return pose, score, (R, floor, ceiling)


def field_at(mp, p):
    ij = (p - mp["origin"]) / RES
    i, j = ij[:, 0], ij[:, 1]
    H, Wd = mp["dist"].shape
    i0, j0 = np.clip(np.floor(i).astype(int), 0, H - 2), np.clip(np.floor(j).astype(int), 0, Wd - 2)
    fi, fj = np.clip(i - i0, 0, 1), np.clip(j - j0, 0, 1)
    D = mp["dist"]
    return ((1 - fi) * (1 - fj) * D[i0, j0] + fi * (1 - fj) * D[i0 + 1, j0] + (1 - fi) * fj * D[i0, j0 + 1]
            + fi * fj * D[i0 + 1, j0 + 1])


def transform(xy, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return xy @ np.array([[c, s], [-s, c]]) + pose[:2]


def match_score(xy, mp, pose):
    return float(np.mean(field_at(mp, transform(xy, pose)) < 0.05))


def refine(xy, mp, pose, iters=40):
    """Gauss-Newton on the distance field (robust: Huber-like cut at 0.2 m)."""
    pose = pose.astype(np.float64).copy()
    for _ in range(iters):
        p = transform(xy, pose)
        d = field_at(mp, p)
        e = 0.5 * RES
        gx = (field_at(mp, p + [e, 0]) - field_at(mp, p - [e, 0])) / (2 * e)
        gy = (field_at(mp, p + [0, e]) - field_at(mp, p - [0, e])) / (2 * e)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        dx = -s * xy[:, 0] - c * xy[:, 1]
        dy = c * xy[:, 0] - s * xy[:, 1]
        J = np.stack([gx, gy, gx * dx + gy * dy], 1)
        w = (d < 0.2).astype(float)
        A = (J * w[:, None]).T @ J + 1e-6 * np.eye(3)
        b = (J * w[:, None]).T @ d
        step = np.linalg.solve(A, -b)
        pose += step
        if np.linalg.norm(step[:2]) < 1e-4 and abs(step[2]) < 1e-5:
            break
    return pose


# ----------------------------------------------------------------------------------------------- online (lio_bridge.py)
def rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


class Relocalizer:
    """Keeps the last scans (LiDAR frame) with their FAST-LIO poses and finds the map pose of the FAST-LIO world.

    The scans are brought to the latest LiDAR frame with the odometry, so the robot need not stand still.
    Returns R_mw, p_mw (FAST-LIO world -> map, the map levelled with z up) and the match score."""

    def __init__(self, map_file, keep_s=3.0):
        self.mp = dict(np.load(map_file))
        self.keep, self.scans = keep_s, []

    def add(self, t, pts, R_wl, p_wl):
        self.scans.append((t, pts.astype(np.float64), R_wl, p_wl))
        while self.scans and self.scans[-1][0] - self.scans[0][0] > self.keep:
            self.scans.pop(0)

    def relocalize(self, seconds=2.0):
        if not self.scans:
            return None
        t_end, _, R_last, p_last = self.scans[-1]
        parts = []
        for t, pts, R, p in self.scans:
            if t >= t_end - seconds:
                parts.append(((pts @ R.T + p) - p_last) @ R_last)  # world, then the latest LiDAR frame
        pts = np.concatenate(parts)
        (x, y, yaw), score, (Rs, _, _) = relocalize(pts, self.mp)
        R_ml = rz(yaw) @ Rs
        R_mw = R_ml @ R_last.T
        p_mw = np.array([x, y, 0.0]) - R_mw @ p_last
        return dict(R_mw=R_mw.tolist(), p_mw=p_mw.tolist(), score=score, n=len(pts), lidar_map=[x, y, yaw])


# ----------------------------------------------------------------------------------------------- test on a recording
def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def stops(odom, min_s=3.0, v_max=0.03):
    """Stationary intervals of the FAST-LIO trajectory."""
    t, p = odom[:, 0], odom[:, 1:4]
    back = np.stack([np.interp(t - 0.5, t, p[:, k]) for k in range(3)], 1)
    v = np.linalg.norm(p - back, axis=1) / 0.5
    still = v < v_max
    out, i = [], 0
    while i < len(t):
        if still[i]:
            j = i
            while j < len(t) and still[j]:
                j += 1
            if t[j - 1] - t[i] >= min_s:
                out.append((t[i] + 0.5, t[j - 1] - 0.5))
            i = j
        else:
            i += 1
    return out


def test(rec, map_file):
    d, mp = np.load(rec), dict(np.load(map_file))
    body, odom = d["body"], d["odom"]
    R0 = mp["R"]
    print(f"{'stop':>4} {'t (s)':>12} {'truth x, y, yaw (LIO)':>26} {'reloc x, y, yaw':>26} {'err cm':>7} {'err deg':>7} {'score':>5}")
    for k, (a, b) in enumerate(stops(odom)):
        pts = body[(body[:, 0] > a) & (body[:, 0] < min(b, a + 2.0)), 1:].astype(np.float64)
        if len(pts) < 5000:
            continue
        pose, score, (Rs, _, _) = relocalize(pts, mp)
        # truth: FAST-LIO pose of the LiDAR in the mapping frame, levelled with the map's R
        o = odom[np.argmin(np.abs(odom[:, 0] - 0.5 * (a + b)))]
        Rw = quat_R(o[4:8])
        tr = R0 @ o[1:4]
        fwd = R0 @ Rw @ Rs.T @ np.array([1.0, 0, 0])  # x axis of the scan's levelled frame, in the map frame
        yaw_t = math.atan2(fwd[1], fwd[0])
        e = 100 * math.hypot(pose[0] - tr[0], pose[1] - tr[1])
        ey = math.degrees((pose[2] - yaw_t + math.pi) % (2 * math.pi) - math.pi)
        print(f"{k:4d} {a:5.1f}-{b:5.1f} {tr[0]:8.2f} {tr[1]:8.2f} {math.degrees(yaw_t):8.1f} "
              f"{pose[0]:8.2f} {pose[1]:8.2f} {math.degrees(pose[2]):8.1f} {e:7.1f} {ey:7.1f} {score:5.2f}")


def replay(rec, map_file):
    """The online path on a recording: scans + odometry -> Relocalizer -> map pose of the body (as run_push.py),
    checked against FAST-LIO (world -> map from the mapping start), also while the robot walks."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from go2_deploy.lio_link import body_pose_map
    d = np.load(rec)
    body, odom = d["body"], d["odom"]
    rl = Relocalizer(map_file)
    R0 = rl.mp["R"]  # truth: the mapping session world, levelled
    ts = np.unique(body[:, 0])
    print(f"{'t (s)':>6} {'truth body x, y, yaw':>24} {'reloc body x, y, yaw':>24} {'err cm':>7} {'deg':>6} {'score':>5}")
    nxt = 10.0
    for t in ts:
        o = odom[np.argmin(np.abs(odom[:, 0] - t))]
        rl.add(t, body[body[:, 0] == t, 1:], quat_R(o[4:8]), o[1:4])
        if t >= nxt:
            nxt += 15.0
            r = rl.relocalize()
            R_wl, p_wl = quat_R(o[4:8]), o[1:4]
            est = body_pose_map(np.array(r["R_mw"]), np.array(r["p_mw"]), R_wl, p_wl)
            tru = body_pose_map(R0, np.zeros(3), R_wl, p_wl)
            e = 100 * math.hypot(est[0] - tru[0], est[1] - tru[1])
            ey = math.degrees((est[2] - tru[2] + math.pi) % (2 * math.pi) - math.pi)
            print(f"{t:6.1f} {tru[0]:8.2f} {tru[1]:7.2f} {math.degrees(tru[2]):7.1f} {est[0]:8.2f} {est[1]:7.2f} "
                  f"{math.degrees(est[2]):7.1f} {e:7.1f} {ey:6.1f} {r['score']:5.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "test", "replay"])
    ap.add_argument("rec")
    ap.add_argument("map")
    ap.add_argument("--seconds", type=float, default=15.0)
    a = ap.parse_args()
    {"build": lambda: build(a.rec, a.seconds, a.map), "test": lambda: test(a.rec, a.map),
     "replay": lambda: replay(a.rec, a.map)}[a.cmd]()
