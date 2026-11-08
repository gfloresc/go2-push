"""Grab RealSense Z16 depth through raw V4L2 (no librealsense needed). Runs on the Jetson with the stock python3.

Saves the per-pixel median of N frames in millimetres (0 = invalid)::

    python3 grab_depth.py --dev /dev/video0 --frames 30 --out /tmp/depth.npy

Struct sizes and ioctl numbers are for 64-bit Linux (aarch64 Jetson).
"""

import argparse
import fcntl
import mmap
import os
import select
import struct
import warnings

import numpy as np

BUF = 88  # sizeof(struct v4l2_buffer) on 64-bit


def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("V") << 8) | nr


def _iow(nr, size):
    return (1 << 30) | (size << 16) | (ord("V") << 8) | nr


S_FMT, REQBUFS, QUERYBUF, QBUF, DQBUF = _iowr(5, 208), _iowr(8, 20), _iowr(9, BUF), _iowr(15, BUF), _iowr(17, BUF)
STREAMON, STREAMOFF = _iow(18, 4), _iow(19, 4)


def _buffer(index=0):
    b = bytearray(BUF)
    struct.pack_into("<II", b, 0, index, 1)  # index, V4L2_BUF_TYPE_VIDEO_CAPTURE
    struct.pack_into("<I", b, 60, 1)  # V4L2_MEMORY_MMAP
    return b


def grab(dev, width, height, n_frames, skip=15):
    fd = os.open(dev, os.O_RDWR)
    fmt = bytearray(208)
    struct.pack_into("<I", fmt, 0, 1)
    struct.pack_into("<IIII", fmt, 8, width, height, struct.unpack("<I", b"Z16 ")[0], 1)
    fcntl.ioctl(fd, S_FMT, fmt)
    w, h = struct.unpack_from("<II", fmt, 8)
    req = bytearray(struct.pack("<IIIII", 4, 1, 1, 0, 0))
    fcntl.ioctl(fd, REQBUFS, req)
    maps = []
    for i in range(struct.unpack_from("<I", req)[0]):
        b = _buffer(i)
        fcntl.ioctl(fd, QUERYBUF, b)
        offset, length = struct.unpack_from("<I", b, 64)[0], struct.unpack_from("<I", b, 72)[0]
        maps.append(mmap.mmap(fd, length, mmap.MAP_SHARED, mmap.PROT_READ, offset=offset))
        fcntl.ioctl(fd, QBUF, b)
    fcntl.ioctl(fd, STREAMON, struct.pack("<I", 1))
    frames = []
    try:
        for k in range(n_frames + skip):  # the first frames come before auto-exposure settles
            select.select([fd], [], [], 2.0)
            b = _buffer()
            fcntl.ioctl(fd, DQBUF, b)
            i = struct.unpack_from("<I", b, 0)[0]
            if k >= skip:
                frames.append(np.frombuffer(maps[i][: w * h * 2], np.uint16).reshape(h, w).copy())
            fcntl.ioctl(fd, QBUF, b)
    finally:
        fcntl.ioctl(fd, STREAMOFF, struct.pack("<I", 1))
        os.close(fd)
    d = np.stack(frames).astype(np.float32)
    valid = d > 0
    with warnings.catch_warnings():  # all-invalid pixels
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(valid, d, np.nan), axis=0)
    return np.where(valid.sum(0) > n_frames // 2, np.nan_to_num(med), 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", default="/dev/video0")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--out", default="/tmp/depth.npy")
    args = p.parse_args()
    d = grab(args.dev, args.width, args.height, args.frames)
    np.save(args.out, d)
    print(f"[DEPTH] {args.out}: valid {100 * (d > 0).mean():.0f}%, median {np.median(d[d > 0]):.0f} mm")


if __name__ == "__main__":
    main()
