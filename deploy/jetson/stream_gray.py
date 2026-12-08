"""Stream the RealSense RGB camera as grayscale frames over TCP (raw V4L2, stock python3 + numpy, no OpenCV).

Runs on the Jetson. Serves one client at a time on PORT (the PC's ``tag_bridge.py`` connects); each frame is the
luma (Y) of the YUYV image, zlib-compressed, and only the newest frame is sent (older queued frames are dropped,
so a slow link lowers the rate instead of adding delay)::

    python3 stream_gray.py --dev /dev/video4 --port 9872            # on the Jetson
    python3 stream_gray.py --fake page.pgm --port 9872             # test source anywhere (a grayscale image)

Packet: b"GRY1", then little-endian uint32 width, height, payload length, then the zlib payload.
Struct sizes and ioctl numbers are for 64-bit Linux (aarch64 Jetson and x86-64).
"""

import argparse
import errno
import fcntl
import mmap
import os
import select
import socket
import struct
import time
import zlib

import numpy as np

BUF = 88  # sizeof(struct v4l2_buffer) on 64-bit


def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord("V") << 8) | nr


def _iow(nr, size):
    return (1 << 30) | (size << 16) | (ord("V") << 8) | nr


S_FMT, REQBUFS, QUERYBUF, QBUF, DQBUF = _iowr(5, 208), _iowr(8, 20), _iowr(9, BUF), _iowr(15, BUF), _iowr(17, BUF)
S_PARM, S_CTRL, QUERYCTRL = _iowr(22, 204), _iowr(28, 8), _iowr(36, 68)
CID_EXPOSURE_AUTO, CID_EXPOSURE_ABS, CID_GAIN = 0x009A0901, 0x009A0902, 0x00980913  # exposure in 100 us units


def set_ctrl(fd, cid, value):
    q = bytearray(68)
    struct.pack_into("<I", q, 0, cid)
    try:
        fcntl.ioctl(fd, QUERYCTRL, q)
        lo, hi, step, default = struct.unpack_from("<iiii", q, 40)
        name = bytes(q[8:40]).split(b"\0")[0].decode()
    except OSError:
        lo = hi = default = None
        name = hex(cid)
    try:
        fcntl.ioctl(fd, S_CTRL, struct.pack("<Ii", cid, value))
        print(f"[CAM] {name} = {value} (range {lo}..{hi}, default {default})", flush=True)
    except OSError as e:
        print(f"[CAM] {name}: could not set {value} ({e}); range {lo}..{hi}", flush=True)
STREAMON, STREAMOFF = _iow(18, 4), _iow(19, 4)


def _buffer(index=0):
    b = bytearray(BUF)
    struct.pack_into("<II", b, 0, index, 1)  # index, V4L2_BUF_TYPE_VIDEO_CAPTURE
    struct.pack_into("<I", b, 60, 1)  # V4L2_MEMORY_MMAP
    return b


class V4L2Gray:
    """YUYV capture; ``latest()`` returns the newest frame's luma, dropping any older queued frames."""

    def __init__(self, dev, width, height, fps, exposure=None, gain=None):
        self.fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
        fmt = bytearray(208)
        struct.pack_into("<I", fmt, 0, 1)
        struct.pack_into("<IIII", fmt, 8, width, height, struct.unpack("<I", b"YUYV")[0], 1)
        fcntl.ioctl(self.fd, S_FMT, fmt)
        self.w, self.h = struct.unpack_from("<II", fmt, 8)
        if struct.unpack_from("<I", fmt, 16)[0] != struct.unpack("<I", b"YUYV")[0]:
            raise RuntimeError(f"{dev} does not give YUYV")
        parm = bytearray(204)
        struct.pack_into("<IIIII", parm, 0, 1, 0, 0, 1, fps)  # type, capability, capturemode, timeperframe 1/fps
        try:
            fcntl.ioctl(self.fd, S_PARM, parm)
        except OSError:
            pass
        if exposure is not None:  # fixed short exposure: no motion blur while walking
            set_ctrl(self.fd, CID_EXPOSURE_AUTO, 1)  # V4L2_EXPOSURE_MANUAL
            set_ctrl(self.fd, CID_EXPOSURE_ABS, exposure)
        if gain is not None:
            set_ctrl(self.fd, CID_GAIN, gain)
        req = bytearray(struct.pack("<IIIII", 4, 1, 1, 0, 0))
        fcntl.ioctl(self.fd, REQBUFS, req)
        self.maps = []
        for i in range(struct.unpack_from("<I", req)[0]):
            b = _buffer(i)
            fcntl.ioctl(self.fd, QUERYBUF, b)
            offset, length = struct.unpack_from("<I", b, 64)[0], struct.unpack_from("<I", b, 72)[0]
            self.maps.append(mmap.mmap(self.fd, length, mmap.MAP_SHARED, mmap.PROT_READ, offset=offset))
            fcntl.ioctl(self.fd, QBUF, b)
        fcntl.ioctl(self.fd, STREAMON, struct.pack("<I", 1))

    def latest(self, timeout=2.0):
        if not select.select([self.fd], [], [], timeout)[0]:
            raise TimeoutError("no camera frame")
        frame = None
        while True:
            b = _buffer()
            try:
                fcntl.ioctl(self.fd, DQBUF, b)
            except OSError as e:
                if e.errno == errno.EAGAIN:
                    return frame
                raise
            i = struct.unpack_from("<I", b, 0)[0]
            frame = np.frombuffer(self.maps[i][: self.w * self.h * 2], np.uint8)[0::2].reshape(self.h, self.w).copy()
            fcntl.ioctl(self.fd, QBUF, b)

    def close(self):
        fcntl.ioctl(self.fd, STREAMOFF, struct.pack("<I", 1))
        os.close(self.fd)


class FakeGray:
    def __init__(self, path, fps):
        with open(path, "rb") as f:  # binary PGM (P5)
            data = f.read()
        parts = data.split(maxsplit=4)
        assert parts[0] == b"P5", "fake source must be a binary PGM"
        self.w, self.h = int(parts[1]), int(parts[2])
        self.img = np.frombuffer(parts[4][: self.w * self.h], np.uint8).reshape(self.h, self.w)
        self.dt, self.t = 1.0 / fps, time.monotonic()

    def latest(self, timeout=2.0):
        self.t += self.dt
        time.sleep(max(self.t - time.monotonic(), 0.0))
        return self.img

    def close(self):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dev", default="/dev/video4")
    p.add_argument("--fake", default=None, help="binary PGM to send instead of the camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=15, help="camera rate; the stream sends the newest frame")
    p.add_argument("--port", type=int, default=9872)
    p.add_argument("--level", type=int, default=1, help="zlib level")
    p.add_argument("--exposure", type=int, default=None, help="manual exposure [100 us units]; default auto")
    p.add_argument("--gain", type=int, default=None)
    args = p.parse_args()
    cam = FakeGray(args.fake, args.fps) if args.fake else V4L2Gray(args.dev, args.width, args.height, args.fps, args.exposure, args.gain)
    print(f"[CAM] {cam.w}x{cam.h}, serving on port {args.port}", flush=True)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(1)
    try:
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[CAM] client {addr[0]}", flush=True)
            n, t0 = 0, time.monotonic()
            try:
                while True:
                    img = cam.latest()
                    if img is None:
                        continue
                    z = zlib.compress(np.ascontiguousarray(img).tobytes(), args.level)
                    conn.sendall(b"GRY1" + struct.pack("<III", img.shape[1], img.shape[0], len(z)) + z)
                    n += 1
                    if time.monotonic() - t0 > 10.0:
                        print(f"[CAM] {n / (time.monotonic() - t0):.1f} frames/s, {len(z) / 1e3:.0f} kB/frame", flush=True)
                        n, t0 = 0, time.monotonic()
            except (BrokenPipeError, ConnectionResetError):
                print("[CAM] client left", flush=True)
            finally:
                conn.close()
    finally:
        cam.close()


if __name__ == "__main__":
    main()
