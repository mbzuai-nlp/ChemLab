"""Wire format between a simulator (poses) and a renderer (pictures).

Every message = fixed header + JSON meta + binary body (see design doc section 5b):

    header  <4s B B H q I Q>  magic 'CLRB', version, type, flags, step, meta_len, body_len
    meta    UTF-8 JSON (small: env ids range, formats, timings)
    body    raw bytes

Types:
    SETUP  (simulator -> renderer)   meta: bodies, cams, cameras {name: {K, width, height}}, depth
    POSES  (simulator -> renderer)   meta: step, n_bodies, dtype, cam_poses; body: float32 [1, B, 7]
    IMAGES (renderer -> simulator)   meta: step, cams, format, depth_format, sizes, render_ms; body: the pictures in that order
    CTRL   either way                meta: {"cmd": "info" | "light" | "bye" | "error" | ...}

Standard library only.
"""
from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass

MAGIC = b"CLRB"
VERSION = 1
HDR = struct.Struct("<4sBBHqIQ")

SETUP, RESET, POSES, IMAGES, CTRL = 1, 2, 3, 4, 5
TYPE_NAMES = {SETUP: "setup", RESET: "reset", POSES: "poses", IMAGES: "images", CTRL: "ctrl"}


@dataclass
class Msg:
    type: int
    step: int
    meta: dict
    body: memoryview


def tune_socket(s: socket.socket, buf_bytes: int = 8 << 20) -> None:
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            s.setsockopt(socket.SOL_SOCKET, opt, buf_bytes)
        except OSError:
            pass


def send_msg(s: socket.socket, mtype: int, step: int, meta: dict, body=b"") -> int:
    mb = json.dumps(meta, separators=(",", ":")).encode()
    body = memoryview(body).cast("B") if not isinstance(body, (bytes, bytearray)) else body
    hdr = HDR.pack(MAGIC, VERSION, mtype, 0, step, len(mb), len(body))
    # small parts are joined; the big body is sent as is (no copy)
    s.sendall(hdr + mb)
    if len(body):
        s.sendall(body)
    return HDR.size + len(mb) + len(body)


def _recv_exact(s: socket.socket, n: int, buf: bytearray | None = None) -> memoryview:
    out = buf if buf is not None and len(buf) >= n else bytearray(n)
    mv = memoryview(out)[:n]
    got = 0
    while got < n:
        k = s.recv_into(mv[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed")
        got += k
    return mv


class Receiver:
    """Reuses one body buffer so 13 MB replies do not allocate every round."""

    def __init__(self, s: socket.socket):
        self.s = s
        self.buf = bytearray(16 << 20)

    def recv(self) -> Msg:
        h = bytes(_recv_exact(self.s, HDR.size))
        magic, ver, mtype, _flags, step, mlen, blen = HDR.unpack(h)
        if magic != MAGIC or ver != VERSION:
            raise ValueError(f"bad header {magic!r} v{ver}")
        meta = json.loads(bytes(_recv_exact(self.s, mlen))) if mlen else {}
        if blen > len(self.buf):
            self.buf = bytearray(blen)
        body = _recv_exact(self.s, blen, self.buf) if blen else memoryview(b"")
        return Msg(mtype, step, meta, body)


def split_images(meta: dict, body: memoryview) -> list[memoryview]:
    out, off = [], 0
    for n in meta.get("sizes", []):
        out.append(body[off:off + n])
        off += n
    return out
