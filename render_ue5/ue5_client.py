"""Client of the UE5 render server (unreal/ue_render_server.py): body poses in, colour and depth pictures out.

    from ue5_client import Ue5Frames
    pics = Ue5Frames().render(packet)      # {camera: {"rgb": uint8 (H, W, 3), "depth": uint16 mm (H, W), "K": 3x3}}

    python ue5_client.py EXPORT_DIR/export.json --out pictures      one request, saved as PNG (needs Pillow)

packet: {"step_id": int, "t_sim_s": s, "frame": "world", "bodies": [{"name", "usd_path", "pose": [x, y, z, qx, qy, qz, qw]}],
"joints": {}, "cameras": {name: {"K", "width", "height", "T_world2c"}}}, metres, Z up (export_from_usd.packet() makes one).  The
server does every conversion to Unreal's units and axes.  It listens on 127.0.0.1:18990 of its own machine; from another machine open a
tunnel first:   ssh -N -L 18990:127.0.0.1:18990 USER@RENDER_MACHINE
CHEMLAB_UE5_HOST / CHEMLAB_UE5_PORT change the address.  Messages: clrb_protocol.py; a reply always carries the step it belongs to, and
a picture of another step is refused.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import socket
import time

import numpy as np

import clrb_protocol as P

PROTO = "chemlab_frames_v1"
FORMATS = ("jpeg", "png", "raw")
DEPTH_FORMATS = ("png16", "raw16")


PACKET_KEYS = ("step_id", "t_sim_s", "frame", "bodies", "joints", "cameras")
CAMERA_KEYS = ("K", "width", "height")


class FrameError(RuntimeError):
    """The renderer could not deliver pictures (connection, wrong step, bad reply)."""


def check_packet(packet: dict) -> dict:
    """The pose packet checked; returns it.  Raises ValueError on a malformed packet."""
    if not isinstance(packet, dict):
        raise ValueError("pose packet must be a dict")
    missing = [k for k in PACKET_KEYS if k not in packet]
    if missing:
        raise ValueError("pose packet misses %s" % missing)
    if packet["frame"] != "world":
        raise ValueError("pose packet frame must be 'world', got %r" % packet["frame"])
    names = set()
    for b in packet["bodies"]:
        if not isinstance(b, dict) or not isinstance(b.get("name"), str) or b["name"] in names:
            raise ValueError("every body needs a unique name: %r" % (b,))
        names.add(b["name"])
        pose = b.get("pose")
        if not (isinstance(pose, (list, tuple)) and len(pose) == 7 and all(np.isfinite(float(v)) for v in pose)):
            raise ValueError("body %s: pose must be 7 finite numbers [x, y, z, qx, qy, qz, qw]" % b["name"])
        qn = float(np.linalg.norm(np.asarray(pose[3:], dtype=np.float64)))
        if abs(qn - 1.0) > 1e-3:
            raise ValueError("body %s: quaternion (x, y, z, w) is not unit (|q| = %.4f)" % (b["name"], qn))
    if not isinstance(packet["joints"], dict):
        raise ValueError("pose packet joints must be {articulation: {joint: pos}}")
    check_cameras(packet["cameras"], need_pose_key="T_world2c")
    return packet


def check_cameras(cameras: dict, need_pose_key: str | None = None) -> dict:
    """Camera geometry {name: {K 3x3, width, height, [T_world2c | T_w2c] 4x4}}; returns it.  Raises ValueError."""
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError("cameras must be a non-empty {name: geometry} dict")
    for name, c in cameras.items():
        if not isinstance(c, dict) or any(k not in c for k in CAMERA_KEYS):
            raise ValueError("camera %s needs %s" % (name, CAMERA_KEYS))
        if np.asarray(c["K"], dtype=np.float64).shape != (3, 3):
            raise ValueError("camera %s: K must be 3x3" % name)
        if int(c["width"]) < 8 or int(c["height"]) < 8:
            raise ValueError("camera %s: width/height must be >= 8" % name)
        if need_pose_key is not None and np.asarray(c.get(need_pose_key), dtype=np.float64).shape != (4, 4):
            raise ValueError("camera %s: %s must be 4x4" % (name, need_pose_key))
    return cameras


def check_frames(frames: dict, cameras: dict) -> dict:
    """The renderer's reply, checked against the camera sizes; returns it.  Raises FrameError."""
    for name, c in cameras.items():
        f = frames.get(name)
        if not isinstance(f, dict) or "rgb" not in f or "depth" not in f:
            raise FrameError("no frame for camera %s" % name)
        h, w = int(c["height"]), int(c["width"])
        rgb = f["rgb"]
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (h, w, 3):
            raise FrameError("camera %s: rgb must be uint8 (%d, %d, 3), got %s %s"
                             % (name, h, w, getattr(rgb, "dtype", type(rgb)), getattr(rgb, "shape", None)))
        d = f["depth"]
        if d is not None and (not isinstance(d, np.ndarray) or d.dtype != np.uint16 or d.shape != (h, w)):
            raise FrameError("camera %s: depth must be None or uint16 mm (%d, %d)" % (name, h, w))
    return frames


def _decode_rgb(blob, fmt, h, w):
    if fmt == "raw":
        a = np.frombuffer(bytes(blob), np.uint8)
        if a.size != h * w * 3:
            raise FrameError("raw rgb blob has %d bytes, expected %d" % (a.size, h * w * 3))
        return a.reshape(h, w, 3).copy()
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(blob))).convert("RGB"), dtype=np.uint8).copy()


def _decode_depth(blob, fmt, h, w):
    if fmt == "raw16":
        a = np.frombuffer(bytes(blob), "<u2")
        if a.size != h * w:
            raise FrameError("raw16 depth blob has %d values, expected %d" % (a.size, h * w))
        return a.reshape(h, w).astype(np.uint16)
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(bytes(blob))), dtype=np.uint16).copy()


class Ue5Frames:
    """One connection to the render server.  depth=False: colour only.  cam_scale={"scene": 2}: twice the width and height for that
    camera (K, width and height of the camera dicts you pass are changed with it)."""

    def __init__(self, host=None, port=None, fmt="raw", quality=90, depth=True, scene="", timeout_s=30.0, cam_scale=None):
        host = host or os.environ.get("CHEMLAB_UE5_HOST") or "127.0.0.1"
        port = port if port is not None else os.environ.get("CHEMLAB_UE5_PORT", "18990")
        if fmt not in FORMATS:
            raise ValueError("fmt must be one of %s" % (FORMATS,))
        self.host, self.port, self.fmt, self.quality = host, int(port), fmt, int(quality)
        self.want_depth, self.scene = bool(depth), scene
        self.timeout_s = float(timeout_s)
        self._conn = self._rx = None
        self._setup_key = None
        self.cam_scale = {k: int(v) for k, v in dict(cam_scale or {}).items() if int(v) != 1}
        self.stats = {"renders": 0, "rtt_ms_last": None}

    # ------------------------------------------------------------ connection
    def _ensure(self):
        if self._conn is not None:
            return
        try:
            conn = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        except OSError as exc:
            raise FrameError("no renderer at %s:%d: %s" % (self.host, self.port, exc)) from exc
        conn.settimeout(self.timeout_s)
        P.tune_socket(conn)
        self._conn, self._rx, self._setup_key = conn, P.Receiver(conn), None

    def _drop(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        self._conn = self._rx = self._setup_key = None

    def _setup(self, packet, cameras):
        names = [b["name"] for b in packet["bodies"]]
        cams = sorted(cameras)
        key = (tuple(names), tuple((c, int(cameras[c]["width"]), int(cameras[c]["height"]), np.asarray(cameras[c]["K"], float).tobytes())
                                   for c in cams))
        if key == self._setup_key:
            return
        meta = {"proto": PROTO, "scene": self.scene, "num_envs": 1, "bodies": names,
                "usd_paths": [b.get("usd_path") for b in packet["bodies"]], "cams": cams,
                "cameras": {c: {"K": np.asarray(cameras[c]["K"], float).tolist(), "width": int(cameras[c]["width"]),
                                "height": int(cameras[c]["height"])} for c in cams},
                "format": self.fmt, "quality": self.quality, "depth": self.want_depth, "quat": "xyzw",
                "frame": "world", "dtype": "float32"}
        P.send_msg(self._conn, P.SETUP, 0, meta)
        self._setup_key = key

    # ------------------------------------------------------------ render
    def render(self, packet: dict, cameras: dict | None = None) -> dict:
        """cameras default: the packet's own camera geometry."""
        check_packet(packet)
        cameras = check_cameras(cameras or packet["cameras"])
        for c, f in self.cam_scale.items():
            g = cameras.get(c)
            if g is not None and g.get("_scaled") is None:
                K = np.asarray(g["K"], float).copy()
                K[:2, :] *= f
                g["K"] = K.tolist() if isinstance(g["K"], list) else K
                g["width"], g["height"], g["_scaled"] = int(g["width"]) * f, int(g["height"]) * f, f
        try:
            step = int(packet["step_id"])
        except (TypeError, ValueError) as exc:
            raise ValueError("step_id must be an integer for the CLRB header, got %r" % (packet["step_id"],)) from exc
        self._ensure()
        try:
            self._setup(packet, cameras)
            poses = np.asarray([b["pose"] for b in packet["bodies"]], dtype="<f4").reshape(1, -1, 7)
            pc = packet["cameras"]
            meta = {"step": step, "env_lo": 0, "env_hi": 1, "n_bodies": int(poses.shape[1]), "dtype": "float32",
                    "t_sim_s": packet.get("t_sim_s"), "joints": packet["joints"],
                    "cam_poses": {c: np.asarray(pc[c]["T_world2c"], float).tolist() for c in sorted(cameras) if c in pc}}
            t0 = time.perf_counter()
            P.send_msg(self._conn, P.POSES, step, meta, poses.tobytes())
            m = self._rx.recv()
            rtt = (time.perf_counter() - t0) * 1e3
        except (OSError, ConnectionError, ValueError) as exc:
            self._drop()
            raise FrameError("the link to the renderer failed: %s" % exc) from exc
        if m.type == P.CTRL:
            if m.meta.get("cmd") == "error":          # the renderer refused this request (bad K, unknown camera, ...); link stays up
                raise FrameError("the renderer refused step %s: %s" % (step, m.meta.get("error")))
            self._drop()
            raise FrameError("the renderer closed the link: %s" % m.meta)
        if m.type != P.IMAGES or m.step != step or m.meta.get("step", step) != step:
            self._drop()                        # out of sync: never pair frames with the wrong state
            raise FrameError("the renderer replied type %s step %s to step %s" % (m.type, m.step, step))
        out = self._decode(m, cameras)
        self.stats["renders"] += 1
        self.stats["rtt_ms_last"] = round(rtt, 2)
        self.stats["renderer_last"] = {k: m.meta.get(k) for k in ("render_ms", "pose_ms", "n_unknown_bodies", "unknown_bodies", "scene", "ev", "light", "rss_mb")
                                       if k in m.meta}
        return check_frames(out, cameras)

    def _decode(self, m, cameras):
        meta = m.meta
        cams = list(meta.get("cams") or [])
        if sorted(cams) != sorted(cameras):
            raise FrameError("renderer sent cameras %s, asked for %s" % (cams, sorted(cameras)))
        fmt, dfmt = meta.get("format", self.fmt), meta.get("depth_format")
        if fmt not in FORMATS or (dfmt is not None and dfmt not in DEPTH_FORMATS):
            raise FrameError("renderer format %r / depth_format %r not understood" % (fmt, dfmt))
        blobs = P.split_images(meta, m.body)
        if len(blobs) != len(cams) * (2 if dfmt else 1):
            raise FrameError("renderer sent %d blobs for %d cameras (depth %s)" % (len(blobs), len(cams), dfmt))
        out = {}
        for i, c in enumerate(cams):
            h, w = int(cameras[c]["height"]), int(cameras[c]["width"])
            depth = _decode_depth(blobs[len(cams) + i], dfmt, h, w) if dfmt else None
            out[c] = {"rgb": _decode_rgb(blobs[i], fmt, h, w), "depth": depth, "K": np.asarray(cameras[c]["K"], float).tolist()}
        return out

    def close(self) -> None:
        if self._conn is not None:
            try:
                P.send_msg(self._conn, P.CTRL, 0, {"cmd": "bye"})
            except OSError:
                pass
        self._drop()


def main():
    ap = argparse.ArgumentParser(description="Ask the UE5 render server for one set of pictures and save them as PNG.")
    ap.add_argument("export", help="export.json of export_from_usd.py")
    ap.add_argument("--out", default="pictures")
    ap.add_argument("--dry-run", action="store_true", help="check the file and print what would be asked; no renderer needed")
    a = ap.parse_args()
    with open(a.export) as fh:
        pk = check_packet(json.load(fh)["pose_packet"])
    cams = {k: "%dx%d" % (c["width"], c["height"]) for k, c in pk["cameras"].items()}
    if a.dry_run:
        print("%d bodies, cameras %s: ok" % (len(pk["bodies"]), cams))
        return
    from PIL import Image
    f = Ue5Frames()
    try:
        out = f.render(pk)
    except FrameError as exc:
        hint = "  Start it with `unreal/ue.sh serve NAME`, or open the tunnel to its machine." if str(exc).startswith("no renderer") else ""
        raise SystemExit("%s.%s" % (exc, hint))
    f.close()
    os.makedirs(a.out, exist_ok=True)
    for k, v in out.items():
        Image.fromarray(v["rgb"]).save(os.path.join(a.out, k + ".png"))
        if v["depth"] is not None:
            Image.fromarray(v["depth"]).save(os.path.join(a.out, k + "_depth_mm.png"))
    print("%s -> %s (%.0f ms)" % (cams, a.out, f.stats["rtt_ms_last"]))


if __name__ == "__main__":
    main()
