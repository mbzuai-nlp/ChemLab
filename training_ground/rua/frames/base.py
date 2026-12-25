"""B4: the frame-provider interface and the checks every provider shares (CONTRACT.md section 4).

A FrameProvider turns one pose packet (``/rua/observe -> pose_packet``, world frame, quaternions x y z w) plus the host's
camera geometry (``/rua/observe -> cameras``: ``{name: {K, T_w2c, T_world2c, width, height}}``) into images:

    render(packet, cameras) -> {cam: {"rgb": uint8 (H, W, 3), "depth": uint16 mm (H, W) | None}}

``real`` says whether the pixels show the scene.  Only ``real`` providers may feed the detector (rua.perception); rows made
with a provider that is not real are plumbing rows (rua.rows.make_row).  Numpy only.
"""
from __future__ import annotations

import numpy as np

PACKET_KEYS = ("step_id", "t_sim_s", "frame", "bodies", "joints", "cameras")
CAMERA_KEYS = ("K", "width", "height")


class FrameError(RuntimeError):
    """The renderer could not deliver frames (connection, step mismatch, bad reply).  Infrastructure, never scored."""


def check_packet(packet: dict) -> dict:
    """The pose packet of CONTRACT section 4, checked; returns it.  Raises ValueError on a malformed packet."""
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
    """A provider's reply, checked against the camera sizes; returns it.  Raises FrameError (the provider's fault)."""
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


class FrameProvider:
    """Base class.  mode: 'placeholder', or the name of a provider of your own; real: the pixels show the scene."""
    mode: str = ""
    real: bool = False
    tested_against_renderer: bool = False      # True only once a provider has been run against its real renderer

    def render(self, packet: dict, cameras: dict) -> dict:
        raise NotImplementedError

    def info(self) -> dict:
        return {"mode": self.mode, "real": self.real, "tested_against_renderer": self.tested_against_renderer}

    def close(self) -> None:
        pass
