"""Camera frames of the embodied backend.

A card without RT cores (H200, A100) cannot run Isaac's RTX renderer (TiledCamera / Camera, the D405 wrist + D435 scene cameras of
``chemlab_embodied/cameras.py``); real frames need a machine with an RTX card.  Isaac
Lab 3.0's Newton Warp renderer needs Newton physics (NewtonManager model), not our CPU PhysX scene.  So on a machine without one:

* ``placeholder`` (default): a clearly marked stand-in image per camera (grey field, "PLACEHOLDER - NO RENDER ON THIS HOST" banner,
  plus the robot's true state as text: station, held item, EE pose, finger width).  It carries the plumbing (paths, image parts for a
  multimodal model, VLA inputs) end to end; it is NOT a picture of the scene.  Real frames must come from the RTX render path
  (a machine with an RTX card, cameras.add_cameras with --enable_cameras), which plugs in here as another FrameSource.
* ``none``: no frames (look --image answers with NoCamera).

A FrameSource has ``capture(ex, frames_dir, episode_dir, tag, t_lab_s, target=None) -> [Frame]`` (PNG files written under frames_dir,
paths relative to episode_dir) and ``arrays(ex) -> {camera: HxWx3 uint8}`` (VLA input).  Both run on the main (Isaac) thread.
"""
from __future__ import annotations

import os

import numpy as np

CAMERAS = ("scene", "wrist")      # D435 station camera, D405 wrist camera (cameras.py); VLA keys base_0_rgb / left_wrist_0_rgb
PLACEHOLDER = True


def robot_state(ex) -> dict:
    """The robot's true state read from the Isaac scene (what a real frame would show)."""
    out = {}
    try:
        out["station"] = getattr(ex, "station", None)
        out["holding"] = ex.holding() if hasattr(ex, "holding") else None
        if hasattr(ex, "_finger_width"):
            out["finger_width_mm"] = round(1e3 * float(ex._finger_width()), 1)
        from matterix_tasks.chemlab_embodied.scene_builder import ROBOT

        rob = ex.env.scene[ROBOT]
        d = rob.data
        p = getattr(d, "root_link_pos_w")
        p = p.torch if hasattr(p, "torch") else p
        out["base_xyz"] = [round(float(c), 3) for c in p[0][:3]]
    except Exception as exc:  # noqa: BLE001
        out["state_error"] = "%s: %s" % (type(exc).__name__, exc)
    return out


class NoFrames:
    name = "none"

    def capture(self, ex, frames_dir, episode_dir, tag, t_lab_s=None, target=None):
        return []

    def arrays(self, ex):
        return {}


class PlaceholderFrames:
    """Marked stand-in images (module doc)."""
    name = "placeholder"

    def __init__(self, px: int = 224):
        self.px = int(px)

    def _image(self, cam: str, lines: list) -> np.ndarray:
        from PIL import Image, ImageDraw

        im = Image.new("RGB", (self.px, self.px), (96, 96, 96) if cam == "scene" else (72, 72, 88))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, self.px, 30], fill=(170, 20, 20))
        dr.text((4, 2), "PLACEHOLDER - NO RENDER", fill=(255, 255, 255))
        dr.text((4, 15), "ON THIS HOST (%s cam)" % cam, fill=(255, 255, 255))
        y = 36
        for ln in lines:
            dr.text((4, y), str(ln)[:38], fill=(235, 235, 235))
            y += 12
        return np.asarray(im, dtype=np.uint8)

    def arrays(self, ex, target=None):
        st = robot_state(ex)
        lines = ["%s: %s" % (k, v) for k, v in st.items()] + (["target: %s" % target] if target else [])
        return {cam: self._image(cam, lines) for cam in CAMERAS}

    def capture(self, ex, frames_dir, episode_dir, tag, t_lab_s=None, target=None):
        from PIL import Image

        from robot_harness.executors.base import Frame

        out = []
        for cam, arr in self.arrays(ex, target).items():
            fn = os.path.join(frames_dir, "%s_%s.png" % (tag, cam))
            Image.fromarray(arr).save(fn)
            out.append(Frame(path=os.path.relpath(fn, episode_dir), camera=cam, t_lab_s=t_lab_s, width=self.px, height=self.px,
                             note="PLACEHOLDER: no RTX render on this host; real frames come from a machine with an RTX card"))
        return out


def make(kind: str, px: int = 224):
    if kind == "none":
        return NoFrames()
    if kind == "placeholder":
        return PlaceholderFrames(px)
    raise ValueError("frame source %r is not available on this host (have: placeholder, none)" % kind)
