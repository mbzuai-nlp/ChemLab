"""B4: 'placeholder' frames: marked stand-in images, the state of this server (it cannot render).

The H200 server has no RT cores; Isaac's RTX cameras do not render here (robot_harness/envs/embodied/frames.py).  Each
camera gets a grey, diagonally hatched image with a red banner "PLACEHOLDER - NO RENDER" and the camera name, step id and
sim time.  It deliberately draws NOTHING from the packet's bodies (no object poses, no robot pose): the picture must carry
no scene information, so a model can never read the answer off it.  depth is None.  CPU, numpy (+ Pillow for the banner
text when installed; without Pillow the banner is drawn without text).

real = False: every row made with these frames is a plumbing row; the detector refuses them.
"""
from __future__ import annotations

import numpy as np

from rua.frames.base import FrameProvider, check_cameras, check_frames

BANNER = "PLACEHOLDER - NO RENDER"
BG = {"scene": (96, 96, 96), "wrist": (72, 72, 88)}


class PlaceholderFrames(FrameProvider):
    mode = "placeholder"
    real = False
    tested_against_renderer = True          # nothing to test against: it is the stand-in itself

    def _image(self, cam: str, h: int, w: int, lines: list) -> np.ndarray:
        im = np.empty((h, w, 3), np.uint8)
        im[:] = BG.get(cam, (90, 90, 90))
        rr, cc = np.mgrid[0:h, 0:w]
        im[((rr + cc) // 6) % 4 == 0] = (120, 120, 120)          # hatch: obviously not a camera picture
        bh = max(8, min(h // 7, 32))
        im[:bh] = (170, 20, 20)
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return im
        pil = Image.fromarray(im)
        dr = ImageDraw.Draw(pil)
        dr.text((3, 1), BANNER, fill=(255, 255, 255))
        y = bh + 3
        for ln in lines:
            if y > h - 10:
                break
            dr.text((3, y), str(ln)[: max(4, w // 6)], fill=(240, 240, 240))
            y += 12
        return np.asarray(pil, dtype=np.uint8).copy()

    def render(self, packet, cameras: dict) -> dict:
        check_cameras(cameras)
        step = (packet or {}).get("step_id", "?")
        t = (packet or {}).get("t_sim_s")
        out = {}
        for cam, c in cameras.items():
            lines = ["cam: %s" % cam, "step: %s" % step] + (["t_sim: %.2f s" % float(t)] if t is not None else [])
            out[cam] = {"rgb": self._image(cam, int(c["height"]), int(c["width"]), lines), "depth": None}
        return check_frames(out, cameras)
