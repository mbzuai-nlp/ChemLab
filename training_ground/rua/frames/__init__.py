"""B4: frame providers (CONTRACT.md section 4).

  placeholder  marked stand-in images, depth None; the state of this server (cannot render).     real=False
  A provider of real pictures derives from base.FrameProvider and is added in make().

    frames = rua.frames.make("placeholder")
    frames.render(pose_packet, cameras) -> {cam: {"rgb": uint8 (H, W, 3), "depth": uint16 mm (H, W) | None}}
"""
from __future__ import annotations

MODES = ("placeholder",)
_BASE_NAMES = ("FrameError", "FrameProvider", "check_cameras", "check_frames", "check_packet")


def __getattr__(name):            # lazy: `import rua.frames` stays stdlib-only (numpy is imported on first use)
    if name in _BASE_NAMES:
        from rua.frames import base
        return getattr(base, name)
    raise AttributeError(name)


def make(mode: str, **cfg):
    """-> FrameProvider with .mode, .real, .render(packet, cameras) -> {cam: {rgb, depth}}"""
    if mode == "placeholder":
        from rua.frames.placeholder import PlaceholderFrames
        return PlaceholderFrames(**cfg)
    raise ValueError("frame mode %r unknown (have %s)" % (mode, MODES))
