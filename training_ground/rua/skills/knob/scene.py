"""What the scene sets up when a knob step starts: the same as for part (rua/skills/part/scene.py), with the class 'knob'."""
from __future__ import annotations

from ..part.scene import _begin


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('knob', sess, ctx, cid, own, plan, args)
