"""What the scene sets up when a scrape step starts: the same as for pipette (rua/skills/pipette/scene.py), with the class 'scrape'."""
from __future__ import annotations

from . import bowl as BW
from ..pipette.scene import _begin


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('scrape', sess, ctx, cid, own, plan, args)
    if BW.on() and getattr(sess, "tooluse", None) is not None:        # HOST2_SPOON_BOWL: does the spoon keep its powder on the way
        sess.spill_watch = BW.watch(sess.tooluse)
