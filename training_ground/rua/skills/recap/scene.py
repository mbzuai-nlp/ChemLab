"""What the scene sets up when a recap step starts: the same as for uncap (rua/skills/uncap/scene.py), with the class 'recap'."""
from __future__ import annotations

from ..uncap.scene import _begin


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('recap', sess, ctx, cid, own, plan, args)
