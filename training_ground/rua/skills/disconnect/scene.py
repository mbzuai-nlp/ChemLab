"""What the scene sets up when a disconnect step starts: the same as for connect (rua/skills/connect/scene.py), with the class 'disconnect'."""
from __future__ import annotations

from ..connect.scene import _begin


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('disconnect', sess, ctx, cid, own, plan, args)
