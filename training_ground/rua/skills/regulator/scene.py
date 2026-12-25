"""What the scene sets up when a regulator step starts: the same as for valve (rua/skills/valve/scene.py), with the class 'regulator'."""
from __future__ import annotations

from ..valve.scene import _begin


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('regulator', sess, ctx, cid, own, plan, args)
    from .pressure import bar_of                                 # 12-24 an earlier check

    ctx["reg_bar"] = bar_of(args)
