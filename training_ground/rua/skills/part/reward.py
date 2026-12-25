"""part (tray, lift, basket, converter, rotor): the door's measure on the part's own joint."""
from __future__ import annotations

from rua.skills import _reward as RW


@RW.judged("part")
def phi(inner, ctx, r):
    return RW.joint_phi(inner, ctx, r)
