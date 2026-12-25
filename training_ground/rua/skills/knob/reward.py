"""knob: the door's measure on the knob's own joint."""
from __future__ import annotations

from rua.skills import _reward as RW


@RW.judged("knob")
def phi(inner, ctx, r):
    return RW.joint_phi(inner, ctx, r)
