"""regulator: the valve's measure on the adjusting knob."""
from __future__ import annotations

from rua.skills import _reward as RW
from rua.skills.valve.reward import turned


@RW.judged("regulator")
def phi(inner, ctx, r):
    return turned(inner, ctx, r)
