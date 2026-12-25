"""regulator: reads how far the cylinder head's regulator knob turned on its joint since the step began, in the asked
sense (the valve pack's judge).

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

from rua.skills.valve.judge import check_turn_part

from . import pressure as PR


def check(inner, ctx: dict):
    r = check_turn_part(inner, ctx)
    return PR.judge(inner, ctx, r) if PR.MODE else r                 # HOST2_REG_PRESSURE: the reading, not the 72 deg
