"""knob: reads an instrument's knob on its joint against the asked value (the part pack's judge).

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

from rua.skills.part.judge import check_part


def check(inner, ctx: dict):
    return check_part(inner, ctx)
