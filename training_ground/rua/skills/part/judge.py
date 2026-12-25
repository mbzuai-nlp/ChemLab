"""part: reads an instrument's moving part (tray, lift, basket, converter, rotor) on its joint against the asked value
(the door pack's rule).

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

from rua.skills.door.judge import check_door


def check_part(inner, ctx: dict) -> dict:
    """part / knob: an instrument's moving part (tray, lift, basket, converter, rotor, knob) at the asked joint value: the door rule."""
    r = check_door(inner, ctx)
    if r["code"] in ("DOOR_SHORT", "DOOR_OVER"):
        r["code"] = "PART_OVER" if r["code"] == "DOOR_OVER" else "PART_SHORT"
    return r


def check(inner, ctx: dict):
    return check_part(inner, ctx)
