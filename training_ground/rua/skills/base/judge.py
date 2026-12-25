"""base: reads whether the robot stands at the named station and whether what the hand held at the start is still held.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations


def check_base(inner, ctx: dict) -> dict:
    """base: the robot stands at the named station (any spot on its line) and what the hand held at the start is still held."""
    from rua.isaac import observe as OB

    want = ctx.get("want_station")
    now = getattr(inner, "station", None)
    held0 = ctx.get("held0")
    still = held0 is None or bool(inner.held(held0))
    bs = {}
    try:
        bs = OB.base_state(inner)
    except Exception:  # noqa: BLE001
        bs = {}
    ok = now == want and still
    code = "OK" if ok else ("CARRY_LOST" if not still else "NOT_AT_STATION")
    return {"success": ok, "code": code, "progress": 1.0 if ok else (0.5 if now == want else 0.0), "station": now, "want": want,
            "spot": getattr(inner, "spot", None), "u_m": bs.get("u_m"), "z_m": bs.get("z_m"), "v_m": bs.get("v_m"),
            "held_at_start": held0, "still_held": still if held0 else None}


def check(inner, ctx: dict):
    return check_base(inner, ctx)
