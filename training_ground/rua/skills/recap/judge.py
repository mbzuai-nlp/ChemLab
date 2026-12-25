"""recap: reads whether the cap is on the container's thread again and the container stands where it stood, upright and
out of the hand.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

from rua.isaac.checks import TIP_KNOCK_DEG, scene_name
from rua.skills import _on_its_own as OO
from rua.skills import _recap_spill as RS
from rua.skills._in_hand import still_in_hand
from rua.skills.uncap.judge import _cap_state, _container_kept, turned_here


def check_recap(inner, ctx: dict) -> dict:
    """recap: the cap is on the container's thread again (ScrewCap 'on'), the container stands where it stood, upright, out of the hand."""
    n = scene_name(inner, ctx["container"])
    cs = _cap_state(inner, n)
    kept = _container_kept(inner, n, ctx)
    cs["turned_on_here"] = turned_here(inner, n, ctx, "closed")
    says = None
    sp = RS.spill(inner, n, ctx)            # HOST2_RECAP_SPILL: what ran out in this step before the cap was on stays out
    if cs["cap_on"] is None:
        code = "NO_CAP"
    elif not cs["cap_on"]:
        code = "CAP_OFF"
    elif kept["held"] or still_in_hand(inner, n, ctx, names=(n, cs["cap_body"])):            # 12-22: a hand still on the cap has the container by it
        code = "STILL_HELD"
    elif kept["tilt_deg"] > TIP_KNOCK_DEG:
        code = "TIPPED"
    elif kept["moved"]:
        code = "CONTAINER_MOVED"
    elif cs["turned_on_here"] is False:
        code = "WAS_ON"
    elif sp and sp["spills"]:
        code, says = "SPILLS", RS.says(sp)
    elif up := OO.held_up(inner, n):       # (HOST2_ON_ITS_OWN)
        code, says = OO.CODE, OO.says(up)
    else:
        code = "OK"
    return dict({"success": code == "OK", "code": code, "progress": 1.0 if code == "OK" else (0.5 if cs["cap_on"] and code != "WAS_ON" else 0.0),
                 "container": ctx["container"], **({"message": says} if says else {}), **({"spill": sp} if sp else {})}, **cs, **{"container_" + k: v for k, v in kept.items()})


def check(inner, ctx: dict):
    return check_recap(inner, ctx)
