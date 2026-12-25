"""valve: opening = how far the cylinder head's handwheel turned on its joint since the step began; closing = where it stands at the end.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import math
import os

READ_RAD = math.radians(5.0)   # the room reads a wheel this close to its closed stop as shut (state.py: the end read-out, the milestones, the gauge)
# HOST2_VALVE_SHUT4 (0 = as before: the step's own limit is the room's, 5 deg).  The hand's leaving turns the wheel on by 0.6 to 0.9 deg after the verdict (the five
# plays of lab 1 k 350: 3.9 -> 4.7, 4.5 -> 5.4, 5.0 -> 5.6): a step done at 4.5 or 5.0 deg left the valve open for the room.  1: the step asks 4 deg, the room's reading stays 5.
SHUT_RAD = math.radians(4.0) if os.environ.get("HOST2_VALVE_SHUT4", "0") == "1" else READ_RAD   # 12-22: a wheel this close to its closed stop is shut (the band WRONG_WAY uses too).  Before, a close was done after 72 deg of turning: 11 of
#                                15 valves the training had "closed" still stood 10 to 43 deg open
QUARTER_RAD = math.pi / 2.0   # the scripted valve / regulator act is one quarter turn (scene_more CYL_TURN_RAD)


def stands_there(v, sense) -> bool:
    """Does the handwheel stand where the step wants it?  Shut: within SHUT_RAD of its closed stop; open: as far from it as an opening has to turn it from shut
    (host2/labtask/already.py: such a step is not asked, HOST2_ALREADY_THERE)."""
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    return v is not None and (float(v) <= SHUT_RAD if int(sense) < 0 else float(v) >= CVH.TURN_MIN_FRAC * QUARTER_RAD)


def check_turn_part(inner, ctx: dict) -> dict:
    """valve / regulator: the cylinder head's part (handwheel / regulator knob) turned at least TURN_MIN_FRAC of a quarter turn in the
    asked sense since the step began (cyl_valve_head's own rule for the gold, row 3051), measured on its joint.  A handwheel to be closed: it
    must END within SHUT_RAD of its closed stop, however far it had to turn; need_deg = what was left to turn at the start."""
    from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

    cid, part, sense = ctx.get("cylinder"), ctx.get("part"), int(ctx.get("sense") or 1)
    v0 = ctx.get("joint0")
    v = CVH.joint_value(inner, cid, part) if cid else None
    need = CVH.TURN_MIN_FRAC * QUARTER_RAD
    if v is None or v0 is None:
        return {"success": False, "code": "NO_PART", "progress": 0.0, "cylinder": cid, "part": part,
                "message": f"{cid} has no {part} joint in this scene"}
    d = (v - v0) * sense
    ok = d >= need
    shut = {}
    if part == "handwheel" and sense < 0:
        ok, need = v <= SHUT_RAD, max(v0 - SHUT_RAD, math.radians(1.0))
        shut = {"shut_deg": round(math.degrees(SHUT_RAD), 1)}
        if not ok:
            shut["message"] = f"the wheel stands {math.degrees(v):.0f} deg from its closed stop; shut is {math.degrees(SHUT_RAD):.0f} deg or less"
    code = "OK" if ok else "WRONG_WAY" if d < -math.radians(5.0) else "NOT_SHUT" if shut else "TURN_SHORT"
    prog = 1.0 if ok else max(0.0, min(0.999 if shut else 1.0, d / need))
    return {"success": ok, "code": code, "progress": round(prog, 3), "cylinder": cid, "part": part,
            "joint": CVH.JOINTS.get(part), "start_deg": round(math.degrees(v0), 1), "value_deg": round(math.degrees(v), 1),
            "turned_deg": round(math.degrees(v - v0), 1), "sense": sense, "need_deg": round(math.degrees(need), 1),
            "finger_width_mm": round(float(inner._finger_width()) * 1e3, 1), **shut}


def check(inner, ctx: dict):
    return check_turn_part(inner, ctx)
