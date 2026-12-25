"""door: reads the door / lid / sash joint at the end of the step and whether it stands within tolerance of the asked
value (short of it or past it otherwise).  12-22: a hinged part asked shut must end within SHUT_TOL_RAD of it (with 0.06 rad 3 of 15 doors the
training had "closed" stood ajar by 19 to 28 mm at the edge; 67 of its 79 closings ended within 0.01), and a part asked open must have been moved toward
open in this step (a fridge that began at 107 deg and ended at 91 counted as opened to 90).  12-23 (setting HOST2_PART_RIDERS, riders.py): what sits in the
moved part and has come out of its slot is compared like every other container again; one still held there is not.

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import os


SHUT_TOL_RAD = 0.02                             # a hinged part asked shut: 1.1 deg
MOVED_RAD, MOVED_M = 0.02, 0.002                # moved toward open by this much in this step


def shuts(g) -> bool:
    """Asked shut (the goal text says "Close" by the same test)."""
    try:
        return abs(float(g.get("target"))) < 1e-3
    except (TypeError, ValueError):                 # no goal, or a raw spec that names its joint there
        return False


def tolerance(g) -> float:
    """How far from its goal the part may end (rad or m): one number for the judge, the goal text and the live line."""
    from matterix_tasks.chemlab_embodied import gestures as G

    slide = g.get("kind") == "slide"
    tol = float(g.get("tol") or (G.SLIDE_TOL_M if slide else G.SWING_TOL_RAD))
    if shuts(g) and slide:                             # 17 of 81 slides asked shut and counted stood 2 to 6 mm open (draft shield, photometer lid, photoredox lid)
        return min(tol, slide_shut_m() or tol)
    return min(tol, SHUT_TOL_RAD) if shuts(g) else tol


def slide_shut_m() -> float:
    """HOST2_SLIDE_SHUT_MM: how far from its stop a slide asked shut may end (mm; 2 = what the hinged parts' 1.1 deg leaves open 100 mm from the hinge); default 0 = the lab's 6 mm."""
    try:
        return 1e-3 * max(0.0, float(os.environ.get("HOST2_SLIDE_SHUT_MM", "0") or 0))
    except ValueError:
        return 0.0


def stands_there(v, g) -> bool:
    """Does the part stand at its goal, or past it, as check_door counts it?  (began_open below; host2/labtask/already.py: such a step is not asked, HOST2_ALREADY_THERE)"""
    goal = g.get("target")
    if v is None or goal is None:
        return False
    if shuts(g):
        return abs(float(v) - float(goal)) <= tolerance(g)
    s = 1.0 if float(goal) >= 0.0 else -1.0
    return s * float(v) >= s * float(goal) - tolerance(g)


def moved_open(v, v0, goal, seen=None) -> float:
    """How far it now stands toward open from where it stood nearest to shut in this step.  seen (scene.py puts it into the step's context): the
    nearest-to-shut value of the read-outs before this one, so that a door that began open can be shut a little and opened again."""
    s = 1.0 if goal >= 0.0 else -1.0
    low = min([s * float(x) for x in (v, v0, (seen or {}).get("low")) if x is not None])
    if seen is not None:
        seen["low"] = s * low
    return s * float(v) - low


def door_code(v, v0, goal, tol) -> str:
    """The failure code of a part that is not within tol of its goal: DOOR_OVER when it went past the goal in the direction asked
    (12-13: 1.275 rad of an asked 1.2 was reported as DOOR_SHORT), else DOOR_SHORT."""
    try:
        if v is not None and goal is not None and v0 is not None and abs(goal - v0) > 1e-6:
            if (v - goal) * (goal - v0) > 0 and abs(v - goal) > tol:
                return "DOOR_OVER"
    except TypeError:
        pass
    return "DOOR_SHORT"


def check_door(inner, ctx: dict) -> dict:
    g = ctx["gesture"]
    iid = ctx["instrument"]
    runner = inner.attach_gestures().runner
    joint = g.get("joint")
    v = runner.joint_value(iid, joint)
    goal = g.get("target")
    tol = tolerance(g)
    v0 = ctx.get("door_v0")
    ok = v is not None and goal is not None and abs(v - goal) <= tol
    more = {}
    from . import wide as WD                        # HOST2_DOOR_WIDER: a cupboard's, cabinet's, fridge's or oven's door opened wider than asked is done, once nothing touches the leaf
    if WD.counts(g, iid):
        more["at_least"] = True                     # the reward's word: beyond the asked angle nothing is lost
    if not ok and WD.past(v, g, iid):
        more["wider"] = WD.touching(inner, iid, joint, v, WD.lookups(iid, g))
        ok = more["wider"] == []
    if v is not None and v0 is not None and goal is not None and not shuts(g):
        slide = g.get("kind") == "slide"
        went = moved_open(v, v0, goal, ctx.get("door_seen"))
        if stands_there(v0, g):                         # it stood as far open as asked, or further, when the step began
            more["began_open"] = True
        if (ok or "wider" in more) and went < (MOVED_M if slide else MOVED_RAD):
            ok = False
            more["message"] = "it stood open when the step began and this step has not moved it toward open"
    prog = 0.0
    if v is not None and v0 is not None and goal is not None and abs(goal - v0) > 1e-6:
        prog = max(0.0, min(1.0, (v - v0) / (goal - v0)))
    if ok:
        prog = 1.0
    elif "message" in more:
        prog = 0.0
    stood = "message" in more
    if "wider" in more and not ok and not stood:
        more["message"] = "it stands " + WD.words(more["wider"])
    code = "OK" if ok else "NOT_OPENED" if stood else door_code(v, 0.0 if "began_open" in more else v0, goal, tol)      # began open: short / over counted from shut
    return {"success": bool(ok), "code": code, "progress": round(prog, 3), "instrument": iid, "joint": joint,
            "value": None if v is None else round(v, 5), "goal": goal, "tol": tol, "start": v0, **more}


def check(inner, ctx: dict):
    r = check_door(inner, ctx)
    if ctx.get("riders"):                           # (riders.py): before the comparison of the other containers is made
        from . import riders as RD

        out = RD.settle(inner, ctx)
        r["riders"] = sorted(ctx["riders"])
        if out:
            r["riders_out"] = sorted(out)
    return r
