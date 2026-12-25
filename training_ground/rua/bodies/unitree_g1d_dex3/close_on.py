"""HOST2_CLOSE_ON=1: a closing hand does not stop before both sides press.

What was wrong.  With HOST2_CLOSE_AT_TOUCH=1 a digit that has touched a thing once waits where it touched, also when the thing has moved off it since (a tube that rocks in its rack, a vial that slid 2 mm),
and a digit whose opposite came to the end of its way without meeting the thing rests on it for good.  Of 665 closings of run3's picks that met something 47 ended with nothing touching the hand any more
("stopped (contact)": a 17 mm tube loose between two tips 18 mm apart) and 160 more with one side alone on the thing; the exams and the pair test: 163 and 707 of 2703.  A person closes until both sides press.
What it does, after that closing: while thumb and a facing finger do not both press the same thing, the digits that press on nothing go on closing slowly toward the end of the shape; when the opposite side
is at its end, the one that touches goes on too.  It ends when both press (then the grip's lead as ever), at the end of the shape, or when the thing has been pushed PUSH_M or tilted TILT_DEG: a digit
alone does not shove a free thing about.  0 = as before.
=3: as 2, and where a finger is on a PIPETTE (TOOLS), each digit has the time its way takes, not STEPS_MAX steps of it; every other closing is that of 2.  With 1 and 2 a thumb that leant on a NEIGHBOUR as
the closing began waited there while the fingers came to the handle, then had 150 slow steps, 0.6 of its way, and stood in the air: the 1 ml pipette of lab 4's bench beside the 200 ul one, the model's first closings with
the hand 126 mm open: 11 of 12 without the thumb.  What every digit touched, also on this way, is watched for being pushed, not the first digit's thing alone."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

from . import spec as S
from . import straight as ST  # (HOST2_NIP_STRAIGHT)

ENV = "HOST2_CLOSE_ON"
RATE_RADS = 0.5                # the slow rate of the fingertips (spec.REGRIP_SMALL_RADS)
STEPS_MAX = 150
PRESS_STEPS = 3                # both sides press for this many physics steps in a row
PUSH_M, TILT_DEG = 0.012, 12.0
END_RAD = 0.03                 # a digit within this of the end of the shape is at its end


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2", "3")


TOOLS = ("tool_pipette",)       # names that begin so: the three pipettes of a stand hang with their handles 80 mm apart


def whole_way(met) -> bool:
    return os.environ.get(ENV) == "3" and any(str(o).startswith(TOOLS) for f, o in met.items() if f != "thumb")


def bounds() -> tuple:
    """(m, deg): how far a digit alone may push the thing, how far tilt it, before the closing ends.  HOST2_CLOSE_ON=2 (run4's first 175 tries): of 14 closings that pushed the thing more than 2 mm one ended
    with both sides on it and 11 had it over or shoved; small vials topple at 16 to 20 deg, so that 12 came too late; the closer bound would have cost at most 2 of the 11 grips it brought."""
    return (0.003, 5.0) if os.environ.get(ENV) in ("2", "3") else (PUSH_M, TILT_DEG)


def _pose(ses, name):
    """(centre of mass, rotation) of a named thing in the world; None: it has no body here."""
    try:
        from . import kin as KM
        tr = sys.modules[type(ses).__module__]._np(ses.rv_obj.get_transforms()).reshape(-1, 7).astype(float)[ses._rperm][ses.obj_names.index(name)]
        R = KM.quat_to_mat(tr[3:7])
        return tr[:3] + R @ ses.obj_com_local[ses.obj_names.index(name)], R
    except Exception:  # noqa: BLE001 - the push is then bounded by the steps alone
        return None


def _shifted(p0, p1) -> tuple:
    if p0 is None or p1 is None:
        return 0.0, 0.0
    ax = p0[1].T[:, 2]                                                 # the world's vertical in the thing: how far that leans now (a turn about its own axis does not count)
    return float(np.linalg.norm(p1[0] - p0[0])), math.degrees(math.acos(float(np.clip((p1[1] @ ax)[2], -1.0, 1.0))))


def go(ses, side, shape, goal, met, pose=_pose) -> dict | None:
    """met = {digit: the thing it touched on the way}.  None: nothing to do; else {"steps", "both": thing or None, "pushed_mm", "tilted_deg", "why"}."""
    faces = ("thumb", *S.OPPOSING.get(shape, ("index", "middle")))
    rows = {f: [f"{side}_hand_{x}_joint" for x in S.FINGERS[f] if f"{side}_hand_{x}_joint" in goal] for f in faces}
    rows = {f: r for f, r in rows.items() if r}
    thing = next((met[f] for f in faces if f in met), None)
    if "thumb" not in rows or len(rows) < 2 or thing is None or ses._both_sides(shape, ses._digits_on(side)) is not None:
        return None
    whole = whole_way(met)
    things = list(dict.fromkeys(met.values())) if whole else [thing]
    p0, steps, streak, why = {o: pose(ses, o) for o in things}, 0, 0, "end"

    def went() -> tuple:
        """(m, deg) of the thing that went furthest, that leans most"""
        w = [_shifted(p0[o], pose(ses, o)) for o in things]
        return max(x[0] for x in w), max(x[1] for x in w)
    lead = S.GRIP_LEAD_OF.get(shape, S.GRIP_LEAD_RAD)
    (push_m, tilt_deg), every = bounds(), 2 if os.environ.get(ENV) in ("2", "3") else 4
    left = max(abs(float(goal[n]) - float(ses.tgt[ses.J[n]])) for r in rows.values() for n in r)
    most = max(STEPS_MAX, int(math.ceil(left / (RATE_RADS * ses.dt))) + STEPS_MAX // 3) if whole else STEPS_MAX

    def at_end(f):
        return all(abs(float(goal[n]) - float(ses.q[ses.J[n]])) <= END_RAD for n in rows[f])

    def further(f):
        for n in rows[f]:
            j, d = ses.J[n], float(goal[n]) - float(ses.tgt[ses.J[n]])
            t = float(ses.tgt[j]) + math.copysign(min(abs(d), RATE_RADS * ses.dt), d)
            ses.tgt[j] = float(np.clip(np.clip(t, ses.q[j] - lead, ses.q[j] + lead), ses.lo[j], ses.hi[j]))
    for steps in range(1, most + 1):
        touch = ses._digits_on(side)
        for o in set(touch.values()) - set(things) if whole else ():          # a third thing met on the way: watched from where it stood then
            things.append(o)
            p0[o] = pose(ses, o)
        if ses._both_sides(shape, touch) is not None:
            streak += 1
            if streak >= PRESS_STEPS:
                why = "both"
                break
            ses._step()
            continue
        streak = 0
        apart = whole and "thumb" in touch and any(f in touch for f in rows if f != "thumb")      # the thumb on one thing, a finger on another: none of them is where it belongs
        free = [f for f in rows if f not in touch or apart]
        go_on = [f for f in free if not at_end(f)] or [f for f in rows if f in touch and not at_end(f)]      # the side that presses on nothing; at its end: the one that touches
        if not go_on:
            break
        for f in go_on:
            further(f)
        ses._step()
        m, t = went() if steps % every == 0 else (0.0, 0.0)
        if m > push_m or t > tilt_deg:
            why = "pushed"
            break
    m, t = went()
    return {"steps": steps, "both": ses._both_sides(shape, ses._digits_on(side)), "pushed_mm": round(1e3 * m, 1), "tilted_deg": round(t, 1), "why": why}


def close(ses, side, shape, goal, met) -> dict | None:
    """go(), then the grip's lead on the digits of a grip that both sides hold now (session._run_fingers' own way of tightening)."""
    r = go(ses, side, shape, goal, met)
    if r and r["both"] is not None:
        from . import tip_firm as TF
        lead, touch = TF.lead(ses, side, shape, S.GRIP_LEAD_OF.get(shape, S.GRIP_LEAD_RAD)), ses._digits_on(side)
        if shape == "nip" and str(ses.gripped(side) or "").endswith("_cap"):
            lead = S.GRIP_LEAD_RAD
        straight = ST.press(ses, side, shape, lead, touch, S)
        for f in () if straight else touch:        # (HOST2_NIP_STRAIGHT)
            for x in S.FINGERS[f]:
                n = f"{side}_hand_{x}_joint"
                if n in goal and x != "thumb_0":
                    j, d = ses.J[n], float(goal[n]) - float(ses.q[ses.J[n]])
                    ses.tgt[j] = float(np.clip(ses.q[j] + (math.copysign(lead, d) if abs(d) > 1e-3 else 0.0), ses.lo[j], ses.hi[j]))
        ses._step(S.FINGER_STOP_STEPS)
        if straight:
            ST.settle(ses, side, shape, lead, S)
        r["both"] = ses._both_sides(shape, ses._digits_on(side))
    return r
