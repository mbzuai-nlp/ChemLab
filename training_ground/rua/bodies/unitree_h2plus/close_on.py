"""HOST2_CLOSE_ON=1 on this hand (the rule and why: rua/bodies/unitree_g1d_dex3/close_on.py): a closing hand does not stop before both sides press.

The fault is in this body's closing too (session._drive_fingers with HOST2_CLOSE_AT_TOUCH=1): a digit that touched once waits where it touched, also when the thing has moved off it, and a digit whose
opposite came to its end without meeting the thing rests there.  The same rule: while thumb and a facing finger do not both press the same thing, the digits that press on nothing go on closing slowly to
the end of the shape; when that side is at its end, the one that touches goes on too; it ends when both press (then all tighten as after every closing), at the end of the shape, or when the thing has
been pushed PUSH_M or tilted TILT_DEG.
TO BE MEASURED on this hand before it is on: the bounds are the first body's (a free thing's, not a hand's), whether they fit five fingers, of which four press side by
side, nobody has seen.  This thumb hardly moves when a grip closes (nip 1 to 4 mm of 20): what stands off the thumb is brought to it by the finger, so it is pushed further than on the first body."""
from __future__ import annotations

import math

import numpy as np

from rua.bodies.unitree_g1d_dex3 import close_on as FIRST
from rua.bodies.unitree_g1d_dex3.close_on import END_RAD, ENV, RATE_RADS, _shifted, on  # noqa: F401 - one setting, one rule

from . import spec as S

LAST_S, PRESS_S, LOOK_S = 1.25, 0.025, 1 / 30        # the first body's 150, 3 and 4 physics steps of 1/120 s; here a finger target moves once a control step (20 ms)
STEPS_MAX, PRESS_STEPS, LOOK_STEPS = (int(math.ceil(t / S.CONTROL_DT_S - 1e-9)) for t in (LAST_S, PRESS_S, LOOK_S))


def bounds() -> tuple:
    """(m pushed, deg tilted) at which the closing ends: the first body's as they are now (an earlier check may make them depend on the setting: bounds() there)."""
    f = getattr(FIRST, "bounds", None)
    return f() if f else (FIRST.PUSH_M, FIRST.TILT_DEG)


def faces(shape) -> tuple:
    """The digits that have to press from both sides: the thumb first, then the fingers that face it (power: all four)."""
    return ("thumb", *(S.FINGERS[1:] if shape == "power" else S.OPPOSING.get(shape, ())))


def digits_on(ses, side) -> dict:
    """{digit: the thing it presses on most} by the forces of the last physics step."""
    out = {}
    for f in S.FINGERS:
        n = [float(np.linalg.norm(ses.mat[ses.cl[(side, f)], k].sum(0))) for k in range(len(ses.onames))]
        if n and max(n) > S.TOUCH_N:
            out[f] = ses.onames[int(np.argmax(n))]
    return out


def both(ses, side, shape):
    """The thing (a container and its cap are one, as on the first body) that the thumb and a finger that faces it press on, or None."""
    on_, (thumb, *rest) = digits_on(ses, side), faces(shape)
    root = {f: o[:-4] if o.endswith("_cap") else o for f, o in on_.items()}
    return next((on_[f] for f in rest if f in on_ and root[f] == root.get(thumb)), None)


def _pose(ses, name):
    """(centre of mass, rotation) of a named thing in the action frame; None: it has no body here."""
    try:
        d = ses.objects[name][0].data
        return ses._to_base(np.asarray(d.root_com_pos_w[0].tolist(), float)), ses._obj_pose_b(name)[1]
    except Exception:  # noqa: BLE001 - the push is then bounded by the steps alone
        return None


def go(ses, side, shape, goal, met, pose=_pose) -> dict | None:
    """met = {digit: the thing it touched on the way}.  None: nothing to do; else {"steps" (control steps), "both": thing or None, "pushed_mm", "tilted_deg", "why"}."""
    rows = {f: np.array([ses.idx[n] for n in goal if f"_{f}_" in n], int) for f in faces(shape)}
    rows = {f: r for f, r in rows.items() if len(r)}
    end = {ses.idx[n]: float(v) for n, v in goal.items()}
    thing = next((met[f] for f in rows if met.get(f) is not None), None)
    if "thumb" not in rows or len(rows) < 2 or thing is None or both(ses, side, shape) is not None:
        return None
    p0, steps, streak, why, rate, (far, lean) = pose(ses, thing), 0, 0, "end", RATE_RADS * S.CONTROL_DT_S, bounds()

    def at_end(f):
        return all(abs(end[j] - float(ses.q[j])) <= END_RAD for j in rows[f])

    def further(f):
        for j in rows[f]:
            d = end[j] - float(ses.q_cmd[j])
            t = float(ses.q_cmd[j]) + math.copysign(min(abs(d), rate), d)
            ses.q_cmd[j] = float(np.clip(np.clip(t, ses.q[j] - S.GRIP_LEAD_RAD, ses.q[j] + S.GRIP_LEAD_RAD), *ses.lim[j]))
    ses.finger_cmd[side] = True                              # (as every finger motion: the kept grip is off while they move)
    try:
        for steps in range(1, STEPS_MAX + 1):
            if both(ses, side, shape) is not None:
                streak += 1
                if streak >= PRESS_STEPS:
                    why = "both"
                    break
                ses._tick()
                continue
            streak, touch = 0, digits_on(ses, side)
            free = [f for f in rows if f not in touch]
            go_on = [f for f in free if not at_end(f)] or [f for f in rows if f in touch and not at_end(f)]      # the side that presses on nothing; at its end: the one that touches
            if not go_on:
                break
            for f in go_on:
                further(f)
            ses._tick()
            m, t = _shifted(p0, pose(ses, thing)) if steps % LOOK_STEPS == 0 else (0.0, 0.0)
            if m > far or t > lean:
                why = "pushed"
                break
    finally:
        ses.finger_cmd[side] = False
    m, t = _shifted(p0, pose(ses, thing))
    return {"steps": steps, "both": both(ses, side, shape), "pushed_mm": round(1e3 * m, 1), "tilted_deg": round(t, 1), "why": why}


class _Both(Exception):
    """Both sides press (fixed)."""


FIX_M, FIX_M_S = 0.010, 0.010        # the hand goes this far at most to where both sides press on a part that does not come to it, at this speed


def on_part(ses, side) -> dict:
    """{digit: force (action frame) of what is no loose thing on it}, those that touch."""
    out = {}
    for f in S.FINGERS:
        n = np.asarray(ses._grp_force(side, f), float) - (ses.mat[ses.cl[(side, f)]].sum((0, 1)) if len(ses.onames) else 0.0)
        if float(np.linalg.norm(n)) > S.TOUCH_N:
            out[f] = n
    return out


def fixed(ses, side, shape, goal) -> dict | None:
    """A handle, a bar, a knob does not come to the thumb as a loose thing does, and this thumb hardly moves: closed across a door's bar the index finger stood on it, 14 mm open round 16, the thumb on
    nothing, and the leaf stayed (fridge of lab 1, by hand 12-23: 4 of 4; the served model's right pinch the same).  A hand gives way there: a finger that faces the thumb presses on such a part alone:
    the hand goes along the line from the thumb's pad to the finger's until the thumb presses against it, FIX_M at most, the finger closing after it.  -> as go(), "part": True, "moved_mm"; None: not so."""
    from . import session as SM

    at = ses._finger_contact(side)
    if at["thumb"] or not any(at[f] for f in faces(shape)[1:]):
        return None
    touch = on_part(ses, side)
    fs = [f for f in faces(shape)[1:] if f in touch]
    if not fs or digits_on(ses, side):
        return None
    d = np.mean([ses._pad(side, f) for f in fs], axis=0) - ses._pad(side, "thumb")
    d /= np.linalg.norm(d)
    p0, R0 = ses._hand_meas(side)
    H0, end, st = R0 @ SM.R_REF.T, {ses.idx[n]: float(v) for n, v in goal.items()}, {"streak": 0, "k": 0}
    ids = [ses.idx[n] for n in goal if any(f"_{f}_" in n for f in fs)]
    rate = 2.0 * RATE_RADS * S.CONTROL_DT_S                  # (as fast as the hand draws it off the part)

    def each(k, _s):
        now, st["k"] = on_part(ses, side), k
        st["streak"] = st["streak"] + 1 if "thumb" in now and any(f in now and float(now[f] @ now["thumb"]) < 0.0 for f in fs) else 0
        if st["streak"] >= PRESS_STEPS:
            raise _Both
        for j in ids:
            to = float(ses.q_cmd[j]) + math.copysign(min(abs(end[j] - float(ses.q_cmd[j])), rate), end[j] - float(ses.q_cmd[j]))
            ses.q_cmd[j] = float(np.clip(np.clip(to, ses.q[j] - S.GRIP_LEAD_RAD, ses.q[j] + S.GRIP_LEAD_RAD), *ses.lim[j]))
    n = max(2, int(math.ceil(FIX_M / FIX_M_S / S.CONTROL_DT_S)))
    ses.finger_cmd[side], why = True, "end"
    try:
        why = ses._servo([SM.Task(side, S.GRASP_POINT[side], lambda s: (p0 + s * FIX_M * d, H0))], list(ses.arm[side]), n, FIX_M, n, each=each)[1] or "end"
    except _Both:
        why = "both"
    finally:
        ses.finger_cmd[side] = False
    return {"steps": st["k"], "both": None, "part": True, "why": why, "moved_mm": round(1e3 * float((ses._hand_meas(side)[0] - p0) @ d), 1)}


def close(ses, side, shape, goal, met) -> dict | None:
    """go(), then all digits tighten as at the end of every closing of this hand (session._drive_fingers: to the end of the shape or until they stall)."""
    r = go(ses, side, shape, goal, met)
    if r is None and (r := fixed(ses, side, shape, goal)) is not None:
        if r["why"] == "both":
            r["steps"] += ses._drive_fingers(side, goal, speed=S.REGRIP_SMALL_RADS if shape in S.REGRIP_SMALL_SHAPES else None)[0]
        return r
    if r and r["both"] is not None:
        r["steps"] += ses._drive_fingers(side, goal, speed=S.REGRIP_SMALL_RADS if shape in S.REGRIP_SMALL_SHAPES else None)[0]
        r["both"] = both(ses, side, shape)
    return r
