"""A door that stands ajar when the verb begins (training only, off unless the driver asks: the stages "ajar70", "ajar45", "ajar20" of the class door, nearstart.py).

Why: in run2 37 of 42 failed openings of the fridge and 67 of 80 of the cupboards got past 15 deg and ended on the way; the second half of the pull was hardly ever tried.  Only the start differs:
the leaf stands so many degrees from shut, at rest, the arms first drawn in as for a walk and then up where they wait before every verb.  Nothing more is said to the model than its usual lines,
which read the leaf where it stands; the asked value, the judge and its tolerance are the same.

What the verb counts from is the leaf as it stands then: the judge's start value (ctx["door_v0"], its moved_open) and the start of the training's signal are read again after the leaf was set, so no
try gets anything for the degrees it was given.  The body stays where the verb began (stand_clear.py).

Far, with the reason in the record, when: the part slides or is to be shut, less than LEFT_DEG would be left to the asked value, it stands further open already, the robot stands in the leaf's way, a hand
holds something, the leaf does not stay there (a lid that falls), or anything else moved.  Then everything is as it was before."""
from __future__ import annotations

import math
import time

from . import assist as A

STAGES = ("ajar70", "ajar45", "ajar20")       # closest to the goal first
LEFT_DEG = 10.0                               # so much of the way is left to the model at least
OFF_RAD = 0.02                                # the leaf stands within this of where it was set, 0.4 s later (the judge's own "moved": skills/door/judge.py MOVED_RAD)


def degrees_of(level):
    """45.0 for "ajar45"; None for a stage of another kind."""
    return float(level[4:]) if level in STAGES else None


def where(shut, v, target, deg):
    """(joint value `deg` from shut on the way to `target`, None) or (None, why not).  All in rad but deg."""
    if abs(target - shut) <= abs(v - shut):
        return None, "it is to be shut, or stands as far open as asked"
    s = 1.0 if target > shut else -1.0
    left = math.degrees(abs(target - shut)) - deg
    if left < LEFT_DEG:
        return None, f"asked for {math.degrees(abs(target - shut)):.0f} deg only"
    if s * (v - shut) >= math.radians(deg):
        return None, f"it stands at {math.degrees(s * (v - shut)):.0f} deg already"
    return shut + s * math.radians(deg), None


def begin(port, row, level, sess) -> dict:
    """On the simulator's thread, in inference mode, after the verb's contact sensing was made and before its facts and state are read (nearstart.begin calls it)."""
    from rua.skills.door import facts as DF, swing as SW

    from .heldstart import Before

    t0, rec, was = time.time(), {"start": "far", "asked": level}, None
    ad, bs, inner = port.SC.STATE["adapter"], port.body[0], port._inner()

    def far(why):
        if was is not None:
            was.back()
            _tell(sess, None)
        return dict(rec, why_not=why, s=round(time.time() - t0, 2))
    try:
        m = DF.moving(sess) if sess is not None and row.get("verb_class") == "door" else None
        if m is None:
            return far("no door that is known here")
        P, unit, _part, v, target = m
        if P.slide:
            return far(f"{unit}: it slides")
        to, why = where(P.shut, v, target, degrees_of(level))
        if why:
            return far(f"{unit}: {why}")
        if A.hands_hold(port):
            return far(f"a hand holds {A.hands_hold(port)[0]}")
        was = Before(port, sess)
        g = dict(row.get("gesture") or {}, target=to)
        g.pop("presses", None)
        tries = []
        with A._Hold(port):
            A._walk_pose(port)                                    # the arms out of the leaf's way first
            share, at, what = SW.free_way(P, v, to, SW.body_hits(sess))
            if share is not None and share < 1.0:
                return far(f"the robot's {what} stands in the leaf's way at {math.degrees(abs(at - P.shut)):.0f} deg")
            for up in (True, False):                              # the hands up where they wait; the leaf in their way: drawn in
                d = A.set_door(port, dict(row, gesture=g))
                if not d.get("ok"):
                    return far(d.get("why_not"))
                _latch(sess)
                inner.hold(A.DOOR_STILL_S)
                arrival = A.ready_pose(port).get("arrival") if up else "tucked"
                inner.hold(A.DOOR_STILL_S)
                now = DF.moving(sess)[3]
                if abs(now - to) <= OFF_RAD:
                    break
                tries.append(f"{'hands up' if up else 'arms drawn in'}: it went to {math.degrees(abs(now - P.shut)):.0f} deg")
                A._walk_pose(port)
            else:
                return far("the leaf does not stay there (" + "; ".join(tries) + ")")
            own = {f"{d['unit']}:{j}" for j in d["joints"]}
            gone = [n for n in A.disturbed(port, was.snap) if n not in own]
            if gone:
                return far(f"moved {gone[:3]}")
        _tell(sess, now)
        return dict(rec, start=level, deg=round(math.degrees(abs(now - P.shut)), 1), arrival=arrival, **({"tried": tries} if tries else {}), s=round(time.time() - t0, 2))
    except Exception as exc:  # noqa: BLE001 - a start must never cost a verb: it then begins as usual
        import traceback

        try:
            return dict(far(f"{type(exc).__name__}: {exc}"[:200]), trace=traceback.format_exc()[-700:])
        except Exception:  # noqa: BLE001 - nothing had been moved
            return dict(rec, why_not=f"{type(exc).__name__}: {exc}"[:200], trace=traceback.format_exc()[-700:])


def _latch(sess) -> None:
    """Its latch (latch.py) sees the leaf before the next step is made: held shut, it would pull it back."""
    if getattr(sess, "door_latch", None) is not None:
        sess.door_latch.sample()


def _tell(sess, v) -> None:
    """The verb counts from joint value v; v None: from where the leaf stands now."""
    ctx, g = sess.ctx, sess.step.get("gesture") or {}
    _latch(sess)
    if v is None:
        v = sess.inner.attach_gestures().runner.joint_value(sess.step.get("instrument"), g.get("joint"))
    ctx["door_v0"], ctx["door_seen"] = v, {}
    if hasattr(sess, "_reward_at"):
        sess._reward_at("start")                                 # what the signal measures from: the leaf's angle, the hands' ways
