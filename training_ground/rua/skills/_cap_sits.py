"""(HOST2_CAP_NOT_ON=1, default 0; text only): "still on the mouth" is said only of a loose cap that is on the mouth.

A cap in a hand's grip that something else carries in part reads "off, still on the mouth, in the right hand's grip".  The words came from the uncap judge's wide net (uncap/judge.py cap_on_mouth: its middle within
the mouth's radius plus its own, its lowest point less than two cap's heights over the rim), which is right for "it is not put down yet" and wrong as a place: in the recaps of run5 and run6 186 of 921 such readings
stood more than 25 mm beside the seat or more than 30 mm above it, in 60 to 68 tries, 3 of them done.  Run6, calcination v95: 57 mm beside, open side up; the model: "the cap is actually sitting on the rim .. let me turn
to screw now": the bottle pushed 70 mm, the cap on the pad, lost.
Now those words ask that the cap's middle is over the opening (nearer to its axis than the cap's own radius) and its lowest point no more than LIFT_MM over the rim.  Else: "in the right hand's grip, not on the mouth",
and what pushes on it when the lab can name it ("touching acid_2pct").  The judge's own reading is not touched."""
from __future__ import annotations

import os

LIFT_MM = 5.0                                  # a cap on the rim, also open side up or leaning on it, has its lowest point at the rim or under it


def on() -> bool:
    return os.environ.get("HOST2_CAP_NOT_ON", "0") == "1"


def sits(inner, n) -> bool | None:
    """Is the cap of container n, off its thread, over the opening and down on it?  None: the scene cannot say."""
    import numpy as np

    from rua.skills import _reward as RW

    try:
        own, cap = RW.item_box(inner, n), RW.item_box(inner, f"{n}_cap")
        if own is None or cap is None:
            return None
        up = own[1][:, 2]
        d = cap[0] - (own[0] + up * own[2][2])                          # from the middle of the rim to the cap's
        along = float(d @ up)
        low = along - float(np.abs(cap[1].T @ up) @ cap[2])
        return bool(float(np.linalg.norm(d - along * up)) < float(max(cap[2][0], cap[2][1])) and 1e3 * low <= LIFT_MM)
    except Exception:  # noqa: BLE001 - a body without a bound
        return None


def touching(sess) -> list:
    """What pushes on the cap besides the robot, by the lab's own names; []: nothing, or it cannot say."""
    try:
        return list(sess.ctx["cap_watch"].by())
    except Exception:  # noqa: BLE001 - a step without that watch, a body that cannot say
        return []


def off(sess, cap) -> dict:
    """For _now._laid: {"off_mouth": [what it touches]} for a cap that is not on the mouth, else {}"""
    return {"off_mouth": touching(sess)} if on() and sits(sess.inner, cap[:-len("_cap")]) is False else {}


def words(laid, hand, called=str, uncounted=None) -> str:
    """'in the right hand's grip, touching acid_2pct, not on the mouth'; uncounted: that hand's opening and the cap's width, for a hand whose grip the thread does not count"""
    t = [called(x) for x in laid["off_mouth"]]
    at = (f", touching {' and '.join(t)}" if t else "") + ", not on the mouth"
    return f"in the {hand} hand's grip{at}" if uncounted is None else f"the {hand} hand closed on it but not gripping it as the thread counts it{uncounted}{at}"
