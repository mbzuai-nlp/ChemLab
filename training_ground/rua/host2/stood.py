"""(part of HOST2_TURN_KEEPS=1): how high a capped vessel is lifted over where it stood when the verb began.

What was wrong.  HOST2_TURN_KEEPS keeps the hand of a turn closed when nothing but that hand carries the thing.  A tube in a rack is lifted a fraction of a millimetre when two finger tips close on its cap
(lab 2, sample tube, by hand: 0.2 mm): nothing else touches it any more, and the turn ended at every call after 0 deg, "nothing but this hand carries qtube15_5".  Let go, the tube sinks back into its
hole.  18 of 206 uncaps of run3 and its exams, 64 of 647 of run2 began a turn so; before the switch 99 of these 134 turns went on into further grips."""
from __future__ import annotations

import math

BESIDE_M, LEAN_DEG = 0.012, 15.0


def _in_hand(bs, n) -> bool:
    """carried by a hand now, itself or by its cap.  A hand that cannot be read: yes (nothing is then known of its place, and the hand keeps what it holds, as before)"""
    hold = getattr(bs, "holding", None)
    if hold is None:
        return False
    try:
        return any(hold(s) in (n, f"{n}_cap") for s in ("left", "right"))
    except Exception:  # noqa: BLE001
        return True


def install(bs, inner, vessels):
    """bs.over_place(vessel's scene name) -> m over its height at this moment, the verb's beginning; None: not one of `vessels`, or a hand carried it already then (it stood nowhere:
    an earlier check), or it is beside its place or leans by now"""
    was = {}
    for n in vessels:
        if _in_hand(bs, n):
            continue
        try:
            p, q = inner.pose(n)
            was[n] = [float(c) for c in p], float(inner.tilt_deg(q))
        except Exception:  # noqa: BLE001 - a vessel the scene cannot place: nothing is known of it, the hand keeps it
            pass

    def over_place(n):
        if n not in was:
            return None
        p, q = inner.pose(n)
        p0, lean0 = was[n]
        if math.hypot(float(p[0]) - p0[0], float(p[1]) - p0[1]) > BESIDE_M or float(inner.tilt_deg(q)) > lean0 + LEAN_DEG:
            return None
        return float(p[2]) - p0[2]

    bs.over_place = over_place


def uninstall(bs):
    getattr(bs, "__dict__", {}).pop("over_place", None)
