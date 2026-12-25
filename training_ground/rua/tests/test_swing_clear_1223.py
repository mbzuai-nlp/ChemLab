"""HOST2_SWING_CLEAR=1: a regrip whose open hand met something on its swing back goes a few degrees off it before it closes (lab 2, rinse water bottle beside the tube rack: every
call of 450 deg ended after one stroke, 20 .. 88 deg)."""
import math

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.host2 import swing_clear as SC
from rua.tests.test_last_degrees_1223 import _ses, _turn


def _rack(monkeypatch, v, wall=-65.0, lo=-96.0, hi=20.0, clear=6.0, twice=False):
    """a rack the elbow meets at `wall` deg on the way back; a motion that begins less than `clear` deg from there is stopped at once (as by hand: 10 of 10 steps), unless it goes straight to a place off it"""
    monkeypatch.setenv(SC.ENV, v)
    ses, did = _ses(monkeypatch, lo, hi)
    st = {"pressed": False, "tries": 0}

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None):
        a_, b_ = math.degrees(a), math.degrees(b)
        straight = len(A) == 2 and abs(math.degrees(A[0]) - a_) < 1e-6 and watch_turn is None and b_ > a_
        if st["pressed"] and (not straight or (twice and st["tries"] == 0)):
            st["tries"] += straight
            did.append(("stopped", round(a_), round(b_)))
            return {"status": "stopped", "reason": "contact", "message": "the elbow met the rack", "steps": 10}, a, 0.0
        st["pressed"] = False
        if b_ < wall:
            st["pressed"] = True
            did.append(("met", round(a_), round(b_)))
            return {"status": "stopped", "reason": "contact", "message": "the elbow met the rack", "steps": 150}, math.radians(wall), 0.0
        did.append(("off" if straight else "grip" if watch_turn else "swing", round(a_), round(b_)))
        return {"status": "reached", "steps": 1}, b, (b - a if watch_turn else 0.0)

    monkeypatch.setattr(RG, "_stretch", stretch)
    return ses, did


def test_as_in_the_records(monkeypatch):
    ses, did = _rack(monkeypatch, "0")
    r = _turn(ses, 450)
    assert r["status"] == "stopped" and r["reason"] == "contact" and r["grips"] == 2 and r["turned_deg"] == 20.0, (r, did)


@pytest.mark.parametrize("twice", [False, True])
def test_off_it_before_the_hand_closes(monkeypatch, twice):
    ses, did = _rack(monkeypatch, "1", twice=twice)
    r = _turn(ses, 450)
    assert r["status"] == "reached" and abs(r["turned_deg"] - 450.0) <= 3.0, (r, did)
    did = [d for d in did if d != "fingers"]
    assert did.count(("met", 20, -96)) == 1 and sum(d[0] == "met" for d in did) == 1                     # met once: the other swings stay this side of it
    k = did.index(("met", 20, -96))
    assert did[k + 1] == (("stopped", -65, -57) if twice else ("off", -65, -57)) and did[k + 2] == (("off", -65, -49) if twice else ("grip", -57, 20)), did
    assert min(d[2] for d in did[k + 2:]) >= (-49 if twice else -57)


def test_no_stroke_left_beside_it(monkeypatch):
    """what was met leaves 17 deg, a few degrees off it less than a stroke: the contact is told, the hand does not open and close 24 times"""
    ses, did = _rack(monkeypatch, "1", wall=1.0, lo=-96.0, hi=20.0)
    r = _turn(ses, 450)
    assert r["status"] == "stopped" and r["reason"] == "contact" and "swinging the open hand back" in r["message"] and r["grips"] == 1 and r["turned_deg"] == 20.0, (r, did)


def test_what_stays_as_it_was(monkeypatch):
    """no contact on the way back: the same strokes with the switch on and off"""
    out = []
    for v in "01":
        ses, did = _rack(monkeypatch, v, wall=-200.0)
        out.append((_turn(ses, 450), did))
    assert out[0] == out[1] and out[0][0]["status"] == "reached"


def test_the_bounds():
    r = math.radians
    asked = []
    go = lambda ok: (lambda a, b: (asked.append((round(math.degrees(a)), round(math.degrees(b)))), (ok, b if ok else a, 5))[1])        # noqa: E731
    import os
    was = os.environ.get(SC.ENV)
    try:
        os.environ[SC.ENV] = "1"
        assert SC.off(r(-60), 1.0, r(-58), r(20), go(True)) == (r(-60) + SC.BACKS[0], 5) and asked == [(-60, -52)]
        assert SC.off(r(60), -1.0, r(-20), r(58), go(True))[0] == r(60) - SC.BACKS[0]                    # the other way round
        assert SC.off(r(17), 1.0, r(19), r(20), go(True))[0] == r(20)                                     # never past the arc's end
        assert SC.off(r(-60), 1.0, r(-58), r(20), go(False)) == (r(-60), 10)                              # both moves stopped: closed where it is, as before
        os.environ[SC.ENV] = "0"
        assert SC.off(r(-60), 1.0, r(-58), r(20), go(True)) == (r(-60), 0)
    finally:
        os.environ.pop(SC.ENV, None) if was is None else os.environ.__setitem__(SC.ENV, was)


def test_h2_plus(monkeypatch):
    H = pytest.importorskip("rua.tests.test_h2plus_1222")
    from rua.bodies.unitree_h2plus import regrip as R2
    out = []
    for v in "01":
        monkeypatch.setenv(SC.ENV, v)
        ses = H._gripping()
        real, st = ses._servo, {"n": 0}

        def servo(tasks, dofs, n, *a, **k):
            """the first swing back is stopped at its half, and the stroke that begins there at once"""
            opened = ses.gripped[H.H] is None
            st["n"] += opened
            if (opened and st["n"] == 1) or st.get("pressed"):
                straight = opened and st.get("pressed")
                st["pressed"] = not straight
                if not straight:
                    r = real(tasks, dofs, max(1, n // 2), *a, **k) if opened else ("stopped", "contact", 1, 0.0, 0.0, {})
                    met = {"contact_by": H.H, "contact_on": "elbow", "contact_with": "rack", "contact_force_n": 20.0, "contact_value": 20.0, "contact_limit": 14.0, "contact_unit": "N"}
                    return ("stopped", "contact") + tuple(r[2:5]) + (dict(r[5], **met),)
            return real(tasks, dofs, n, *a, **k)
        ses._servo = servo
        out.append(R2.turn(ses, {"hand": H.H, "axis": [0, 0, 1], "angle_deg": 300.0, "speed_deg_s": 90.0}, 0.0))
    assert out[1]["turned_deg"] > out[0]["turned_deg"]
