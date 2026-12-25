"""HOST2_GRIP_AGAIN=1: a turn's hand that closed beside the cap opens once more, comes over the cap as it stands, and closes (280 of 1124 turns that gripped again ended "grips nothing")."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.host2 import grip_again as GA
from rua.tests.test_last_degrees_1223 import SIDE, _ses, _turn


def _rig(monkeypatch, v, off=0.005, lost_at=2, for_good=False, cap="jar_cap"):
    """the cap stands `off` m beside the arc from the closing number `lost_at` on: the hand has it only when it closes over it"""
    monkeypatch.setenv(GA.ENV, v)
    ses, did = _ses(monkeypatch, -60.0, 60.0)
    st = types.SimpleNamespace(n=0, held=cap, cap=np.zeros(3), hand=np.zeros(3), arc=None)
    ses.dt = 0.005
    ses.finger_force = lambda s: {}
    ses.turn_centre = lambda s, h: st.cap.copy()
    ses.gripped = lambda s: st.held
    best = RG._Arc.best

    def init(self, *a):
        self.joints, self.axis, self.c, self.p0, self.moved = [], np.array([0.0, 0, 1]), np.zeros(3), np.array([0.0, 0, 0.1]), False
        st.arc = self
    monkeypatch.setattr(RG._Arc, "__init__", init)
    assert best

    def fingers(what, side, goal, **k):
        closing = "close" in st.__dict__.get("next", "open")
        st.next = "open" if closing else "close"
        did.append("close" if closing else "open")
        if not closing:
            st.held = None
            return {"steps": 1}
        st.n += 1
        if st.n == lost_at - 1:
            st.cap = np.array([off, 0.0, 0.0])
        st.held = cap if np.linalg.norm((st.arc.c - st.cap)[:2]) < 0.002 and not (for_good and st.n >= lost_at - 1) else None
        return {"steps": 1}

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, ticks=1.0, **k):
        did.append(("over", round(1e3 * float(arc.c[0]), 1), ticks) if a == b else round(math.degrees(b - a), 1))
        return {"status": "reached", "steps": 1}, b, b - a if watch_turn else 0.0
    ses._run_fingers = fingers
    monkeypatch.setattr(RG, "_stretch", stretch)
    monkeypatch.setattr(RG.S, "REGRIP_TIGHTEN_MAX", 0)
    return ses, did


def test_as_in_the_records(monkeypatch):
    ses, did = _rig(monkeypatch, "0")
    r = _turn(ses, 450)
    assert r["status"] == "stopped" and r["reason"] == "grip_lost" and r["turned_deg"] == 60.0 and not [d for d in did if isinstance(d, tuple)], (r, did)


def test_once_more_over_the_cap(monkeypatch):
    ses, did = _rig(monkeypatch, "1")
    r = _turn(ses, 450)
    assert r["status"] == "reached" and abs(r["turned_deg"] - 450.0) <= 3.0, (r, did)
    k = [i for i, d in enumerate(did) if isinstance(d, tuple)]
    assert len(k) == 1 and did[k[0]][:2] == ("over", 5.0) and did[k[0]][2] == 20.0 and did[k[0] - 1] == "open" and did[k[0] + 1] == "close", did      # 5 mm at 50 mm/s: 0.1 s


@pytest.mark.parametrize("v,bad,want", [("0", (2,), "no_progress"), ("1", (2,), None), ("1", (2, 3), "no_progress")])
def test_a_stroke_that_lost_the_cap(monkeypatch, v, bad, want):
    """the hand turned and the cap did not: the first time it opens, goes back and closes again; two strokes in a row end the turn as before"""
    ses, did = _rig(monkeypatch, v, off=0.0)
    n, real = [0], RG._stretch

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, **k):
        o, at, h = real(ses, arc, A, Q, a, b, speed, watch_turn=watch_turn, **k)
        n[0] += watch_turn is not None
        return o, at, 0.0 if watch_turn and n[0] in bad else h
    monkeypatch.setattr(RG, "_stretch", stretch)
    r = _turn(ses, 450)
    assert r["reason"] == want and (want is not None or abs(r["turned_deg"] - 450.0) <= 3.0), (r, did)
    if want:
        assert "no longer gripped what it held" in r["message"] and r["turned_deg"] == 60.0


def test_one_time_only(monkeypatch):
    ses, did = _rig(monkeypatch, "1", for_good=True)
    r = _turn(ses, 450)
    assert r["reason"] == "grip_lost" and sum(isinstance(d, tuple) for d in did) == 1 and "closing again the left hand grips nothing" in r["message"], (r, did)


def test_a_vessel_that_was_knocked_away(monkeypatch):
    a, b = _rig(monkeypatch, "0", off=0.040), None
    ra = _turn(a[0], 450)
    b = _rig(monkeypatch, "1", off=0.040)
    assert _turn(b[0], 450) == ra and a[1] == b[1] and ra["reason"] == "grip_lost"


def test_only_for_a_cap(monkeypatch):
    ses, did = _rig(monkeypatch, "1", cap="key")
    assert _turn(ses, 450)["reason"] == "grip_lost" and not [d for d in did if isinstance(d, tuple)]


@pytest.mark.parametrize("read,kept,want", [("0", True, "no longer gripped what it held"), ("1", False, "no longer gripped what it held"), ("1", True, "in its last grip the hand turned 120 deg and what it holds 0 deg; the hand still grips it")])
def test_the_words_of_a_lost_stroke_go_by_the_grip(monkeypatch, read, kept, want):
    """(the fourth fault): the end of the turn is the same, only what is said of the hand is asked of the hand"""
    monkeypatch.setenv("HOST2_COLD_READ", read)
    ses, did = _rig(monkeypatch, "0", off=0.0)
    n, real, has = [0], RG._stretch, RG.has

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, **k):
        o, at, h = real(ses, arc, A, Q, a, b, speed, watch_turn=watch_turn, **k)
        n[0] += watch_turn is not None
        if watch_turn and n[0] == 2 and not kept:
            monkeypatch.setattr(RG, "has", lambda s, side: None)
        return o, at, 0.0 if watch_turn and n[0] == 2 else h
    monkeypatch.setattr(RG, "_stretch", stretch)
    r = _turn(ses, 450)
    assert r["status"] == "stopped" and r["reason"] == "no_progress" and r["turned_deg"] == 60.0 and want in r["message"], (r, did)


def test_the_second_body_says_it_by_the_same_rule(monkeypatch):
    """The H2 Plus asks its own record of the grip (ses.gripped[side]) and says it in the same words."""
    import inspect

    from rua.bodies.unitree_h2plus import regrip as R2

    monkeypatch.setenv("HOST2_COLD_READ", "1")
    assert R2.lost_words is RG.lost_words and "lost_words(ses.gripped[side] == held, at1 - was, sign * h)" in inspect.getsource(R2)
    assert R2.lost_words(True, math.radians(-90.0), math.radians(12.0)) == "in its last grip the hand turned 90 deg and what it holds 12 deg; the hand still grips it: "
    assert R2.lost_words(False, 1.0, 0.0) == "the hand turned but no longer gripped what it held: "
