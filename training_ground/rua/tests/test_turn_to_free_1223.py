"""HOST2_TURN_TO_FREE=1: a turn that asks for all a cap's thread still needs goes on until the thread lets go, and ends there (run3: 8 of 34 failed uncaps stood at 447 .. 449.9 of 450)."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.host2 import turn_to_free as TF
from rua.tests.test_last_degrees_1223 import SIDE, _ses, _turn


class Thread:
    """need deg; a grip loses `settles` deg of the hand's turn, the container takes `along` of the rest with it"""

    def __init__(self, need, count=0.0, settles=0.0, along=0.0):
        self.need, self.count, self.settles, self.along, self.fresh = need, count, settles, along, True

    def left(self, cap):
        return max(0.0, math.radians(self.need - self.count)) if cap == "jar_cap" else None


def _rig(monkeypatch, on, th, lo=-60.0, hi=60.0):
    """the rig of test_last_degrees with a thread under the hand: a stroke ends where it lets go"""
    monkeypatch.setenv("HOST2_LAST_DEGREES", "1")
    monkeypatch.setenv(TF.ENV, on)
    ses, did = _ses(monkeypatch, lo, hi)
    monkeypatch.setattr(ses, "thread_left", th.left, raising=False)

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, free=None):
        if watch_turn is None:                                      # the open hand swings back
            th.fresh = True
            return {"status": "reached", "steps": 1}, b, 0.0
        d, was = math.degrees(b - a), th.count
        d_, gain = (d - th.settles if th.fresh else d), 0.0
        th.fresh = False
        gain = max(0.0, d_) * (1.0 - th.along) if d > 0 else 0.0
        if was < th.need <= was + gain and free is not None:        # it lets go inside this stroke
            d = d * (th.need - was) / gain
        th.count = min(th.need, was + gain) if was < th.need else was
        did.append(round(d, 1))
        return {"status": "stopped" if free is not None and free.gone() else "reached", "reason": "thread_let_go", "steps": 1}, a + math.radians(d), math.radians(d)

    monkeypatch.setattr(RG, "_stretch", stretch)
    return ses, did


def test_asked_exactly_what_is_missing(monkeypatch):
    th = Thread(450.0, settles=0.5)
    r = _turn(_rig(monkeypatch, "0", th)[0], 450)
    assert r["status"] == "reached" and 445.0 < th.count < 450.0 and "thread_let_go" not in r            # as in the records: still on
    th = Thread(450.0, settles=0.5)
    ses, did = _rig(monkeypatch, "1", th)
    r = _turn(ses, 450)
    assert r["status"] == "reached" and th.count == 450.0 and r["thread_let_go"] and 450.0 < r["turned_deg"] < 456.0, (r, did)
    assert did[-1] != "fingers"                                                                          # the hand stays closed


def test_a_tenth_of_a_degree(monkeypatch):
    th = Thread(90.0, count=89.9)
    ses, did = _rig(monkeypatch, "1", th, -4.0, 60.0)
    r = _turn(ses, 1)
    assert th.count == 90.0 and r["thread_let_go"] and r["grips"] == 1 and "fingers" not in did, (r, did)


def test_more_than_is_missing_ends_where_the_thread_lets_go(monkeypatch):
    th = Thread(450.0, count=430.0)
    ses, did = _rig(monkeypatch, "0", th)
    assert _turn(ses, 450)["grips"] > 3 and "fingers" in did                                             # before: on and on, the cap let go of
    th = Thread(450.0, count=430.0)
    ses, did = _rig(monkeypatch, "1", th)
    r = _turn(ses, 450)
    assert r["thread_let_go"] and r["grips"] == 1 and did == [20.0] and abs(r["turned_deg"] - 20.0) < 0.1, (r, did)


def test_the_container_turns_along(monkeypatch):
    th = Thread(450.0, along=0.2)
    r = _turn(_rig(monkeypatch, "1", th)[0], 450)
    assert r["thread_let_go"] and 560.0 < r["turned_deg"] < 570.0
    th = Thread(720.0, along=0.9)                                                                        # nearly all of it: no use going on
    r = _turn(_rig(monkeypatch, "1", th)[0], 720)
    assert r["status"] == "reached" and "thread_let_go" not in r and 720.0 <= r["turned_deg"] < 800.0
    th = Thread(450.0, along=0.6)
    r = _turn(_rig(monkeypatch, "1", th)[0], 450)
    assert "thread_let_go" not in r and r["turned_deg"] <= 675.5                                          # by half of what was asked at most


def test_the_pads_give_way_first(monkeypatch):
    """lab 1, hexane bottle, by hand: at 440 of 450 the first 12 deg of a stroke counted nothing, and the call ended with nothing gained, three times over"""
    th = Thread(450.0, count=440.0, settles=12.0)
    r = _turn(_rig(monkeypatch, "1", th)[0], 10)
    assert r["status"] == "reached" and th.count == 450.0 and r["thread_let_go"] and r["turned_deg"] < 40.0, r
    th = Thread(450.0, count=440.0, along=1.0)                           # nothing is ever gained: it gives up, not at the 45 deg bound but as soon as that shows
    r = _turn(_rig(monkeypatch, "1", th)[0], 10)
    assert th.count == 440.0 and "thread_let_go" not in r and r["turned_deg"] <= 45.0, r


@pytest.mark.parametrize("deg,count,cap", [(200, 0.0, "jar_cap"), (-450, 0.0, "jar_cap"), (100, 0.0, "jar")])
def test_what_stays_as_it_was(monkeypatch, deg, count, cap):
    """less than is missing, the closing way, no cap"""
    out = []
    for v in "01":
        th = Thread(450.0, count=count)
        ses, did = _rig(monkeypatch, v, th)
        ses.gripped = lambda s: cap
        r = _turn(ses, deg)
        out.append((r, did))
    assert out[0] == out[1] and "thread_let_go" not in out[1][0]


def test_begin():
    bs = types.SimpleNamespace(thread_left=lambda cap: math.radians(100.0))
    import os
    old = os.environ.get(TF.ENV)
    try:
        os.environ[TF.ENV] = "1"
        assert TF.begin(bs, "a_cap", 1.0, math.radians(98.0)) is not None and TF.begin(bs, "a_cap", 1.0, math.radians(96.0)) is None
        assert TF.begin(bs, "a_cap", 0.5, 9.0) is None and TF.begin(bs, None, 1.0, 9.0) is None and TF.begin(types.SimpleNamespace(), "a_cap", 1.0, 9.0) is None
        assert "until the thread lets go" in TF.words()
        os.environ[TF.ENV] = "0"
        assert TF.begin(bs, "a_cap", 1.0, 9.0) is None and TF.words() == ""
    finally:
        os.environ.pop(TF.ENV) if old is None else os.environ.__setitem__(TF.ENV, old)


def test_install_reads_the_lab_s_own_thread():
    s = types.SimpleNamespace(cfg=types.SimpleNamespace(cap="v_cap", unscrew_rad=math.radians(450.0)), on=np.array([True]), twist=np.array([math.radians(447.0)]))
    bs = types.SimpleNamespace()
    TF.install(bs, [s], 0)
    assert abs(math.degrees(bs.thread_left("v_cap")) - 3.0) < 1e-6 and bs.thread_left("other_cap") is None
    s.twist[0] = math.radians(451.0)
    assert bs.thread_left("v_cap") > 0.0                              # counted to the end and not yet let go: still on
    s.on[0] = False
    assert bs.thread_left("v_cap") == 0.0
    TF.uninstall(bs)
    assert not hasattr(bs, "thread_left")


def test_without_regrip(monkeypatch):
    """nmr_tube_2, run3 slot 30: turn 13 of 13 missing -> 89.9 of 90"""
    monkeypatch.setenv(TF.ENV, "1")
    left = [13.0]
    calls = []

    def do(a):
        d = a["angle_deg"]
        calls.append(round(d, 1))
        left[0] = max(0.0, left[0] - (d - 0.1 if len(calls) == 1 else d))
        return {"status": "reached", "steps": 10, "sim_s": 1.0, "turned_deg": d, "commanded_deg": d, "message": "x"}
    bs = types.SimpleNamespace(thread_left=lambda cap: math.radians(left[0]))
    a = {"axis": [0, 0, 1], "angle_deg": 13.0}
    r = TF.plain(bs, a, "nmr_cap", do)
    assert calls == [13.0, 2.1] and r["thread_let_go"] and r["turned_deg"] == 15.1 and r["commanded_deg"] == 13.0 and r["steps"] == 20
    left[0], calls[:] = 40.0, []
    r = TF.plain(bs, a, "nmr_cap", do)
    assert calls == [13.0] and "thread_let_go" not in r                # less than is missing: once, as asked
    left[0], calls[:] = 13.0, []
    assert TF.plain(bs, dict(a, angle_deg=-13.0), "nmr_cap", do)["commanded_deg"] == -13.0 and calls == [-13.0]


def test_the_line_says_it():
    from rua.host2 import step_session as SS
    out = {"status": "reached", "turned_deg": 452.0, "commanded_deg": 450.0, "grips": 9, "cap_count_deg": 450.0, "cap_needed_deg": 450.0, "cap_gripped": True, "hands": {"right": {"xyz": [0.5, 0.0, 1.0]}}}
    fn = next(f for n, f in vars(SS).items() if callable(f) and getattr(f, "__code__", None) is not None and "thread_let_go" in str(f.__code__.co_consts))
    assert fn is not None


def test_h2_plus(monkeypatch):
    H = pytest.importorskip("rua.tests.test_h2plus_1222")
    from rua.bodies.unitree_h2plus import regrip as R2
    monkeypatch.setenv("HOST2_LAST_DEGREES", "1")
    monkeypatch.setenv(TF.ENV, "1")
    ses = H._gripping()
    a = {"hand": H.H, "axis": [0, 0, 1], "angle_deg": 20.0, "speed_deg_s": 60.0}
    r = R2.turn(ses, dict(a), 0.0)
    assert "thread_let_go" not in r and abs(r["turned_deg"] - 20.0) <= 3.0


def test_a_short_last_turn_whose_pads_give_way(monkeypatch):
    """asked 3 deg with 7 deg lost at every new grip: the arc was reckoned for 3 deg only, no stroke was ever left, and the hand opened and closed 24 times"""
    th = Thread(450.0, count=447.0, settles=7.0)
    ses, did = _rig(monkeypatch, "1", th)
    r = _turn(ses, 3)
    assert r["thread_let_go"] and r["grips"] == 1, (r, did)


def test_no_hand_is_opened_for_a_stroke_that_is_none(monkeypatch):
    """the arm's own arc is shorter than one stroke: told at once, the hand closed"""
    th = Thread(450.0, count=440.0, settles=7.0)
    ses, did = _rig(monkeypatch, "1", th, -1.0, 9.0)
    r = _turn(ses, 10)
    assert r["status"] == "stopped" and r["reason"] == "joint_limit" and r["grips"] == 1 and "fingers" not in did, (r, did)
