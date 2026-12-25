"""HOST2_SCREW_UPRIGHT=1: a hand that screws a cap onto a free vessel feels it go over while it closes, and lets the cap stay where it stood while it turns."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG, thing_felt as FELT
from rua.host2 import lets_go as LG, screw_upright as SU
from rua.tests.test_last_degrees_1223 import _ses, _turn


class Down:
    dz = 0.0

    def between(self):
        return 0.0


def _rig(monkeypatch, v, tips=(), felt="jar", stays=()):
    """tips: the closings (1, 2, ..) in which the fingers push the jar over instead of taking its cap; 2 mm more each time they are asked again"""
    monkeypatch.setenv(SU.ENV, v)
    monkeypatch.setenv("HOST2_THING_FELT", "1")
    ses, did = _ses(monkeypatch, -60.0, 60.0)
    st = types.SimpleNamespace(n=0, held="jar_cap", lean=0.0, open=False, fell=False)
    ses.dt, ses.felt, ses.close_felt = 0.005, felt, None
    ses.finger_force, ses.turn_centre, ses.gripped = (lambda s: {}), (lambda s, h: np.zeros(3)), (lambda s: st.held)
    ses._step = lambda k=1: None

    def init(self, *a):
        self.joints, self.axis, self.c, self.p0, self.moved, self.side = [], np.array([0.0, 0, 1]), np.zeros(3), np.array([0.0, 0, 0.1]), False, "right"
    monkeypatch.setattr(RG._Arc, "__init__", init)
    monkeypatch.setattr(RG._Arc, "round_cap", lambda self, A, Q, at, lo, hi, c: (A, Q, lo, hi), raising=False)
    monkeypatch.setattr(RG.TD, "begin", lambda *a: Down())
    monkeypatch.setattr(RG, "_settle", lambda *a: 0)
    monkeypatch.setattr(RG, "_up_of", lambda ses, n: np.array([math.sin(math.radians(st.lean)), 0.0, math.cos(math.radians(st.lean))]))
    monkeypatch.setattr(SU.Middle, "over", lambda self, arc, A, Q, at, lo, hi, now, x0, jump: (A, Q, lo, hi, 0.0))
    monkeypatch.setattr(LG, "stands", lambda ses, where: 0)
    monkeypatch.setattr(FELT, "start", lambda ses: dict(n="jar"))

    def fingers(what, side, goal, close_to_stop=False, rate=None, **k):
        if close_to_stop:                                                # a closing begins
            st.n, st.pressing = st.n + 1, st.n + 1 in tips
            did.append("close")
        elif max(abs(v) for v in goal.values()) > 0.17:                  # apart (REGRIP_OPEN_RAD; a press deeper goes 0.02 rad at a time)
            st.opened = getattr(st, "opened", 0) + 1
            st.held, st.lean, st.pressing = "jar_cap" if st.opened in stays else None, 90.0 if st.fell else 0.0, False      # stays: thing_felt.py put the fingers back onto the leaning jar
            did.append(("open", rate))
            return {"steps": 1}
        elif not st.pressing:                                            # the press off
            did.append("eased")
            return {"steps": 1}
        if not st.pressing:
            st.held = "jar_cap"
            return {"steps": 1}
        st.lean += 4.0
        st.fell |= st.lean > 20.0
        if ses.close_felt is not None and st.lean >= 5.0:
            return dict(steps=1, status="stopped", contact_with="jar", contact_on="hand_middle_1", felt=dict(mm=1.0, deg=st.lean))
        return {"steps": 1}
    st.pressing = False
    ses._run_fingers = fingers

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None, ticks=1.0, upright=None, **k):
        did.append(("turn" if watch_turn else "back", round(math.degrees(b - a), 1), type(upright).__name__))
        return {"status": "reached", "steps": 1}, b, b - a if watch_turn else 0.0
    monkeypatch.setattr(RG, "_stretch", stretch)
    monkeypatch.setattr(RG.S, "GRIP_AT_PADS_SHAPES", ("pinch",))
    ses.AT_TOUCH, ses.shape = True, {"right": "pinch", "left": "pinch"}
    return ses, did, st


def test_whose_rule_it_is(monkeypatch):
    ses = types.SimpleNamespace(felt="jar")
    for v, want in (("0", False), ("1", True), ("2", True), ("3", True)):
        monkeypatch.setenv(SU.ENV, v)
        assert SU.mine(ses, "jar_cap", object()) is want
    assert not SU.mine(ses, "jar_cap", None) and not SU.mine(ses, "jar", object()) and not SU.mine(types.SimpleNamespace(felt="other"), "jar_cap", object())
    monkeypatch.setenv(SU.ENV, "2")
    assert SU.part("closing") and not SU.part("stroke")


def test_a_vessel_the_other_hand_holds_is_kept_too(monkeypatch):
    """with both hands the thing_felt look is off (it is in a hand), and the vessel still leaned 5 deg in a stroke and 41 at the end"""
    monkeypatch.setenv(SU.ENV, "1")
    ses = types.SimpleNamespace(felt=None, gripped=lambda h: {"left": "jar", "right": "jar_cap"}[h])
    assert SU.free(ses, "jar_cap") and SU.mine(ses, "jar_cap", object()) and not SU.mine(ses, "jar_cap", None)
    assert not SU.free(types.SimpleNamespace(felt=None, gripped=lambda h: {"left": "pen", "right": "jar_cap"}[h]), "jar_cap")


def test_the_whole_closing_is_one_look(monkeypatch):
    monkeypatch.setenv(SU.ENV, "1")
    n = []
    ses = types.SimpleNamespace(felt="jar", close_felt=None)
    T = types.SimpleNamespace(start=lambda s: n.append(1) or dict(n="jar"))
    with SU.Feel(ses, "jar_cap", object(), T, "left") as f:
        assert ses.close_felt is f.m and not f.saw({"steps": 1})
        assert f.saw(dict(contact_with="jar", felt=dict(deg=5.2), contact_on="hand_middle_1")) and f.pushed
    assert ses.close_felt is None and n == [1]
    monkeypatch.setenv(SU.ENV, "0")
    with SU.Feel(ses, "jar_cap", object(), T, "left") as f:
        assert f.m is None and ses.close_felt is None and not f.saw(dict(contact_with="jar", felt=dict(deg=5.2)))
    assert n == [1]


def test_an_opening_that_ends_on_the_cap_opens_once_more(monkeypatch):
    ses, did, _st = _rig(monkeypatch, "1", stays=(1,))
    _turn(ses, 450)
    i = [j for j, d in enumerate(did) if d[0] == "open"]
    assert i[1] == i[0] + 1 and i[2] > i[1] + 1                  # twice in a row the first time, before the hand swings back; once from then on


def test_the_neighbours_are_a_closing_hands(monkeypatch):
    monkeypatch.setenv(SU.ENV, "1")
    ses = types.SimpleNamespace(felt="jar", close_felt=None)
    T = types.SimpleNamespace(start=lambda s, side=None: dict(n=None if side else "jar", near=("moving", side)))
    with SU.Feel(ses, "jar_cap", object(), T, "left") as f:
        assert f.m == dict(n="jar", near=("moving", "left"))


def test_the_hand_gives_way_and_the_stroke_ends_when_it_leans(monkeypatch):
    monkeypatch.setenv(SU.ENV, "1")
    lean = [0.0]
    up = lambda _s, n: np.array([math.sin(math.radians(lean[0])), 0.0, math.cos(math.radians(lean[0]))])          # noqa: E731
    arc = types.SimpleNamespace(axis=np.array([0.0, 0, 1]), side="right")
    ses = types.SimpleNamespace(felt="jar", dt=0.005, turn_centre=lambda s, h: np.zeros(3))
    k = SU.keep(ses, arc, "jar_cap", up)
    assert k.leans(0.0) is None
    lean[0] = 4.5
    assert k.leans(math.radians(5)) is None and k.leans(math.radians(16)) == pytest.approx(4.5)
    lean[0] = 6.5
    assert k.leans(0.0) == pytest.approx(6.5)
    off = [k.tick(np.array([0.004, 0.0, 0.0])) for _ in range(200)][-1]
    assert off[0] == pytest.approx(-LG.ASIDE_MOST_M, abs=2e-3) and off[2] == 0.0          # (the cap here does not follow: the hand gives way as far as it may)
    monkeypatch.setenv(SU.ENV, "2")
    assert SU.keep(ses, arc, "jar_cap", up) is None


def test_words():
    s = SU.words("right", "jar_cap", dict(contact_on="hand_middle_1", felt=dict(deg=5.4)))
    assert s == "closing again the right hand (on: hand_middle_1) pushed jar over by 5 deg before it had the cap: the fingers went back open"


@pytest.mark.parametrize("v", ["0", "1"])
def test_a_turn_with_nothing_wrong(monkeypatch, v):
    ses, did, st = _rig(monkeypatch, v)
    r = _turn(ses, 450)
    assert r["status"] == "reached" and abs(r["turned_deg"] - 450.0) <= 3.0, (r, did)
    assert {d[2] for d in did if d[0] == "turn"} == ({"Keep"} if v == "1" else {"NoneType"}), did
    opens = [i for i, d in enumerate(did) if d[0] == "open"]
    assert opens and all((did[i - 1] == "eased") is (v == "1") and (did[i][1] is None) is (v == "0") for i in opens), did          # the press off first, then slowly


def test_pushed_once_then_taken(monkeypatch):
    ses, did, st = _rig(monkeypatch, "1", tips=(1,))
    r = _turn(ses, 450)
    assert r["status"] == "reached" and not st.fell and abs(r["turned_deg"] - 450.0) <= 3.0, (r, did)


def test_pushed_twice_it_stands_and_is_told(monkeypatch):
    ses, did, st = _rig(monkeypatch, "1", tips=(1, 2))
    r = _turn(ses, 450)
    assert r["reason"] == "grip_lost" and "pushed jar over by" in r["message"] and "fingers went back open" in r["message"] and not st.fell, (r, did)


def test_as_it_was(monkeypatch):
    ses, did, st = _rig(monkeypatch, "0", tips=(1,))
    r = _turn(ses, 450)
    assert r["reason"] == "grip_lost" and st.fell and "grips nothing" in r["message"], (r, did)


class _Line:
    """an arc whose joints are the angle itself; the arm reaches `reach` deg each way, `less` deg less for every mm the arc has moved"""
    axis = [0.0, 0.0, 1.0]

    def __init__(self, reach, less=0.0):
        self.p0, self.c, self.moved, self.reach, self.less = np.array([0.02, 0.0, 0.0]), np.zeros(3), False, reach, less

    def solve(self, x, ang, pull=True):
        return np.array([ang]), abs(math.degrees(ang)) <= self.reach - self.less * 1e3 * abs(self.p0[0] - 0.02) + 1e-6


def _middle(arc):
    A = np.radians(np.arange(-60.0, 61.0, 5.0))
    return SU.Middle(arc, np.zeros(3), (A, A[:, None], A[0], A[-1])), (A, A[:, None], 0.0, A[0], A[-1])


def _deg(r):
    return round(math.degrees(r[2])), round(math.degrees(r[3]))


@pytest.mark.parametrize("mm, less, over, deg", [(6.0, 0.0, 6.0, 60), (6.0, 3.0, 6.0, 40), (6.0, 6.0, 3.0, 40), (6.0, 20.0, 0.0, 60), (2.0, 0.0, 0.0, 60), (40.0, 0.0, 0.0, 60), (60.0, 0.0, 0.0, 60)])
def test_the_hand_comes_back_over_the_cap(mm, less, over, deg):
    arc = _Line(60.0, less)
    m, a = _middle(arc)
    r = m.over(arc, *a, np.array([mm / 1e3, 0.0, 0.001]), np.zeros(1), 0.2)                  # 1 mm of height is the thread's
    assert round(1e3 * r[4], 6) == over and _deg(r) == (-deg, deg)                            # all the way, half of it, or not: too near, no arm for it, knocked away
    assert np.allclose(arc.p0, [0.02 + over / 1e3, 0.0, 0.0]) and np.allclose(arc.c, [over / 1e3, 0.0, 0.0]) and arc.moved is (over > 0.0)


def test_a_cap_on_the_bench_is_not_followed(monkeypatch):
    monkeypatch.setenv(SU.ENV, "4")
    arc = _Line(60.0)
    m, a = _middle(arc)
    assert m.over(arc, *a, np.array([0.02, 0.0, -0.08]), np.zeros(1), 0.2)[4] == 0.0


def test_a_cap_askew_ends_the_stroke():
    up = lambda d: np.array([math.sin(math.radians(d)), 0.0, math.cos(math.radians(d))])          # noqa: E731
    cap = [5.0]
    k = SU.Keep(np.array([0.0, 0, 1]), np.zeros(3), 0.005, up(0.0), lambda: up(0.0), lambda: up(cap[0]))
    assert k.leans(0.0) is None and not k.skew
    cap[0] = 21.0
    assert k.leans(0.0) == pytest.approx(21.0) and k.skew
    k.up_now = lambda: up(7.0)
    assert k.leans(0.0) == pytest.approx(7.0)
    assert SU.skew_words("jar_cap", [(12.0, 21.0), (30.0, 24.0)]) == "; 2 of its strokes ended early, after 12 to 30 deg, because jar_cap stood 21 to 24 deg askew on jar" and SU.skew_words("jar_cap", []) == ""


def test_every_arc_is_solved_from_the_whole_one():
    arc = _Line(60.0, 5.0)
    m, a = _middle(arc)
    go = lambda r, lo, hi, mm: m.over(arc, r[0], r[1], 0.0, lo, hi, np.array([mm / 1e3, 0.0, 0.0]), np.zeros(1), 0.2)
    r = go(a, a[3], a[4], 4.0)
    assert _deg(r) == (-40, 40)                                  # over there the arm ends earlier
    arc.less = 1.0
    r = go(r, r[2], r[3], 4.0)
    assert r[4] == 0.0 and _deg(r) == (-55, 55)                  # the same place, the arm goes further now
    r = go(r, r[2], math.radians(20.0), 9.0)
    assert _deg(r) == (-50, 20)                                  # what the hand met at +20 deg it does not go to again
    r = go(r, r[2], r[3], 0.0)
    assert _deg(r) == (-60, 20)


@pytest.mark.parametrize("other, kg, want", [("1", 0.0022, False), ("0", 0.0022, True), ("1", 0.020, True), (None, 0.0022, True)])
def test_a_2_ml_vial_in_the_other_hand_has_one_rule(monkeypatch, other, kg, want):
    """with 5 a 2 ml vial in the other hand fell under this rule and under HOST2_CAP_OTHER_HAND, which do the opposite with the turning hand; a 20 ml vial stays here"""
    from rua.host2 import cap_other_hand as OTH, light_bodies as LB

    monkeypatch.setattr(LB, "_DONE", {})
    monkeypatch.setenv("HOST2_LIGHT_BODY_G", "3")
    monkeypatch.setenv(SU.ENV, "5")
    monkeypatch.delenv(OTH.ENV, raising=False)
    if other is not None:
        monkeypatch.setenv(OTH.ENV, other)
    ses = types.SimpleNamespace(felt=None, obj_mass={"jar": kg, "jar_cap": 0.0002}, gripped=lambda h: {"left": "jar", "right": "jar_cap"}[h])
    assert SU.free(ses, "jar_cap") is want and SU.mine(ses, "jar_cap", object()) is want
