"""HOST2_STAND_NOTCH: the way back into the stand goes by the ring that holds the tool there; one measurement for all (rua/skills/_stand.py)."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F, _now as NW, _stand as SD, _tool_words as TW

UP = (0.0, 0.0, 0.0, 1.0)
DIRS = [np.array([math.cos(2 * math.pi * k / 24), math.sin(2 * math.pi * k / 24), 0.0]) for k in range(24)]


def fork(lo, hi, open_deg, half=62.0, name="Prop_tool_stand_x/head"):
    """a ring from height lo to hi, open towards open_deg (half that wide on each side)"""
    def look(x, d):
        a = (math.degrees(math.atan2(d[1], d[0])) - open_deg + 180.0) % 360.0 - 180.0
        return (0.012, name) if lo <= x[2] <= hi and abs(a) > half else None
    return look


def test_the_ring_its_heights_and_its_open_side():
    axis = [np.array([0.0, 0.0, z]) for z in np.arange(0.1, 0.4, 0.008)]
    r = SD.ring_of(axis, fork(0.25, 0.28, 180.0), DIRS)
    e = r["open"] / np.linalg.norm(r["open"])
    assert np.allclose(e, [-1, 0, 0], atol=1e-6) and 0.25 <= axis[r["lo"]][2] and axis[r["hi"]][2] <= 0.28 and r["who"] == "tool_stand_x"
    assert SD.ring_of(axis, lambda x, d: None, DIRS) is None                                                       # nothing round it
    r = SD.ring_of(axis, lambda x, d: (0.01, "tube") if 0.2 < x[2] < 0.22 else None, DIRS)                          # closed all round: a ring without an open side
    assert float(np.linalg.norm(r["open"])) < 1e-9
    assert SD.ring_of(axis, lambda x, d: (0.05, "wall"), DIRS) is None                                              # a wall 50 mm away is no ring


def lean(deg, az):
    t, a = math.radians(deg), math.radians(az)
    return np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])


@pytest.mark.parametrize("f0,most", [(0.264, 4.5), (0.146, 8.0), (0.1585, 7.5)])                                   # the 10 mL, the 1 mL, the 200 uL
def test_the_shaft_is_right_and_the_tip_near(f0, most):
    g, way = (0.40, -0.10, 1.30), (0.30, 0.20, -0.05)
    assert np.allclose(TW.notch_place(g, way, (0, 0, 1), f0), np.add(g, way) + [0, 0, SD.LIFT_M])
    for deg in np.arange(0.5, most, 0.5):
        for az in range(0, 360, 45):
            u = lean(deg, az)
            tip = np.asarray(TW.notch_place(g, way, u, f0)) - g - way
            shaft = tip + f0 * (u - [0, 0, 1])
            assert np.hypot(*tip[:2]) <= TW.TIP_OFF_M + 1e-3 and np.hypot(*shaft[:2]) <= TW.SIDE_M + 1e-3
            assert np.linalg.norm(tip) < SD.TAKES_M - 0.004 and deg < SD.TAKES_DEG                                   # let go there, the stand takes it
    assert TW.notch_place(g, way, lean(11.0, 30), f0) is None


def _case(monkeypatch, u, look, open_=(-1.0, 0.0, 0.0), r="ring"):
    """the 10 mL pipette in the right hand, its tip at [0.4, -0.1, 0.9], home 0.30 ahead; look(mm out, turn about the upright of the hand) -> move()'s answer"""
    g, tip, u = np.array([0.4, -0.1, 0.9]) + 0.32 * u, np.array([0.4, -0.1, 0.9]), np.asarray(u)
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [float(c) for c in g])
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "way", lambda _s, d, k=2: [round(float(c), k) for c in d])
    calls = []
    monkeypatch.setattr(SD, "ring", lambda inner, n: calls.append(n) or (None if r is None else {"home": None, "open": None if open_ is None else np.asarray(open_), "lo_m": 0.25, "hi_m": 0.278, "who": "s"}))
    asked = []

    def would(_b, h, p, R):
        turn = round(math.degrees(math.atan2(R[1][0], R[0][0])))
        asked.append((np.asarray(p, float), turn))
        return look(p, turn)
    s = NS(inner=None, bs=NS(hand_pose=lambda h: (g.copy(), np.eye(3))), reward_mem={}, ad=NS(would=would, observe=lambda b: {"hands": {"right": {"quat_xyzw": UP}}}))
    n = {"what": "back", "open": "[-1.0, 0.0, 0.0] (back)", "way": [0.30, 0.0, 0.0], "hand_at": None, "hand_ypr": None}
    TW.into_the_stand(s, NS(name="p10", verb="pipette"), "right", n, [float(c) for c in tip], tip, 0.32 * u)
    return n, asked, s, calls


FREE, IN = {"free": True}, {"free": False, "why": "goal_inside", "part": "held_tool", "thing": "tool_stand_x", "mm": 7.0}


def test_a_clear_place_and_the_one_before_the_opening(monkeypatch):
    n, asked, s, calls = _case(monkeypatch, lean(2, 90), lambda p, t: FREE)
    assert n["hand_ypr"] is None and n["lift_mm"] == 8.0 and n["ways"]["inside"] is None and n["ways"]["short"] is None
    assert n["ways"]["front"][0] == 60 and np.allclose(n["ways"]["front"][1], np.add(n["hand_at"], [-0.06, 0, 0]))
    assert np.allclose(asked[0][0], n["hand_at"], atol=1e-3) and calls == ["p10"]                                   # what is asked is what is named
    assert TW.stand_words(n, "right").startswith("; 60 mm out on the open side, before the opening: the right hand at [")


def test_too_much_lean_is_turned_upright_and_every_named_place_says_how(monkeypatch):
    n, asked, _s, _c = _case(monkeypatch, lean(9, 0), lambda p, t: FREE)
    assert n["hand_ypr"] == [0, -9, 0] and np.allclose(n["hand_at"], [0.70, -0.1, 0.9 + 0.008 + 0.32], atol=2e-3)    # the tool upright over its place, the hand straight above its end
    assert "ypr [0, -9, 0]" in TW.stand_words(n, "right")


def test_blocked_turned_as_now_the_nearest_turn_that_is_clear_is_named(monkeypatch):
    n, asked, _s, _c = _case(monkeypatch, lean(2, 0), lambda p, t: FREE if t == -30 else IN)
    assert n["ways"]["inside"]["thing"] == "tool_stand_x" and n["ways"]["short"] is None and n["ways"]["turned"]["turn"] == -30
    t = TW.stand_words(n, "right")
    assert "there the held tool would be 7 mm inside tool_stand_x; upright and turned 30 deg about the upright to the right it stands clear there: the right hand at [" in t and "either" not in t
    n, *_ = _case(monkeypatch, lean(2, 0), lambda p, t: IN)
    assert "turned" not in n["ways"] and "does not stand clear" in TW.stand_words(n, "right")


def test_no_place_is_named_from_which_the_stand_would_not_take_it(monkeypatch):
    seen = []
    TW.ways_out(lambda p, R: seen.append(round(1e3 * float(p[0]))) or IN, (np.zeros(3), np.eye(3)), [0, 0, 0], np.array([1.0, 0, 0]), np.array([0.012, 0.0, 0.008]))
    assert seen == [0, 5, 60, 80, 100, 120]                                                                          # 12 mm + 10 mm and 8 mm up are more than 22
    seen.clear()
    TW.ways_out(lambda p, R: seen.append(round(1e3 * float(p[0]))) or IN, (np.zeros(3), np.eye(3)), [0, 0, 0], np.array([1.0, 0, 0]), np.array([0.0, 0.0, 0.008]))
    assert seen == [0, 5, 10, 15, 20, 60, 80, 100, 120]


def test_the_same_question_is_asked_once_and_a_tool_without_a_ring_goes_as_before(monkeypatch):
    n, asked, s, calls = _case(monkeypatch, lean(1, 0), lambda p, t: FREE)
    k = len(asked)
    TW.into_the_stand(s, NS(name="p10", verb="pipette"), "right", dict(n, hand_at=None), [0.4, -0.1, 0.9], np.array([0.4, -0.1, 0.9]), 0.32 * lean(1, 0))
    assert len(asked) == k and calls == ["p10"]
    seen = []
    monkeypatch.setattr(TW, "stand_ways", lambda *a: seen.append(a) or {"inside": None})
    n, asked, _s, _c = _case(monkeypatch, lean(2, 0), lambda p, t: FREE, r=None)
    assert seen and "lift_mm" not in n and not asked


def test_the_line_says_that_place_and_only_then(monkeypatch):
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "left", "held": True, "docked": False, "loaded": False, "from": "a", "to": "b", "done": 1, "loads": 1, "ml": 1.0, "spilled": False, "off_mm": 300.0, "at": [0.5, 0.0, 1.0],
         "end": "the tip's end", "lean": {"deg": 2, "about": [1, 0, 0]}, "next": {"what": "back", "way": [0.3, 0.2, 0.0], "open": "[-1.0, 0.0, 0.0] (back)", "hand_at": [0.7, 0.1, 1.258], "hand_ypr": None, "words": True, "lift_mm": 8.0}}
    t = NW._t_tool(d)
    assert "the tool stands right over its place in the stand, 8 mm above it, with the left hand at [0.700, 0.100, 1.258], turned as now" in t and "let go within 25 mm and 12 deg" in t
    d["next"].pop("lift_mm")
    assert "the tool is in its place with the left hand at" in NW._t_tool(d)
    monkeypatch.delenv("HOST2_STAND_NOTCH", raising=False)
    assert not TW.notch_on()


def test_no_way_is_looked_for_and_the_setting_is_given_back(monkeypatch):
    f, seen = NS(goal_only=False), []
    real = NS(_finder=f)
    with pytest.raises(RuntimeError):
        with TW.place_only(real):
            seen.append(f.goal_only)
            raise RuntimeError
    assert seen == [True] and f.goal_only is False
    with TW.place_only(NS()):                                # a body without a finder yet: nothing to set
        pass
    s = NS(bs=NS(_finder=f, hand_pose=lambda h: (np.zeros(3), np.eye(3))), reward_mem={}, ad=NS(would=lambda *a: seen.append(f.goal_only) or {"free": True}))
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [0.0, 0.0, 0.0])
    TW.stand_ways(s, NS(name="p"), "right", {"hand_at": [0.7, 0.2, 1.2], "open": "[-1.0, 0.0, 0.0] (back)"})
    assert len(seen) > 2 and all(seen) and f.goal_only is False


# ------------------------------------------------------------------------------------------------ the places in the order of the way
def _line(n):
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "a", "to": "b", "done": 1, "loads": 1, "ml": 1.0, "spilled": False, "off_mm": 300.0, "at": [0.5, 0.0, 1.0],
         "end": "the tip's end", "lean": {"deg": 2, "about": [1, 0, 0]}, "next": dict(n, words=True)}
    return NW._t_tool(d)


def test_the_way_in_names_the_place_before_the_opening_first(monkeypatch):
    n, *_ = _case(monkeypatch, lean(2, 90), lambda p, t: FREE)
    t = _line(n)
    front, last = (NW.xyz(n["ways"]["front"][1]), NW.xyz(n["hand_at"]))
    assert f"; the right hand's places on the way into it, turned as now: {front} before its opening, 60 mm out on the open side; {last} straight in from there, the tool right over its place, 8 mm above it; let go within 25 mm" in t
    assert t.count(last) == 1 and "stands right over its place in the stand" not in t and "the stand is open only towards" in t


def test_upright_both_places_with_that_turn(monkeypatch):
    n, *_ = _case(monkeypatch, lean(9, 0), lambda p, t: FREE)
    assert "places on the way into it, turned to ypr [0, -9, 0]: [" in _line(n)


@pytest.mark.parametrize("way, out", [((0.041, 0.058, -0.009), 71), ((0.007, 0.010, -0.008), 12), ((-0.02, -0.02, 0.0), None), ((-0.032, -0.564, -0.044), None), ((0.041, 0.058, -0.09), None), ((0.06, -0.035, 0.0), None)])
def test_before_the_opening_is_told_from_the_way(way, out):
    assert TW.before_opening(way, np.array([-0.5, -0.87, 0.0])) == out and TW.before_opening(way, None) is None              # the first three: lab 4 k 4 by hand


def test_standing_before_the_opening_only_the_last_place_is_named(monkeypatch):
    n, *_ = _case(monkeypatch, lean(2, 90), lambda p, t: FREE)
    n["before_mm"] = 71
    t = _line(n)
    assert "; it is before the opening now; the tool right over its place, 8 mm above it, straight in from here: the right hand at " + NW.xyz(n["hand_at"]) + ", turned as now; let go" in t and "60 mm" not in t


def test_a_place_that_is_not_clear_is_told_as_before(monkeypatch):
    n, *_ = _case(monkeypatch, lean(2, 0), lambda p, t: FREE if t == -30 else IN)
    t = _line(n)
    assert TW.way_in_words(n, "right") == "" and "the tool stands right over its place in the stand, 8 mm above it, with the right hand at" in t and "it stands clear there: the right hand at [" in t


def test_as_good_as_in_its_place_the_way_out_again_is_not_named(monkeypatch):
    n, *_ = _case(monkeypatch, lean(2, 90), lambda p, t: FREE)
    n["before_mm"] = 12                                                                                              # by hand 12-23 20:44: 14 mm from its place, the line named the place before the opening again
    t = _line(n)
    assert "opening" not in t.split("is open only towards")[1] and "; the tool right over its place, 8 mm above it, straight in from here: the right hand at " + NW.xyz(n["hand_at"]) in t
