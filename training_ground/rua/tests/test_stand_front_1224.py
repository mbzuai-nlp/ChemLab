"""HOST2_STAND_FRONT: the place before a tool stand's opening where the tool's thin end has room, higher where something stands low there (rua/skills/_stand_front.py, _twohand/thinheld.at_goal)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rua.skills import _now as NW, _stand_front as SF, _tool_words as TW


def _load(name):
    sp = importlib.util.spec_from_file_location(name + "_sf", Path(__file__).with_name(name + ".py"))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


SN, TH_, SIDE = _load("test_stand_notch_1223"), _load("test_thin_held_1223"), np.array([-1.0, 0.0, 0.0])
FREE, BOX = {"free": True}, {"free": False, "why": "goal_inside", "part": "held tool", "thing": "litesizer", "mm": 8}


def test_clear_at_the_height_of_its_place_the_same_two_numbers_as_before():
    assert SF.front(lambda v: FREE, lambda v: FREE, [0.7, 0.2, 1.3], SIDE, (60, 80)) == [60, [0.64, 0.2, 1.3]]
    assert SF.front(lambda v: FREE if v[0] < -0.07 else BOX, lambda v: FREE, [0.7, 0.2, 1.3], SIDE, (60, 80)) == [80, [0.62, 0.2, 1.3]]


def test_something_low_before_the_opening_the_lowest_height_with_room():
    b = SF.front(lambda v: FREE if v[2] > 0.083 else BOX, lambda v: FREE, [0.7, 0.2, 1.3], SIDE, (60, 80))
    assert b == [60, [0.64, 0.2, 1.4], {"up_mm": 100, "thing": "litesizer"}]
    assert SF.front(lambda v: BOX, lambda v: FREE, [0.7, 0.2, 1.3], SIDE, (60, 80)) is None                                # no height has room
    assert SF.front(lambda v: FREE if v[2] > 0.083 else BOX, lambda v: BOX, [0.7, 0.2, 1.3], SIDE, (60, 80)) is None      # over its place there is none
    seen = []
    assert SF.front(lambda v: seen.append(v[2]) or {"free": False, "why": "IK_UNREACHABLE"}, lambda v: FREE, [0.7, 0.2, 1.3], SIDE, (60, 80)) is None and seen == [0.0, 0.0]


def _low_box(monkeypatch, on="1"):
    monkeypatch.setenv("HOST2_STAND_FRONT", on)
    class F:                                                   # the body's finder: how the place is asked
        goal_only = False
    f = F()
    monkeypatch.setattr(SN, "NS", lambda _ns=SN.NS, **kw: _ns(**(dict(kw, _finder=f) if "hand_pose" in kw else kw)))
    home = 1.228                                               # the hand's height with the tool over its place (_case: tip 0.9 + 8 mm + 320 mm)
    return SN._case(monkeypatch, SN.lean(2, 90), lambda p, t: BOX if f.goal_only == "thin" and p[0] < 0.67 and p[2] < home + 0.083 else FREE)


def test_the_line_names_three_places_from_the_vessel_two_before_the_opening_one_over_the_place(monkeypatch):
    n, *_ = _low_box(monkeypatch)
    up, x, a = n["ways"]["front"][2], n["ways"]["front"][1], n["hand_at"]
    assert up == {"up_mm": 100, "thing": "litesizer"} and x[2] == pytest.approx(a[2] + 0.1, abs=2e-3)
    t = SN._line(n)
    assert f"places on the way into it, turned as now: {NW.xyz(x)} before its opening, 60 mm out on the open side and 100 mm higher than the last place (lower, litesizer stands in the way there); " in t
    assert f"{NW.xyz([a[0], a[1], a[2] + 0.1])} straight in from there; {NW.xyz(a)} straight down from there, the tool right over its place, 8 mm above it; let go within" in t
    m = dict(n, way=[0.06, 0.0, -0.1])                                                                                     # it is at the first place
    assert "it is before the opening now, over litesizer; " in SN._line(m) and "mm out on the open side" not in SN._line(m) and f"{NW.xyz(a)} straight down from there" in SN._line(m)
    m = dict(n, way=[0.002, 0.004, -0.1])                                                                                  # over its place
    assert f"it is over its place now; straight down from here: the right hand at {NW.xyz(a)}, turned as now, the tool right over" in SN._line(m)


def test_off_the_line_is_the_one_of_before(monkeypatch):
    n, *_ = _low_box(monkeypatch, "0")
    assert len(n["ways"]["front"]) == 2 and "higher than" not in SN._line(n) and "before its opening, 60 mm out on the open side; " in SN._line(n)


def test_the_words_behind_a_place_that_is_not_lined_up():
    n = {"ways": {"inside": None, "short": None, "front": [60, [0.64, 0.2, 1.4], {"up_mm": 100, "thing": "litesizer"}]}}
    assert TW.stand_words(n, "left") == "; 60 mm out on the open side and 100 mm higher (lower, litesizer stands in the way there), before the opening: the left hand at [0.640, 0.200, 1.400]"


def test_a_thin_end_through_a_plate_has_no_room_at_that_place():
    """The shaft of 4 mm (at the goal from z 0.96 to 1.20) goes through a plate of 10 mm there: never as deep in it as a held thing may be (10 mm), so the look at a place called it clear."""
    ta = TH_.ta

    def ask(how, z):
        F, q, kw = TH_._held([ta.box("/r/plate", -1, (0.45, 0.05, z), (0.20, 0.12, 0.010))])
        F.goal_only = how
        w = ta.go(F, q, "left", TH_.GOAL, **kw)[0]
        return ((w.info.get("goal_inside") if w is not None else None) or {}).get("thing")
    assert [ask(h, 1.02) for h in (True, "thin")] == [None, "plate"]
    assert [ask(h, 0.93) for h in (True, "thin")] == [None, None]                                     # under its end: room
