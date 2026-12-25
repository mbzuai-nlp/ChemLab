"""HOST2_WAY_TOLD (default 0): a named hold of an empty hand to which move() finds no way (rua/skills/_way_told.py; acetanilide k 39, the bottle in the toxics cabinet)."""
from types import SimpleNamespace as NS

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F, _way_told as WT

SIDE, TURNED, FAR = (0, (0, 0, -90), "pinch", 0.412, [0.126]), (30, (30, 15, 0), "pinch", 0.443, [0.09, 0.126]), (60, (60, 0, -90), "pinch", 0.412, [0.126])
MID = [0.533, 0.347, 0.412]


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv("HOST2_WAY_TOLD", "1")
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: {k: C.grip_from_point(k) for k in ("pinch", "power")})

    def make(ways_open):
        asked = []

        def way_in(bs, h, xyz, R, shape, open_m):
            asked.append((round(float(R[2][2]), 1), shape, open_m))
            return bool(ways_open(R))
        return NS(ad=NS(way_in=way_in), bs=None), asked
    return make


level = lambda R: abs(R[2][2]) < 0.5      # noqa: E731 - the palm to the side


def test_no_way_to_the_first_one_the_turned_ones_are_named(lab):
    s, asked = lab(lambda R: not level(R))
    got = WT.with_way(s, {"n": "a"}, "left", MID, [SIDE], lambda: [TURNED, FAR])
    assert got == [TURNED] and WT.said(s, {"n": "a"}, [("left", got)]) == ""
    assert len([a for a in asked if a[0] == 0.0]) == 4 and (1.0, "pinch", 0.09) in asked                              # "none" is asked twice (two turns), a way once


def test_a_way_is_there_the_list_stays_and_nothing_more_is_asked(lab):
    s, _a = lab(lambda R: True)
    assert WT.with_way(s, {"n": "a"}, "left", MID, [SIDE], lambda: pytest.fail("not asked")) == [SIDE] and WT.said(s, {"n": "a"}, [("left", [SIDE])]) == ""


def test_no_way_at_all_is_said(lab):
    s, _a = lab(lambda R: False)
    assert WT.with_way(s, {"n": "a"}, "left", MID, [SIDE], lambda: [FAR]) == [SIDE]
    assert WT.said(s, {"n": "a"}, [("left", [SIDE]), ("right", [])]) == " From where the left hand is now no way was found to it."
    assert WT.with_way(s, {"n": "a"}, "left", MID, [SIDE, TURNED], lambda: None) == [SIDE, TURNED]
    assert WT.said(s, {"n": "a"}, [("left", [SIDE, TURNED])]) == " From where the left hand is now no way was found to any of its holds."


def test_one_of_two_has_none(lab):
    s, _a = lab(lambda R: not level(R))
    WT.with_way(s, {"n": "a"}, "left", MID, [SIDE, TURNED], lambda: [])
    assert WT.said(s, {"n": "a"}, [("left", [SIDE, TURNED])]) == " From where the left hand is now no way was found to its hold with yaw_deg 0, pitch_deg 0, roll_deg -90."


def test_off_or_a_body_that_does_not_say(lab, monkeypatch):
    s = NS(ad=NS(), bs=None)
    assert WT.with_way(s, {"n": "a"}, "left", MID, [SIDE], lambda: [TURNED]) == [SIDE] and WT.said(s, {"n": "a"}, [("left", [SIDE])]) == ""
    s2, _a = lab(lambda R: False)
    WT.with_way(s2, {"n": "a"}, "left", MID, [SIDE], lambda: [])
    monkeypatch.setenv("HOST2_WAY_TOLD", "0")
    assert WT.said(s2, {"n": "a"}, [("left", [SIDE])]) == ""
