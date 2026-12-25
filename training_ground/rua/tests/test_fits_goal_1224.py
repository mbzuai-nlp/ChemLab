"""HOST2_FITS_GOAL (rua/skills/door/fits_goal.py): a slide's holds are asked where the asked value takes the grip, too."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as AF
from rua.skills.door import facts as DF
from rua.skills.door import far as FAR
from rua.skills.door import fits_goal as FG
from rua.skills.door.swing import Part

I3 = np.eye(3)
Q = [0.0, 0.0, 0.0, 1.0]
HOLDS = [("right", "forward", "down", [0.65, 0.12, 1.10], Q, "power", 0.15), ("left", "forward", "down", [0.65, 0.12, 1.10], Q, "power", 0.15), ("right", "down", "forward", [0.65, 0.12, 1.20], Q, "pinch", 0.04)]


OWN = ("A push without a hold also moves it toward the asked value on the side of its grip that looks along [1.0, 0.0, 0.0] (52 mm wide, 4 mm of it out of the leaf, the middle of that at "
       "[0.66, 0.12, 1.085]), pushed along [-1.0, 0.0, 0.0].")


def cover():
    """A cover 240 mm deep that slides 165 mm toward the robot to shut; a low ridge across it is its grip."""
    return Part("prismatic", (0.75, 0.12, 1.08), (1.0, 0, 0), [((0.75, 0.12, 1.08), I3, (0.12, 0.11, 0.003)), ((0.65, 0.12, 1.0825), I3, (0.009, 0.026, 0.0045))], opens=1.0, v0=0.165)


def sess(ok):
    asked = []

    def openings(bs, h, poses, tried=None):
        ((shape, (xyz, _R)),) = poses.items()
        asked.append((h, shape, [round(float(x), 3) for x in xyz], tried[shape]))
        r = ok(h, shape)
        return {} if r is None else {shape: [tried[shape][0] / 1e3] if r is True else [tried[shape][-1] / 1e3] if r else []}
    ad = NS(openings=openings, to_action=lambda bs, p: np.asarray(p, float), hands=lambda bs: ("left", "right"), base_xy_yaw=lambda bs: (0.0, 0.0, 0.0))
    return NS(ad=ad, bs=None, _o0=lambda: [0.0, 0.0, 0.0], step={"instrument": "i", "gesture": {"joint": "j"}}, observe=lambda: {"state": {}}), asked


@pytest.fixture(autouse=True)
def grip(monkeypatch):
    G = {"grip": {"c": [0.65, 0.12, 1.0825], "h": [0.026, 0.009, 0.0045]}}
    monkeypatch.setattr(AF, "part_geometry", lambda *a, **k: G)
    monkeypatch.setattr(AF, "way", lambda s, n: [round(float(x) + 0.0, 2) for x in n])
    monkeypatch.setattr(AF, "at", lambda s, q: [round(float(x), 3) for x in q])
    return G["grip"]


def test_it_asks_at_the_place_the_asked_value_takes_the_grip_to_with_the_hand_closed_to_it(monkeypatch):
    monkeypatch.setenv("HOST2_FITS_GOAL", "1")
    s, asked = sess(lambda h, shape: shape == "pinch")
    L = FG.lines(s, cover(), 0.165, 0.0, HOLDS, 0.018)
    assert [a[2] for a in asked] == [[0.485, 0.12, 1.1], [0.485, 0.12, 1.1], [0.485, 0.12, 1.2]] and asked[0][3] == (22, 86, 150) and asked[2][3] == (22, 31, 40)
    assert L == ["Such a hold stands clear at the asked opening too: fingers down, palm forward, shape pinch (right hand).",
                 "Not clear at the asked opening, where the hand would be inside a fixed thing: fingers forward, palm down, shape power (right or left hand).", OWN]


def test_nothing_is_added_where_every_hold_goes_all_the_way_or_nobody_can_say(monkeypatch):
    monkeypatch.setenv("HOST2_FITS_GOAL", "1")
    for r in (True, None):
        assert FG.lines(sess(lambda h, shape, r=r: r)[0], cover(), 0.165, 0.0, HOLDS, 0.018) == []
    s, asked = sess(lambda h, shape: False)
    assert FG.lines(s, cover(), 0.165, 0.0, [], 0.018) == [] == FG.lines(s, cover(), 0.0, 0.0, HOLDS, 0.018) == FG.lines(s, cover(), 0.165, 0.0, HOLDS, None) and not asked
    hinge = Part("revolute", (0.7, 0.6, 0.0), (0, 0, 1.0), cover().boxes(0.165), opens=-1.0)
    assert FG.lines(s, hinge, 0.0, 1.5, HOLDS, 0.018) == [] and not asked
    assert FG.lines(s, cover(), 0.165, 0.0, HOLDS, 0.018)[0].startswith("Clear now, but not at the asked opening")
    monkeypatch.setenv("HOST2_FITS_GOAL", "0")
    assert FG.lines(s, cover(), 0.165, 0.0, HOLDS, 0.018) == []


def test_the_start_text_then_names_the_sides_too_and_is_as_before_without_the_switch(monkeypatch):
    P = cover()
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.delenv("HOST2_FITS_SHUT", raising=False)
    monkeypatch.setattr(DF, "moving", lambda s: (P, "mm", "lid", 0.165, 0.0))
    monkeypatch.setattr(DF, "near_grips", lambda *a: [])
    monkeypatch.setattr(DF, "recess_lines", lambda *a: [])
    monkeypatch.setattr(DF, "fits_line", lambda s, P_, v, seen=None: seen.extend(HOLDS) or ["HOLDS."])
    monkeypatch.setattr(FAR, "push_lines", lambda *a: ["SIDES."])
    monkeypatch.setattr(FAR, "held_lines", lambda *a: [])
    monkeypatch.setattr(FAR, "start_lines", lambda *a: [])
    s, _ = sess(lambda h, shape: shape == "pinch")
    monkeypatch.setenv("HOST2_FITS_GOAL", "0")
    assert DF.way_lines(s) == ["HOLDS."]
    monkeypatch.setenv("HOST2_FITS_GOAL", "1")
    L = DF.way_lines(s)
    assert L[0] == "HOLDS." and L[1].startswith("Such a hold") and L[2].startswith("Not clear") and L[3:] == [OWN, "SIDES."]
    s, _ = sess(lambda h, shape: True)
    assert DF.way_lines(s) == ["HOLDS."]


def test_the_low_side_of_the_grip_is_named_only_where_it_drives_and_stands_out_of_the_leaf(grip):
    s, _ = sess(lambda h, shape: False)
    P = cover()
    assert FG.own_side(s, P, 0.165, 0.0) == [OWN]
    grip["c"][0] = 0.485
    assert "looks along [-1.0, 0.0, 0.0]" in FG.own_side(s, P, 0.0, 0.165)[0]
    grip["c"][0] = 0.65
    high = Part("prismatic", (0.75, 0.12, 1.08), (1.0, 0, 0), [((0.75, 0.12, 1.08), I3, (0.12, 0.11, 0.003)), ((0.65, 0.12, 1.093), I3, (0.009, 0.026, 0.009))], opens=1.0, v0=0.165)
    grip["c"][2] = 1.093
    assert FG.own_side(s, high, 0.165, 0.0) == []        # (far.push_lines names that one)
    flush = Part("prismatic", (0.75, 0.12, 1.08), (1.0, 0, 0), [((0.75, 0.12, 1.08), I3, (0.12, 0.11, 0.003)), ((0.65, 0.12, 1.080), I3, (0.009, 0.026, 0.0045))], opens=1.0, v0=0.165)
    grip["c"][2] = 1.080
    assert FG.own_side(s, flush, 0.165, 0.0) == []
    bare = Part("prismatic", (0.75, 0.12, 1.08), (1.0, 0, 0), [((0.75, 0.12, 1.08), I3, (0.12, 0.11, 0.003))], opens=1.0, v0=0.165)
    assert FG.own_side(s, bare, 0.165, 0.0) == []


def test_clear_there_only_wide_open_is_not_clear(monkeypatch):
    """The hood's sash, fingers up: at the asked opening the hand has room 100 mm open, not closed to the grip; held is how it gets there."""
    monkeypatch.setenv("HOST2_FITS_GOAL", "1")
    s, _ = sess(lambda h, shape: "wide")
    assert FG.lines(s, cover(), 0.165, 0.0, HOLDS, 0.018)[0].startswith("Clear now, but not at the asked opening")
    assert FG.lines(s, cover(), 0.165, 0.130, HOLDS, 0.018) == []        # (a way of 35 mm: the part itself is still there)
