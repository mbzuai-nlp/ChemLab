"""HOST2_POUR_HELD (rua/bodies/unitree_g1d_dex3/tilt_clear.py, rua/skills/pour/more.py): the ways a pour's line names count the vessel in the hand too."""
import re
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_clear_1223 import PUMP, on, the_line
from rua.tests.test_pour_more_1223 import pc      # noqa: F401 - a fixture


class Scene:
    """A wrist that stays clear and a bottle in the hand that comes 1 mm a pose nearer to the balance."""

    def __init__(self, held, at0=0.0405, half=0.030):
        n = 2 if held else 1
        self.lf, self.own, self.links = np.array([0, 2][:n]), np.array([False, False]), ["left_wrist_pitch_link", "held acid_1"][:n]
        self.is_held, self.at0 = np.array([False, True][:n]), at0
        self.half = np.full((int(self.is_held.sum()), 1), half)
        self.slim, self.held_balls = np.minimum(0.006, 0.6 * self.half), [np.array([[0.0, 0.0, 0.0, half]])] if held else []

    def pairs(self, Q):
        D = np.full((len(Q), len(self.links), 2), 0.05)
        if self.is_held.any():
            D[:, 1, 1] = self.at0 - 0.001 * np.arange(len(Q))
        return D


def ask(monkeypatch, held="acid_1", half=0.030, at0=0.0405):
    from rua.bodies.unitree_g1d_dex3 import nearstart as NB, tilt_clear as TC

    asked = []

    def picture(js, q, root, **kw):
        asked.append(kw)
        sc = Scene(bool(kw.get("held")), at0, half)
        picture.sc = sc
        return None, sc

    f = NS(picture=picture, thing=lambda _sc, j: ("bench", "mt_xpr204e")[j])
    monkeypatch.setattr(TC.AW, "finder", lambda ses: f)
    monkeypatch.setattr(TC.AW, "_world", lambda ses, side: (np.eye(3), np.zeros(3)), raising=False)
    monkeypatch.setattr(TC.AW, "_cap_sits", lambda ses, h: False, raising=False)
    monkeypatch.setattr(NB, "_in_hand", lambda *_a: np.zeros(2, bool))
    ses = NS(qdict=lambda q=None: {"a": 0.0}, root_R=np.eye(3), root_p=np.zeros(3), grasp_local=np.zeros(3), gripped=lambda side: held, fitted=lambda h: [], objects={"acid_1": "/W/acid_1"})
    return TC._met(ses, "left", ["a"], {"a": 0.0}, np.linspace(0, 1, 81)[:, None], 80.0), asked


def test_off_the_vessel_is_not_counted(monkeypatch):
    monkeypatch.delenv("HOST2_POUR_HELD", raising=False)
    monkeypatch.setenv("HOST2_START_HELD", "1")
    r, asked = ask(monkeypatch)
    assert r == {} and asked == [{}]


def test_on_the_vessel_ends_the_way_by_moves_own_limit(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_HELD", "1")
    monkeypatch.setenv("HOST2_START_HELD", "0")
    r, asked = ask(monkeypatch)
    assert list(asked[0]["held"]) == ["left"] and asked[0]["held"]["left"] == ["/W/acid_1"]
    assert r["part"] == "held acid_1" and r["thing"] == "mt_xpr204e"
    assert 45.0 <= r["deg"] <= 47.0      # 40.5 mm of air, then the 6 mm that a held thing's coarse balls are allowed


def test_where_it_stands_in_something_already_only_deeper_ends_it(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_HELD", "1")
    r, _ = ask(monkeypatch, at0=-0.020)
    assert 1.0 <= r["deg"] <= 3.0


def test_an_empty_hand_asks_as_before(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_HELD", "1")
    r, asked = ask(monkeypatch, held=None)
    assert r == {} and asked == [{}]


def body(monkeypatch, along, free):
    room, clear, pkg = types.ModuleType("a_body.tilt_room"), types.ModuleType("a_body.tilt_clear"), types.ModuleType("a_body")
    room.reach, pkg.__path__ = lambda bs, side, about, c, deg: deg, []

    def reach(bs, side, about, c, deg):
        m = about[0] > 0.9 and deg > free
        return {"deg": free if m else deg, "joints": deg, "part": "held tube_1" if m else None, "thing": PUMP if m else None}

    clear.reach, clear.along = reach, lambda bs, side: along
    for n, m in (("a_body", pkg), ("a_body.tilt_room", room), ("a_body.tilt_clear", clear)):
        monkeypatch.setitem(sys.modules, n, m)
    return type("S", (), {"__module__": "a_body.session"})()


@pytest.mark.parametrize("lean", (0.0, 40.0))
def test_the_line_says_who_meets_what_and_that_it_is_counted(pc, monkeypatch, lean):      # noqa: F811
    on(monkeypatch, "HOST2_POUR_FACTS", "HOST2_POUR_ROOM", "HOST2_POUR_CLEAR", "HOST2_POUR_WAYS")
    t = the_line(pc, monkeypatch, lean, body(monkeypatch, {"held": {"right": ["x"]}}, 20.0))
    assert re.search(r"\(there tube_1 itself meets " + PUMP + r"\)", t) and "(what stands there now counted, and what the hand holds too)" in t and "without what the hand holds" not in t, t
    t = the_line(pc, monkeypatch, lean, body(monkeypatch, {}, 200.0))
    assert "(what stands there now counted, without what the hand holds)" in t, t


def test_the_part_of_the_robot_as_before():
    x = PM.met({"deg": 10.0, "part": "left_wrist_pitch", "thing": PUMP})
    assert x.met.startswith("there the left wrist") and x.met.endswith("meets " + PUMP) and PM.met({"deg": 10.0, "part": None, "thing": None}).met == ""


def test_a_nameless_part_of_the_room_is_said_in_words(monkeypatch):
    r = {"deg": 10.0, "part": "left_shoulder_pitch", "thing": "Colliders/W2_1"}
    monkeypatch.setenv("HOST2_MESSAGE_NAMES", "1")
    assert PM.met(r).met.endswith("meets the bench or another fixed part of the room")
    assert PM.met(dict(r, thing=PUMP)).met.endswith("meets " + PUMP)
    monkeypatch.setenv("HOST2_MESSAGE_NAMES", "0")
    assert PM.met(r).met.endswith("meets Colliders/W2_1")


def test_a_thin_tube_does_not_go_through_glass_between_two_poses(monkeypatch):
    """12-24 12:46, NMR tube 4 with its foot in the waste bottle: poses 4 deg apart moved the foot by 12 mm, and 4 mm of overlap was allowed: no wall of a bottle ends such a way."""
    from rua.bodies.unitree_g1d_dex3 import nearstart as NB, tilt_clear as TC

    thin, wall, far = 0.0025, 0.0025, 0.178

    class Glass:
        lf, own, links = np.array([2]), np.array([False]), ["held nmr_tube_4"]
        is_held, slim, half = np.array([True]), np.array([[0.6 * thin]]), np.array([[thin]])
        held_balls = [np.array([[0.0, 0.0, -far, thin]])]

        def pairs(self, Q):                                    # the foot goes far * angle to the side; the wall stands 17 to 19.5 mm from the middle
            x = far * np.radians(np.asarray(Q)[:, 0])
            return (np.maximum(0.017 - x, x - 0.017 - wall) - thin)[:, None, None]

    monkeypatch.setenv("HOST2_POUR_HELD", "1")
    f = NS(picture=lambda js, q, root, **kw: (None, Glass()), thing=lambda _sc, j: "waste_org_1")
    monkeypatch.setattr(TC.AW, "finder", lambda ses: f)
    monkeypatch.setattr(TC.AW, "_world", lambda ses, side: (np.eye(3), np.zeros(3)), raising=False)
    monkeypatch.setattr(TC.AW, "_cap_sits", lambda ses, h: False, raising=False)
    monkeypatch.setattr(NB, "_in_hand", lambda *_a: np.zeros(1, bool))
    ses = NS(qdict=lambda q=None: {"a": 0.0}, root_R=np.eye(3), root_p=np.zeros(3), grasp_local=np.zeros(3), gripped=lambda side: "t", fitted=lambda h: [], objects={"t": "/W/t"})
    for m in (24, 23, 31):                                     # 92 deg in poses about 4 deg apart
        r = TC._met(ses, "right", ["a"], {"a": 0.0}, np.linspace(0, 92.0, m)[:, None], 92.0, 0.0)
        assert r["part"] == "held nmr_tube_4" and 4.0 <= r["deg"] <= 6.5, r
