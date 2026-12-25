"""HOST2_OVER_EDGE (rua/skills/door/over_edge.py): a leaf on a lying hinge that is asked shut: an open hand over its free edge."""
import inspect
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as AF
from rua.skills.door import facts as DF
from rua.skills.door import over_edge as OE

H = np.array([0.66, 0.101, 1.205])                # the mixer's block, PLGA k 84: its hinge line runs from right to left, its plate stands up at 77 deg, shut it lies toward the robot


class Leaf:
    slide, shut, v0, grip_i = False, 0.0, math.radians(77.0), None
    axis, point = np.array([0.0, 1.0, 0.0]), H

    def _R(self, v):                              # columns: hinge line, hinge to free edge, normal
        u = np.array([-math.cos(v), 0.0, math.sin(v)])
        return np.stack([np.array([0.0, 1.0, 0.0]), u, np.cross([0.0, 1.0, 0.0], u)], axis=1)

    def boxes(self, v):
        R = self._R(v)
        return [(H + R[:, 1] * 0.0475, R, np.array([0.1, 0.0475, 0.01]))]

    def leaf(self, v):
        return self.boxes(v)[0]

    def opening(self, v):
        return 1.0

    def toward(self, p, sign):
        t = np.cross(self.axis, np.asarray(p, float) - self.point) * sign
        return t / np.linalg.norm(t)


def sess(room=lambda hand, xyz: True, busy=()):
    asked = []

    def stands_so(bs, hand, xyz, R, shape="open", open_m=None):
        asked.append((hand, [float(x) for x in xyz], shape, np.asarray(R, float)))
        return {"room": room(hand, xyz), "part": None}
    ad = NS(to_action=lambda bs, p: np.asarray(p, float), stands_so=stands_so, hands=lambda bs: ["left", "right"], follows=lambda bs, h, xyz, R, c, k, deg, **kw: abs(deg) - 1.0)
    return NS(ad=ad, bs=None, _o0=lambda: [0.0, 0.0, 0.0], observe=lambda: {"state": {"hands": {h: {"holding": "a vial"} for h in busy}}}, asked=asked, reward_mem={})


@pytest.fixture(autouse=True)
def body(monkeypatch):
    pytest.importorskip("rua.bodies.unitree_g1d_dex3.closing")
    from rua.bodies.unitree_g1d_dex3 import closing as C
    monkeypatch.setattr(AF, "closing", lambda s: C)
    monkeypatch.setattr(AF, "shape_points", lambda s: {"open": C.grip_from_point("open")})
    monkeypatch.setattr(AF, "at", lambda s, p: [float(x) for x in p])
    monkeypatch.setenv("HOST2_OVER_EDGE", "1")
    monkeypatch.setenv("HOST2_TURN_LED", "1")


def test_the_hand_comes_from_above_with_its_fingers_behind_the_plate():
    P = Leaf()
    s = sess()
    rows = OE.places(s, P, P.v0, 0.0)
    assert [r["hand"] for r in rows] == ["left", "right"]
    e = DF.free_edge(P, P.v0)
    for r in rows:
        assert list(r["fingers"]) == [0, 0, -1] and list(r["palm"]) == [-1, 0, 0]           # down, and the palm toward the robot: the outer side looks away from it
        d = np.asarray(r["xyz"]) - e
        assert d[2] == pytest.approx(0.045 * math.sin(P.v0), abs=2e-3) and r["deg"] == pytest.approx(76.0)
    assert {a[2] for a in s.asked} == {"open"}


def test_the_sentence():
    P = Leaf()
    L = OE.lines(sess(busy=("left",)), P, P.v0, 0.0)
    assert len(L) == 1 and L[0].startswith("Over the leaf's free edge an open hand has room, its fingers on the outer side, its thumb on the inner side: fingers down, palm back, that hand's xyz [")
    assert "right hand; from there the arm's joints with column and waist go round the hinge line 76 deg toward the asked value, the room not counted)." in L[0] and "left hand" not in L[0]


def test_as_deep_as_there_is_room_and_nothing_without_room():
    P = Leaf()
    e = DF.free_edge(P, P.v0)
    rows = OE.places(sess(room=lambda h, x: x[2] > e[2] + 0.052), P, P.v0, 0.0)
    assert rows and rows[0]["xyz"][2] > e[2] + 0.05
    s = sess(room=lambda h, x: False)
    assert OE.lines(s, P, P.v0, 0.0) == [] and len(s.asked) <= 2 * len(OE.PAST_M) * len(OE.BESIDE_M)


def test_not_for_a_part_that_is_opened_shut_already_slides_or_stands_on_an_upright_hinge(monkeypatch):
    P, s = Leaf(), sess()
    assert OE.places(s, P, 0.0, P.v0) == [] and OE.places(s, P, math.radians(10.0), 0.0) == []
    P.slide = True
    assert OE.places(s, P, P.v0, 0.0) == []
    P.slide, P.axis = False, np.array([0.0, 0.0, 1.0])
    assert OE.places(s, P, P.v0, 0.0) == [] and not s.asked
    monkeypatch.delenv("HOST2_OVER_EDGE")
    assert OE.lines(s, Leaf(), Leaf.v0, 0.0) == [] and not s.asked
    assert "OE.lines(sess, P, v, goal)" in inspect.getsource(DF.way_lines)


def test_a_bar_that_turns_about_its_own_middle_has_no_free_edge():
    """the vent handle of parr_4591 (k 222): its grip's middle lies on the hinge line"""
    P = Leaf()
    P.grip_i = 0
    assert OE.places(sess(), P, P.v0, 0.0)                                            # a grip off the hinge line: as before
    P.boxes = lambda v: [(H, Leaf()._R(v), np.array([0.005, 0.02, 0.005]))]
    assert OE.places(sess(), P, P.v0, 0.0) == []
