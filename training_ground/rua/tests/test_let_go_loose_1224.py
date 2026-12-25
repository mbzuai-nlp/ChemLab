"""HOST2_LET_GO_LOOSE (rua/skills/_let_go.py, rua/bodies/unitree_g1d_dex3/let_go.py): over a flat pad, how far the hand opens before a finger meets another loose container."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies._twohand import around as AR
from rua.bodies._twohand.roomshapes import RoomShapes
from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import let_go as BL
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2 import hand_words as HW
from rua.skills import _facts as F
from rua.skills import _let_go as LG
from rua.tests.test_doors6_1223 import ses  # noqa: F401
from rua.tests.test_let_go_1223 import sess, thing
from rua.tests.test_top_ways_turned_1223 import vial  # noqa: F401

AT, YPR = [0.510, -0.248, 1.017], (0, 40, 0)            # acetanilide k 48 (slot 61): the told pose of the right hand round the bottle on hood_pad:P3; the aniline bottle stands 95 mm further on


def box(path, i, at, half):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = (2.0 * h for h in half)
    m[3, :3] = at
    return (path, i, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m)


@pytest.fixture
def bench(monkeypatch, ses):  # noqa: F811
    """A plate (fixed) at the left of the place and a bottle that stands loose ahead of it, in the frame of the calls."""
    ses.M, ses.q, ses.root_R, ses.root_p = {h: np.array(S.PALM_IN_HAND[h]) for h in ("left", "right")}, ses.tgt.copy(), np.eye(3), ses.pAc.copy()
    w = lambda p: [float(c) for c in np.asarray(ses.oA) + np.asarray(ses.RA) @ np.asarray(p, float)]      # noqa: E731
    rows = [box("/w/plate", 0, w([0.585, -0.150, 0.96]), (0.04, 0.05, 0.04)), box("/w/aniline_100ml/wall", 1, w([0.605, -0.248, 0.9975]), (0.028, 0.028, 0.0525))]
    room = RoomShapes.of_rows(rows, ["/w/plate", "/w/aniline_100ml"], [(np.eye(3), np.zeros(3))] * 2)
    f = AR.Finder(AW.body_of(ses.K, KM.ROOT), lambda: room)
    monkeypatch.setattr(AW, "finder", lambda s: f)
    monkeypatch.setattr(AW, "on", lambda: True)
    ses._name = lambda p: str(p).split("/")[2]
    ses.qdict = lambda q=None: {n: float((ses.q if q is None else q)[i]) for n, i in ses.J.items()}
    return ses


def room(b, open_m, **k):
    R = np.asarray(HW.rot_ypr(*YPR))
    return BL.room(b, "right", np.asarray(AT) - R @ np.asarray(C.of_hand(C.grip_from_point("power"), "right")), R, "power", open_m, **k)


def test_only_the_named_things_are_looked_at(bench):
    assert BL.bodies(bench, ("aniline_100ml", "aniline_100ml_cap")) == [1] and BL.bodies(bench, ("nobody",)) == []
    all_, mine = room(bench, 0.046), room(bench, 0.046, only=("aniline_100ml",))
    assert 80 <= mine["mm"] <= 128 and "aniline" in mine["met"] and not mine["open"]      # in the lab, a round bottle: 96 and 111 mm touched nothing, at 120 the finger is at it; a box has corners: 88
    assert "plate" not in str(mine["met"]) + str(mine["open_met"])
    assert all_["mm"] is None or all_["mm"] <= mine["mm"]
    assert room(bench, 0.046, only=("nobody",)) is None


def lab(monkeypatch, ses, vial, seen):  # noqa: F811
    s = sess(monkeypatch, ses, vial)
    s.inner = NS(handled=["beaker_a", "bottle_b"], scene=NS(cid_of={"beaker_a": "vial_2ml_1", "bottle_b": "aniline_100ml"}))
    monkeypatch.setattr(BL, "room", lambda *a, **k: seen.append(k) or {"mm": 84, "most": 177, "met": "x", "open": False, "open_met": "x"})
    ses._name = lambda p: "aniline_100ml"
    return s


def test_over_a_flat_pad_the_words_come_for_a_loose_container_only_with_the_switch(monkeypatch, vial, ses):  # noqa: F811
    seen = []
    s = lab(monkeypatch, ses, vial, seen)
    monkeypatch.setenv(LG.ENV, "1")
    d = thing(tol_mm=[47.0, 25.0])
    LG.add(s, d)
    assert "opens" not in d["place"] and not seen                                      # as before
    monkeypatch.setenv("HOST2_LET_GO_LOOSE", "1")
    LG.add(s, d)
    assert seen == [{"only": ["aniline_100ml", "aniline_100ml_cap"]}]                    # the thing itself (vial_2ml_1) is not among them
    assert LG.text(d).endswith("one meets aniline_100ml")
    d = thing(tol_mm=[20.0, 25.0])                                                       # a rack: everything is looked at, as before, and not the pad's answer
    LG.add(s, d)
    assert seen[1:] == [{}]
    monkeypatch.setenv(LG.ENV, "0")
    d = thing(tol_mm=[47.0, 25.0])
    LG.add(s, d)
    assert "opens" not in d["place"]


def test_nothing_is_said_where_no_loose_container_is_met(monkeypatch, vial, ses):  # noqa: F811
    s = lab(monkeypatch, ses, vial, [])
    monkeypatch.setenv(LG.ENV, "1")
    monkeypatch.setenv("HOST2_LET_GO_LOOSE", "1")
    monkeypatch.setattr(BL, "room", lambda *a, **k: {"mm": 177, "most": 177, "met": None, "open": True, "open_met": None})
    d = thing(tol_mm=[47.0, 25.0])
    LG.add(s, d)
    assert "opens" not in d["place"] and not LG.text(d)
    s.inner.handled = []
    monkeypatch.setattr(BL, "room", lambda *a, **k: None)
    s.reward_mem.clear()
    LG.add(s, d)
    assert not LG.text(d)
