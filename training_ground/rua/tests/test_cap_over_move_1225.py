"""HOST2_CAP_OVER=2: "no place on the mouth" is said only when the move itself has no room with the hand turned as now, and then with what is in the way."""
import types

import pytest

from rua.skills import _cap_over as CO
from rua.tests.test_cap_over_1223 import CFG, UP, sess_of


def hand(s, says, n):
    import numpy as np
    s.bs.hand_pose = lambda h: (np.array([0.45, 0.1, 1.02]), np.eye(3))
    s.ad.would = lambda bs, h, xyz, R: (n.append([round(float(v), 3) for v in xyz]), says)[1]
    return s


def test_the_move_has_the_last_word(monkeypatch):
    s, c = sess_of(monkeypatch, None, UP)
    n = []
    hand(s, {"free": True, "why": None}, n)
    monkeypatch.setenv("HOST2_CAP_OVER", "2")
    for _ in range(3):
        r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
        assert r == {"xyz": [0.59, 0.0, 1.075], "ypr": None}                      # the same place as with a free look
    assert n == [[0.54, 0.0, 1.095]]                                              # the palm goes as far as the cap has to; asked once


def test_none_and_what_is_in_the_way(monkeypatch):
    s, c = sess_of(monkeypatch, None, UP)
    n = []
    hand(s, {"free": False, "why": "goal_inside", "part": "right_hand_palm_link", "thing": "mt_xpr204e", "mm": 19}, n)
    monkeypatch.setenv("HOST2_CAP_OVER", "2")
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    w = CO.none_words(r, "right")
    assert r["none"] == 24 and "where that mouth is now" in w and w.endswith("turned as now the right hand palm would be 19 mm inside mt_xpr204e")
    monkeypatch.setenv("HOST2_CAP_OVER", "1")
    s.reward_mem.clear()
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert "in" not in r and "where that mouth" not in CO.none_words(r, "right") and len(n) == 1      # 1: as before, word for word


def test_a_body_that_cannot_be_asked(monkeypatch):
    s, c = sess_of(monkeypatch, None, UP)
    monkeypatch.setenv("HOST2_CAP_OVER", "2")
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert r["none"] == 24 and "in" not in r


@pytest.mark.parametrize("v,on,asks", [("0", False, False), ("1", True, False), ("2", True, True)])
def test_the_values(monkeypatch, v, on, asks):
    monkeypatch.setenv("HOST2_CAP_OVER", v)
    assert CO.over_on() is on and CO.asks_move() is asks


@pytest.mark.parametrize("says", [{"free": False, "goes": True, "why": "goal_inside", "part": "the cap", "thing": "jar", "mm": 12}, {"free": False, "why": "in_the_way", "thing": "rack"}])
def test_what_gives_way_or_only_lacks_a_way_is_a_place(monkeypatch, says):
    """the held cap overlaps its own bottle at the thread start and the move goes there all the same"""
    s, c = sess_of(monkeypatch, None, UP)
    hand(s, says, [])
    monkeypatch.setenv("HOST2_CAP_OVER", "2")
    assert CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG) == {"xyz": [0.59, 0.0, 1.075], "ypr": None}


def test_the_arm_does_not_get_there(monkeypatch):
    s, c = sess_of(monkeypatch, None, UP)
    hand(s, {"free": False, "why": "IK_UNREACHABLE"}, [])
    monkeypatch.setenv("HOST2_CAP_OVER", "2")
    r = CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)
    assert r["none"] == 24 and "in" not in r


def test_a_small_lean_is_named_as_with_0(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_UPRIGHT_FROM", "5")
    monkeypatch.setenv("HOST2_CAP_OVER", "2")
    assert CO.upright_from() == CO.LEVEL_DEG
    monkeypatch.setenv("HOST2_CAP_OVER", "1")
    assert CO.upright_from() == 5.0


def test_another_turn_is_named_only_where_the_move_has_no_room(monkeypatch):
    """12-25: at a 20 mL vial (mannitol 105) the line of 1 named yaw 15 though the move went there as the hand was"""
    s, c = sess_of(monkeypatch, 90, UP)                                             # the look finds room at a quarter turn only
    n = []
    hand(s, {"free": True, "why": None}, n)
    monkeypatch.setenv("HOST2_CAP_OVER", "2")
    assert CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)["ypr"] is None and s.bs.asked == 0
    s.reward_mem.clear()
    hand(s, {"free": False, "why": "goal_inside", "part": "right_hand_palm_link", "thing": "wall", "mm": 9}, n)
    assert CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)["ypr"] is not None


@pytest.mark.parametrize("v,ypr", [("2", [0, 0, 0]), ("3", None)])
def test_a_hand_that_turned_since_is_asked_about_anew(monkeypatch, v, ypr):
    """ester 132: the cap taken at one turn, brought to the mouth at another: 2 names the old turn, 3 says "as now" where that has room"""
    import numpy as np
    from rua.skills import _facts as F
    from rua.host2 import hand_words as HW
    s, c = sess_of(monkeypatch, 0, UP)                                              # the look: room as the hand is turned when it is asked
    n = []
    hand(s, {"free": False, "why": "goal_inside", "part": "held jar_cap", "thing": "jar", "mm": 12}, n)
    monkeypatch.setenv("HOST2_CAP_OVER", v)
    assert CO.hand_at(s, "right", "jar", c, UP, [0.6, 0.0, 1.05], CFG)["ypr"] is None and len(n) == s.bs.asked == 1
    now, x, p = s.ad.observe(s.bs)["hands"]["right"], [0.55, 0.0, 1.02], [float(q) for q in c["p"]]
    R = HW.rot_ypr(80.0, 0.0, 0.0)
    q = HW.quat([[float(e) for e in row] for row in np.array(R)])
    x1 = F.model_xyz(s, "right")
    d = np.array(R) @ (np.array(p) - np.array(x1))                                  # the hand turned by 80 deg about its own grip point, the cap with it
    c1 = dict(c, p=tuple(np.array(x1) + d))
    monkeypatch.setattr(s.ad, "observe", lambda bs: {"hands": {"right": dict(now, quat_xyzw=list(q))}})
    r = CO.hand_at(s, "right", "jar", c1, UP, [0.6, 0.0, 1.05], CFG)
    assert r["ypr"] == ypr and s.bs.asked == (1 if v == "2" else 2)
