"""HOST2_POSE_AS_SAID: a hand's pose is named only when move() finds a way to the numbers printed too."""
import inspect
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _as_said as AS, _clear_turn as CT, _facts as F, _place_play as PP


@pytest.mark.parametrize("val", [None, "0"])
def test_off_nothing_is_asked(monkeypatch, val):
    monkeypatch.delenv(AS.ENV, raising=False) if val is None else monkeypatch.setenv(AS.ENV, val)
    assert AS.asker(None, None, None, None, None) is None
    r = {"free": True, "why": None, "turn": 0}
    assert AS.again(None, None, "right", r, None, 0) is r and AS.passed_over([r]) is None


def test_the_printed_numbers_go_back_to_the_hand_they_came_from():
    H0, H1 = np.array(HW.rot_ypr(20, 15, 0)), np.array(HW.rot_ypr(-69, 14, 3))
    M = np.array(HW.rot_ypr(10, 80, -35))                                             # the palm link's own turn from the hand's
    o = np.array([0.079, 0.01, -0.03])                                                # the grip point from the point move() takes, in the hand
    x0 = np.array([0.19, -0.232, 1.026]) - H0 @ o
    x, R = AS.back([0.722, -0.087, 1.211], (-69, 14, 3), H0, H0 @ M, x0, [0.19, -0.232, 1.026])
    assert np.allclose(x + H1 @ o, [0.722, -0.087, 1.211]) and np.allclose(R, H1 @ M)
    x, R = AS.back([0.5, 0.1, 1.2], None, H0, H0 @ M, x0, [0.19, -0.232, 1.026])      # held as now: only the point
    assert np.allclose(x + H0 @ o, [0.5, 0.1, 1.2]) and np.allclose(R, H0 @ M)


def ad(ways):
    return types.SimpleNamespace(would=lambda bs, hand, x, R: ways(x))


def test_a_pose_whose_printed_numbers_have_no_way_is_marked():
    told = lambda t, off=(0, 0, 0): (np.array([0.722, 0, 0]), np.eye(3))              # noqa: E731
    free = {"free": True, "why": None, "turn": -90}
    r = AS.again(ad(lambda x: {"free": False, "why": "in_the_way", "thing": "nabertherm_l9"}), None, "right", free, told, -90)
    assert not r["free"] and r["why"] == "in_the_way" and r["turn"] == -90 and AS.passed_over([{"turn": 0, "free": False}, r]) == -90
    assert AS.again(ad(lambda x: {"free": True, "why": None}), None, "right", free, told, -90) is free
    shut = {"free": False, "why": "goal_inside", "turn": 0}
    assert AS.again(ad(lambda x: 1 / 0), None, "right", shut, told, 0) is shut        # not free exactly: not asked again
    assert AS.again(ad(lambda x: 1 / 0), None, "right", free, told, -90) is free      # an error never takes a pose away
    assert AS.again(ad(lambda x: 1 / 0), None, "right", free, lambda *a: None, -90) is free


def test_the_other_callers_ask_as_before():
    for f in (CT.ask_body, PP.beside, F.clear_turn):
        assert inspect.signature(f).parameters["told"].default is None


class Sess:
    pass


@pytest.mark.parametrize("play,want", [({"free": True, "turn": -75, "off": (0.0, 0.02, 0.004), "play": True, "mm": 20.0}, -75), (None, -90), ({"free": False, "why": "in_the_way", "turn": -75}, -90)])
def test_the_play_goes_before_the_exact_pose_that_cannot_be_said_and_that_one_stays_else(monkeypatch, play, want):
    monkeypatch.setenv(AS.ENV, "1")
    s, seen = Sess(), []
    s.inner = s.bs = s.ad = None
    monkeypatch.setattr(F, "hand_of", lambda sess, d: "right")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.19, -0.232, 1.026])
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(AS, "asker", lambda *a: "told")

    def turns(sess, d, h, goal, told=None):
        assert told == "told"
        sess._as_said_rows = [{"turn": -90, "free": False, "as_said": True}]
        return None, ("the hand stands clear, but no way to it was found from where it is now", [-90])
    monkeypatch.setattr(F, "clear_turn", turns)
    monkeypatch.setattr(PP, "beside", lambda sess, n, h, g, side, told=None: seen.append(told) or play)
    monkeypatch.setattr(F, "turned_pose", lambda sess, d, h, v, turn, fine=False: seen.append(turn) or ((turn, 14, 3), np.array([0.0, 0.0, 0.026])))
    monkeypatch.setattr(F, "stands_on_nothing", lambda *a: False)
    t = F.hand_at(s, {"n": "cr", "base": [0.188, -0.234, 1.0], "top": [0.188, -0.234, 1.036], "tilt": 0.0, "cid": "crucible_2"}, [0.721, -0.085, 1.185], 0.025)
    assert f"yaw_deg {want}" in t and seen[0] == "told" and "no way" not in t
