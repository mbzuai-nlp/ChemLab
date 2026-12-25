"""HOST2_NAMED_TURN (rua/skills/_named_turn.py): a named place of the hand at which the hand cannot be is asked for again, with the start's own question, for the hold as it is now."""
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _clear_turn as CT, _facts as F, _let_go as LG, _named_asked as NA, _named_turn as NT, _now as N

HAND, FOOT, PLACE = [0.50, 0.10, 1.10], [0.47, 0.12, 1.02], [0.66, 0.41, 1.01]
START = {"hand": "right", "ypr": [30.0, 0.0, 0.0], "off": [0.0, 0.0, 0.0]}
OFF = np.array(FOOT) - np.array(HAND)


def case(monkeypatch, clear, up=None, start=None, free=lambda x: False):
    """clear: the turn about the upright at which the hand stands clear at the place (None: none; then it does `up` m over it)."""
    for k, v in (("HOST2_NAMED_ASKED", "1"), ("HOST2_PLACE_HAND_AT", "1"), ("HOST2_PLACE_TURN", "1"), ("HOST2_NAMED_TURN", "1"), ("HOST2_LET_GO_ROOM", "0"), ("HOST2_STOP_TURN", "1")):
        monkeypatch.setenv(k, v)
    for k in ("HOST2_PLACE_AIR", "HOST2_POSE_AS_SAID", "HOST2_FALSE_NO", "HOST2_FIT_SQUARE", "HOST2_LOOSE_TOO", "HOST2_TENTHS", "HOST2_ABOVE_NOT_PLACE", "HOST2_ABOVE_TURNS", "HOST2_HAND_THERE", "HOST2_FIT_UPRIGHT", "HOST2_ONE_WORD"):
        monkeypatch.setenv(k, "0")
    q, n = HW.quat(HW.rot_ypr(0, 0, 0)), {"asked": 0, "would": []}
    d0 = {"n": "crucible", "cid": "crucible", "base": FOOT, "top": [0.47, 0.12, 1.06], "tilt": 0.0, "h": 0.04, "spec": {}}
    monkeypatch.setattr(F, "item", lambda s, c: d0)
    monkeypatch.setattr(F, "hand_of", lambda s, d: "right")
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda s, h: HAND)
    monkeypatch.setattr(F, "shape_points", lambda s: {"power": [0.0, 0.0, 0.0]})
    monkeypatch.setattr(F, "turned_pose", lambda s, d, h, v, t, fine=False: ((t, 0, 0), np.asarray(HW.rot_ypr(t, 0, 0)) @ np.asarray(v, float)))

    def turns(s, d, h, g, told=None, turns=None):
        n["asked"] += 1
        return (clear, None) if clear is not None else (None, ("the right wrist would be 20 mm inside mt_xpr204e", []))
    monkeypatch.setattr(F, "clear_turn", turns)
    monkeypatch.setattr(CT, "beside", lambda i, b, a, m, h, g, offs, t=(0,): {"turn": 0, "off": (0.0, 0.0, up), "free": True} if up and len(offs[0]) == 3 else None)
    s = types.SimpleNamespace(ctx={"container": "crucible"}, inner=None, reward_mem={}, bs=types.SimpleNamespace(hand_pose=lambda h: (np.zeros(3), np.eye(3))))
    if start:
        s.ctx["place_turn"] = start

    def would(bs, h, x, R):
        n["would"].append([round(float(c), 3) for c in x])
        return {"free": True} if free(R) else {"free": False, "why": "goal_inside", "part": "right_wrist_yaw_link", "thing": "mt_xpr204e", "mm": 20, "back_mm": 105}
    s.ad = types.SimpleNamespace(observe=lambda bs: {"hands": {"right": {"xyz": HAND, "quat_xyzw": q, "opening_m": 0.05, "shape": "power"}}}, would=would)
    NT.keep_side(s, lambda: 0.0)
    return s, n


def line(s):
    d = {"kind": "place", "verb": "place", "name": "crucible", "hand": "right", "held": True, "at": FOOT, "top": [0.47, 0.12, 1.06], "tilt": 0.0, "up_mm": 0.0, "opens_mm": None,
         "place": {"name": "mt_xpr204e:pan", "at": PLACE, "side_mm": 340.0, "up_mm": 10.0, "way": [0.19, 0.29, -0.01], "tol_mm": [5.0, 10.0]}}
    N._place_hand_at(s, d)
    NA.add(s, d)
    NT.again(s, d, types.SimpleNamespace(rest_w=PLACE))
    return d, N._t_place(d)


yaw = lambda R: round(float(np.degrees(np.arctan2(R[1][0], R[0][0]))))      # noqa: E731


def test_off_the_line_is_the_one_of_named_asked(monkeypatch):
    s, n = case(monkeypatch, 60)
    monkeypatch.setenv("HOST2_NAMED_TURN", "0")
    d, t = line(s)
    assert "turned as now, but as held now the right wrist" in t and n["asked"] == 0 and "named_turn" not in s.reward_mem


def test_the_turn_at_which_it_stands_clear_is_named_and_sets_the_thing_on_the_place(monkeypatch):
    s, n = case(monkeypatch, 60, free=lambda R: yaw(R) == 60)
    d, t = line(s)
    p = d["place"]
    assert p["hand_ypr"] == [60, 0, 0] and "but as held now" not in t and "yaw_deg 60, pitch_deg 0, roll_deg 0" in t
    assert np.allclose(np.asarray(p["hand_at"]) + np.asarray(HW.rot_ypr(60, 0, 0)) @ OFF, PLACE, atol=1.5e-3)                  # the hand there has the foot on the place
    assert n["asked"] == 1 and line(s)[1] == t and n["asked"] == 1                                                         # the next look: the same words, not asked again


def test_the_judges_word_stays_the_starts(monkeypatch):
    s, n = case(monkeypatch, None, up=0.045, start=dict(START))                                                                 # host2/let_fall.py reads ctx["place_turn"]: it is not widened by what is asked later
    line(s)
    assert n["asked"] == 1 and s.ctx["place_turn"] == START
    s, n = case(monkeypatch, None, up=0.045)
    line(s)
    assert "place_turn" not in s.ctx


def test_where_no_turn_is_clear_the_point_is_not_named_and_a_height_only_if_it_may_be_let_go_there(monkeypatch):
    s, n = case(monkeypatch, None, up=0.045)
    d, t = line(s)
    P = [round(a - b, 3) for a, b in zip(PLACE, OFF)]
    assert "does not get there: the right wrist would be 20 mm inside mt_xpr204e" in t and str(P) not in t and "hand_at" not in d["place"]
    assert "45 mm" not in t and "stands clear" not in t                                                                        # let go from there it is let fall (more than 25 mm): that height is not named
    s, n = case(monkeypatch, None, up=0.02)
    d, t = line(s)
    assert "20 mm" in t and "stands clear" in t and str(P) not in t


def test_at_most_twice_and_only_for_another_hold(monkeypatch):
    s, n = case(monkeypatch, 60)                                                                                              # the look says no to that one too: said as before
    assert "but as held now" in line(s)[1] and n["asked"] == 1
    for k, x in enumerate((0.10, 0.12, 0.14, 0.16)):
        monkeypatch.setattr(F, "model_xyz", lambda s_, h, x=x: [0.50, x, 1.10])
        line(s)
    assert n["asked"] == NT.ASKS


@pytest.mark.parametrize("what", ["raises", "other verb", "other hand"])
def test_what_goes_wrong_leaves_the_line(monkeypatch, what):
    s, n = case(monkeypatch, 60, start=dict(START))
    if what == "raises":
        monkeypatch.setattr(F, "hand_at", lambda *a: 1 / 0)
    elif what == "other verb":
        s._place_side = ({}, lambda: 0.0)
    else:
        monkeypatch.setattr(F, "hand_of", lambda s_, d: "left")
    t = line(s)[1]
    assert "but as held now the right wrist" in t and "20 mm inside mt_xpr204e there" in t and "yaw_deg 30" in t and s.ctx["place_turn"] == START
