"""HOST2_NAMED_ASKED (rua/skills/_named_asked.py): the point the [target] line names is put to the body's own look first; what stops the hand there is said with it."""
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _facts as F, _named_asked as NA, _now as N

IN = {"free": False, "why": "goal_inside", "part": "right_hand_index_1_link", "thing": "mt_xpr204e", "mm": 5, "back_mm": 20}


def case(monkeypatch, answer, **place):
    asked = []
    v = {"xyz": [0.7, 0.2, 1.1], "quat_xyzw": HW.quat(HW.rot_ypr(50, 0, 90)), "opening_m": 0.104, "shape": "power"}
    s = types.SimpleNamespace(reward_mem={}, bs=types.SimpleNamespace(hand_pose=lambda h: (np.zeros(3), np.asarray(HW.rot_ypr(50, 0, 90)) @ np.diag([1.0, -1.0, -1.0]))))
    s.ad = types.SimpleNamespace(observe=lambda bs: {"hands": {"right": v}}, would=lambda bs, h, x, R: asked.append((h, [round(c, 4) for c in x], np.asarray(R))) or answer)
    monkeypatch.setattr(F, "shape_points", lambda sess: {"power": [-0.02, 0.0, 0.05]})
    d = {"name": "waste", "hand": "right", "held": True, "at": [0.6, 0.2, 1.0], "place": dict({"at": [0.66, 0.41, 1.01], "hand_at": [0.666, 0.4, 1.121], "opens": {"mm": 104}, "side_mm": 135.0, "up_mm": 3.0}, **place)}
    return s, d, asked, v


@pytest.mark.parametrize("val", [None, "0"])
def test_off_nothing_is_asked_and_the_line_is_as_before(monkeypatch, val):
    monkeypatch.delenv("HOST2_NAMED_ASKED", raising=False) if val is None else monkeypatch.setenv("HOST2_NAMED_ASKED", val)
    s, d, asked, _v = case(monkeypatch, IN)
    NA.add(s, d)
    assert not asked and "named_stop" not in d["place"] and d["place"]["opens"] and NA.text(d) == ""


def test_the_body_is_asked_for_the_named_point_with_the_hand_as_it_is_turned(monkeypatch):
    monkeypatch.setenv("HOST2_NAMED_ASKED", "1")
    s, d, asked, v = case(monkeypatch, IN)
    NA.add(s, d)
    (h, x, R), off = asked[0], HW.offset({"power": [-0.02, 0.0, 0.05]}, "right", v)
    assert h == "right" and HW.shift(x, v["quat_xyzw"], off) == pytest.approx([0.666, 0.4, 1.121], abs=2e-4)                    # the hand's own point: the words' point less the grip's
    assert np.allclose(R, np.asarray(HW.rot_ypr(50, 0, 90)) @ np.diag([1.0, -1.0, -1.0]), atol=1e-4)
    assert "would be 5 mm inside mt_xpr204e there" in NA.text(d) and "opens" not in d["place"]
    d["place"].pop("named_stop")
    NA.add(s, d)
    assert len(asked) == 1 and d["place"]["named_stop"]                                                                          # the same place and hold: not asked again
    d["place"]["hand_ypr"] = [80, 0, 90]
    NA.add(s, d)
    assert len(asked) == 2 and np.allclose(asked[1][2], np.asarray(HW.rot_ypr(80, 0, 90)) @ np.diag([1.0, -1.0, -1.0]), atol=1e-4)


@pytest.mark.parametrize("r,w", [({"free": True, "why": None}, None), ({"free": False, "why": "in_the_way", "thing": "tube_rack"}, None), ({"free": False, "why": "IK_UNREACHABLE", "mm": 48.2}, "out of the arm's reach by 48 mm"), (None, None)])
def test_only_a_place_where_the_hand_cannot_be_is_told(r, w):
    s = NA.words(r)
    assert s is None if w is None else w in s


def test_a_place_that_is_not_named_or_told_stopped_is_not_asked(monkeypatch):
    monkeypatch.setenv("HOST2_NAMED_ASKED", "1")
    for p in ({"hand_at": None}, {"hand_stop": "the right wrist would be 5 mm inside mt_xpr204e"}):
        s, d, asked, _v = case(monkeypatch, IN, **p)
        NA.add(s, d)
        assert not asked and "named_stop" not in d["place"]


def test_the_whole_line(monkeypatch):
    monkeypatch.setenv("HOST2_NAMED_ASKED", "1")
    d = {"verb": "place", "kind": "place", "held": True, "name": "waste", "hand": "right", "at": [0.6, 0.2, 1.0], "tilt": 0.0, "place": {"name": "mt_xpr204e:pan", "at": [0.66, 0.41, 1.01], "side_mm": 135.0, "up_mm": 3.0, "hand_at": [0.666, 0.4, 1.121]}}
    monkeypatch.setattr(N, "_stands", lambda d: "in the right hand")
    a = N._t_place(d)
    d["place"]["named_stop"] = "the right index 1 would be 5 mm inside mt_xpr204e there"
    assert "turned as now" in a and N._t_place(d) == a.replace("turned as now", "turned as now, but as held now the right index 1 would be 5 mm inside mt_xpr204e there")
