"""HOST2_LINE_QUICK: where the line only wants to know whether a place has room, no way there is looked for; its words are the same."""
import types

import numpy as np
import pytest

from rua.skills import _now as NW
from rua.skills import _tool_words as TW
from rua.tests.test_tip_hand_at_1223 import case, frames, sess, tool  # noqa: F401 (frames: the fixture)


def room(answers, f):
    """move()'s check: the first place has no room (the wrist stands in the hood), a turned one has it and no way there is found; f.goal_only at each call"""
    seen = []

    def would(bs, h, p, R):
        seen.append(getattr(f, "goal_only", False))
        return dict(answers[min(len(seen), len(answers)) - 1])
    return would, seen


@pytest.mark.parametrize("on", ["0", "1"])
def test_the_turned_hold_is_named_the_same_and_only_the_place_is_asked(monkeypatch, on):
    monkeypatch.setenv("HOST2_LINE_QUICK", on)
    f = types.SimpleNamespace(goal_only=False)
    would, seen = room([{"free": False, "why": "goal_inside", "part": "right_wrist_yaw_link", "thing": "hood", "mm": 16.0}, {"free": True} if on == "1" else {"free": False, "why": "in_the_way"}], f)
    d, n = case()
    s = sess([0.40, -0.10, 1.30], would, lambda *a: True)
    s.bs._finder = f
    NW.tip_more(s, tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert n["room"]["clear"]["turn"] == NW.TIP_TURNS[0] and "the hand stands clear there" in NW.text(d)
    assert seen == [on == "1"] * 2 and f.goal_only is False


@pytest.mark.parametrize("still", [False, True])
def test_the_way_is_looked_for_only_where_its_answer_is_told(monkeypatch, still):
    """room at the place itself, no way there found: told of a tip in the open, not of one still in its bottle"""
    monkeypatch.setenv("HOST2_LINE_QUICK", "1")
    f = types.SimpleNamespace(goal_only=False)
    would, seen = room([{"free": True}, {"free": False, "why": "in_the_way", "thing": "balance"}], f)
    d, n = case()
    if still:
        d["off_mm"] = NW.IN_STAND_MM - 1.0
    s = sess([0.40, -0.10, 1.30], would, lambda *a: True)
    s.bs._finder = f
    NW.tip_more(s, tool(), "right", d, n, [0.40, -0.10, 1.00], [0, 0, 0.3])
    assert (seen, n["room"]) == (([True], None) if still else ([True, False], {"why": {"why": "in_the_way", "part": None, "thing": "balance", "mm": None}}))


@pytest.mark.parametrize("on", ["0", "1"])
def test_no_room_says_the_same(monkeypatch, on):
    monkeypatch.setenv("HOST2_LINE_QUICK", on)
    f = types.SimpleNamespace(goal_only=False)
    H = {"hand": "right", "g": [0.4, -0.1, 1.3], "tip": [0.4, -0.1, 1.0]}
    for ans, says in (({"free": True}, ""), ({"free": False, "why": "in_the_way"}, ""), ({"free": False, "why": "goal_inside", "part": "palm", "thing": "hood", "mm": 11.0}, "11 mm inside hood")):
        would, seen = room([ans], f)
        s = sess([0.4, -0.1, 1.3], would)
        s.bs._finder = f
        w = TW.no_room(s, H, "pip", [0.5, 0.1, 1.3], None, sure=True)
        assert (says in w if says else w == "") and seen == [on == "1"] and f.goal_only is False


def test_a_look_for_every_ball_of_the_held_thing_stays_one(monkeypatch):
    monkeypatch.setenv("HOST2_LINE_QUICK", "1")
    bs = types.SimpleNamespace(_finder=types.SimpleNamespace(goal_only=False))
    with TW.place_only(bs, thin=True):
        with TW.quick(bs):
            assert bs._finder.goal_only == "thin"
    with TW.quick(types.SimpleNamespace()):                                          # a body without a finder of its own
        pass
    assert bs._finder.goal_only is False and np is not None
