"""where none of the asked turns of the hand is clear at a place, the turns between them are asked too (HOST2_PLACE_TURN_FINE, default 0; rua/skills/_facts.py clear_turn)."""
import types

import numpy as np
import pytest

from rua.skills import _clear_turn as CT, _facts as F, _now as N
from rua.tests.start_default import stands

BLOCKED = {"turn": 0, "free": False, "why": "goal_inside", "part": "right_wrist_yaw_link", "thing": "mt_xpr204e", "mm": 120}


@pytest.fixture
def facts(monkeypatch):
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda sess, d: "right")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.4, -0.2, 1.05])
    monkeypatch.setattr(N, "upright_at", lambda q, a, b: (0, 5, 0))
    monkeypatch.setenv("HOST2_PLACE_TURN", "1")
    monkeypatch.delenv("HOST2_PLACE_HAND_AT", raising=False)

    def say(rows):
        monkeypatch.setattr(CT, "ask_body", rows)
        sess = types.SimpleNamespace(ad=types.SimpleNamespace(would=lambda *a: None, observe=lambda bs: {"hands": {"right": {"quat_xyzw": [0, 0, 0, 1]}}}), bs=None, inner=None)
        return F.hand_at(sess, dict(n="tube", base=np.array([0.5, -0.2, 1.0]), top=np.array([0.5, -0.2, 1.036]), tilt=0.0), [0.65, 0.41, 1.0], 0.0)
    return say


def window(clear_at, asked):
    def rows(*a, turns=CT.TURNS_DEG, **k):
        asked.append(tuple(turns))
        out = []
        for t in turns:
            out.append({"turn": t, "free": True} if t == clear_at else dict(BLOCKED, turn=t))
            if out[-1]["free"]:
                break
        return out
    return rows


def test_off_the_turns_between_are_not_asked(facts, monkeypatch):
    for v in (None, "0"):
        monkeypatch.delenv("HOST2_PLACE_TURN_FINE", raising=False) if v is None else monkeypatch.setenv("HOST2_PLACE_TURN_FINE", v)
        asked = []
        s = facts(window(-75, asked))
        assert asked == [CT.TURNS_DEG] and "by 30, -30, 60, -60, 90, -90 deg: not clear either." in s and "xyz" not in s


def test_on_a_window_between_the_turns_is_found_and_named_as_a_turn_is(facts, monkeypatch):
    monkeypatch.setenv("HOST2_PLACE_TURN_FINE", "1")
    asked = []
    s = facts(window(-75, asked))
    assert asked == [CT.TURNS_DEG, CT.FINE_DEG] and s.startswith("It stands upright with the right hand at yaw_deg -75, pitch_deg 5, roll_deg 0") and "that hand's xyz is" in s


def test_on_a_clear_asked_turn_costs_no_more_asks(facts, monkeypatch):
    monkeypatch.setenv("HOST2_PLACE_TURN_FINE", "1")
    asked = []
    assert facts(window(30, asked)).startswith("It stands upright") and asked == [CT.TURNS_DEG]


def test_on_and_none_clear_the_sentence_says_which_were_asked(facts, monkeypatch):
    monkeypatch.setenv("HOST2_PLACE_TURN_FINE", "1")
    s = facts(window(None, []))
    assert "by 30, -30, 60, -60, 90, -90, 15, -15, 45, -45, 75, -75 deg: not clear either." in s and "xyz" not in s


def test_the_turns_between_are_those_and_the_start_script_has_it_off():
    assert CT.FINE_DEG == (15, -15, 45, -45, 75, -75) and not set(CT.FINE_DEG) & set(CT.TURNS_DEG + CT.FURTHER_DEG)
    assert stands("HOST2_PLACE_TURN_FINE")
