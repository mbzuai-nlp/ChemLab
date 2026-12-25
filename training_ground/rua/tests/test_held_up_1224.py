"""HOST2_HELD_UP: the held place the text names is one at which no finger comes to rest on the stand.  No simulator."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _held_room as HR
from rua.skills import _held_up as HU

GRIP, TIP, UP = (0.7, 0.0, 1.315), (0.7, 0.0, 0.992), (0.0, 0.0, 1.0)


def tool(name="tool_pipette10_x", **kw):
    return NS(**{**dict(name=name, verb="pipette", docked0=True, tool=NS(spec={})), **kw})


@pytest.fixture
def room(monkeypatch):
    """from which rise (m) on each hand has room; None: it does not get there"""
    monkeypatch.setenv("HOST2_HELD_UP", "1")
    monkeypatch.delenv("HOST2_HELD_ROOM", raising=False)
    free, asked = {"right": -0.004, "left": None}, []

    def looks(sess, grip, tip):
        asked.append(tuple(np.round(grip, 3)))
        return lambda side, up: None if free[side] is None else up >= free[side] - 1e-9
    monkeypatch.setattr(HU, "looks", looks)
    return free, asked


def at(sess, tu, **kw):
    return HR.point(sess, tu, kw.pop("grip", GRIP), kw.pop("tip", TIP), kw.pop("axis", UP), **kw)


def test_the_least_rise_with_room_there_and_a_little_lower():
    f = lambda a: (lambda side, up: up >= a - 1e-9)      # noqa: E731
    assert HU.rise(f(-0.02), ("right",)) == {"right": 0.0}
    assert HU.rise(f(-0.012), ("right",)) == {"right": 0.008}
    assert HU.rise(f(-0.004), ("right",)) == {"right": 0.016}
    assert HU.rise(f(0.0), ("right",)) == {"right": 0.020}
    assert HU.rise(f(0.004), ("right",)) == {}
    assert HU.rise(lambda side, up: None, ("right", "left")) == {}


@pytest.mark.parametrize("v", ["0", "", None])
def test_off_nothing_is_asked(monkeypatch, room, v):
    monkeypatch.delenv("HOST2_HELD_UP") if v is None else monkeypatch.setenv("HOST2_HELD_UP", v)
    s, g = NS(reward_mem={}), list(GRIP)
    assert at(s, tool(), grip=g) is g and not room[1] and s.reward_mem == {}


def test_raised_and_asked_once(room):
    s, t = NS(reward_mem={}), tool()
    assert np.allclose(at(s, t), (0.7, 0.0, 1.331)) and np.allclose(at(s, t), (0.7, 0.0, 1.331)) and len(room[1]) == 1
    assert s.reward_mem["held_up"]["sides"] == {"right": 0.016}


def test_both_hands_have_room_at_the_named_place(room):
    room[0]["left"] = 0.0
    assert np.allclose(at(NS(reward_mem={}), tool()), (0.7, 0.0, 1.335))


def test_the_assets_point_where_no_height_serves(room):
    room[0]["right"] = 0.05
    assert at(NS(reward_mem={}), tool()) == GRIP


def test_nothing_for_a_tool_in_the_hand_or_lying_or_another_verb(room):
    s = NS(reward_mem={})
    assert at(s, tool(), h="right") == GRIP and at(s, tool(docked0=False)) == GRIP and at(s, tool(), axis=(1.0, 0.0, 0.0)) == GRIP and at(s, tool(verb="scrape")) == GRIP
    assert not room[1] and s.reward_mem == {}


def test_only_while_it_stands_where_it_stood(room):
    s, t = NS(reward_mem={}), tool()
    at(s, t)
    assert np.allclose(at(s, t, grip=(0.702, 0.001, 1.313), tip=(0.702, 0.001, 0.990)), (0.702, 0.001, 1.329))
    away = (0.5, 0.2, 0.92)
    assert at(s, t, grip=away, tip=(0.5, 0.5, 0.91), axis=(0.0, 1.0, 0.0)) == away


def test_an_error_leaves_the_assets_point(monkeypatch, room, capsys):
    monkeypatch.setattr(HU, "looks", lambda *a: (_ for _ in ()).throw(LookupError("no")))
    s = NS(reward_mem={})
    assert at(s, tool()) == GRIP and "held_up" in capsys.readouterr().out and s.reward_mem["held_up"]["error"]


def test_the_part_a_hand_can_hold():
    from rua.skills.pipette import reward as PR
    assert max(HU.UP_M) + 0.205 <= PR.HOLD_TO * 0.205 + 0.004 and max(HU.UP_M) + 0.323 <= PR.HOLD_TO * 0.323      # (1 mL: 225.5 mm, 10 mL: 355 mm over the tip)
