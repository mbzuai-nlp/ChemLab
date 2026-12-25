"""HOST2_HELD_ROOM: the held place the text names is one from which the arm gets through the step.  No simulator."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _held_room as HR

GRIP, TIP, UP = (0.7, 0.0, 1.315), (0.7, 0.0, 0.992), (0.0, 0.0, 1.0)


def tool(low=0.28):
    return NS(name="tool_pipette10_x", verb="pipette", docked0=True, tool=NS(spec={"parts": {"handle": ("box", (0, 0, low + 0.0575), (0.03, 0.026, 0.115))}}))


@pytest.fixture
def asked(monkeypatch):
    """What fits: a set of (mm below the asset's point, side, turned?)."""
    monkeypatch.setenv("HOST2_HELD_ROOM", "1")
    fits, seen = set(), []

    def ways(sess, tu, grip, tip, side, left, turns=(0,)):
        k = (round(1e3 * (GRIP[2] - grip[2])), side, len(turns) > 1)
        seen.append(k)
        return "" if k in fits else "A to B: right_wrist_yaw 8 mm too deep in sash"

    monkeypatch.setattr(HR, "ways", ways)
    return fits, seen


def at(sess, tu, **kw):
    return HR.point(sess, tu, kw.pop("grip", GRIP), TIP, kw.pop("axis", UP), **kw)


def test_heights_stay_on_the_handle():
    assert HR.heights(0.323, 0.29) == [0.0, 0.02, 0.033]
    assert HR.heights(0.205, 0.172) == [0.0, 0.02, 0.033]
    assert HR.heights(0.323, 0.32) == [0.0]
    assert HR.heights(0.323, None) == [0.0]
    assert HR.heights(0.28, 0.29) == [0.0]


@pytest.mark.parametrize("v", ["0", "", None])
def test_off_nothing_is_asked(monkeypatch, asked, v):
    monkeypatch.delenv("HOST2_HELD_ROOM") if v is None else monkeypatch.setenv("HOST2_HELD_ROOM", v)
    s = NS(reward_mem={})
    g = list(GRIP)
    assert at(s, tool(), grip=g) is g and not asked[1] and s.reward_mem == {}


def test_the_assets_point_stays_where_it_serves(asked):
    asked[0].update({(0, "left", False), (20, "right", False)})
    s = NS(reward_mem={})
    assert at(s, tool()) == GRIP and asked[1] == [(0, "right", False), (0, "left", False)]


def test_lower_where_only_that_serves_and_asked_once(asked):
    asked[0].add((20, "right", False))
    s, t = NS(reward_mem={}), tool()
    assert np.allclose(at(s, t), (0.7, 0.0, 1.295))
    n = len(asked[1])
    assert np.allclose(at(s, t), (0.7, 0.0, 1.295)) and len(asked[1]) == n
    assert isinstance(at(s, t, grip=np.array(GRIP)), np.ndarray)


def test_as_the_tool_is_taken_before_turned(asked):
    asked[0].update({(0, "right", True), (33, "right", False)})
    assert np.allclose(at(NS(reward_mem={}), tool()), (0.7, 0.0, 1.282))


def test_turned_where_no_height_serves(asked):
    asked[0].add((20, "right", True))
    assert np.allclose(at(NS(reward_mem={}), tool()), (0.7, 0.0, 1.295))


def test_nowhere_the_assets_point(asked):
    s = NS(reward_mem={})
    assert at(s, tool()) == GRIP and s.reward_mem["held_room"]["low_m"] == 0.0


def test_no_room_at_the_stand_is_not_asked_again(monkeypatch, asked):
    seen = []
    monkeypatch.setattr(HR, "ways", lambda *a: seen.append(a[4]) or ("no room for the open hand where the tool stands" if a[4] == "left" else "A to B: x"))
    at(NS(reward_mem={}), tool())
    assert seen.count("left") == 3 and seen.count("right") == 6


@pytest.mark.parametrize("kw,tu", [(dict(h="left"), {}), (dict(axis=(1.0, 0.0, 0.0)), {}), ({}, dict(docked0=False)), ({}, dict(verb="scrape"))])
def test_only_a_pipette_that_stands_in_its_stand(asked, kw, tu):
    asked[0].add((20, "right", False))
    t = tool()
    for k, v in tu.items():
        setattr(t, k, v)
    assert at(NS(reward_mem={}), t, **kw) == GRIP and not asked[1]


def test_a_fault_leaves_the_point(monkeypatch, asked):
    monkeypatch.setattr(HR, "ways", lambda *a: 1 / 0)
    s = NS(reward_mem={})
    assert at(s, tool()) == GRIP and "ZeroDivisionError" in s.reward_mem["held_room"]["why"]["error"]


def test_out_of_time_the_assets_point(monkeypatch, asked):
    monkeypatch.setattr(HR, "ASK_S", -1.0)
    s = NS(reward_mem={})
    assert at(s, tool()) == GRIP and s.reward_mem["held_room"]["late"] and not asked[1]


def test_both_texts_ask_it():
    import inspect

    from rua.skills import _facts, _now
    assert "HR.point(sess, tu, grip, work, axis, holder(sess, tu.name))" in inspect.getsource(_facts)
    assert "HR.point(sess, tu, grip, work, axis)" in inspect.getsource(_now._tool)
