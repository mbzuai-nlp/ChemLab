"""HOST2_HINGE_BESIDE: a turn at a hinged part says how far its line is from the hinge line.  No simulator."""
import types

import numpy as np
import pytest

from rua.host2 import step_session as SST
from rua.skills.door import far as FAR


def ses(hand=(0.685, -0.042, 1.0)):
    ad = types.SimpleNamespace(to_action=lambda bs, p: np.asarray(p, float))
    return types.SimpleNamespace(ad=ad, bs=None, _o0=lambda: np.zeros(3), observe=lambda: {"state": {"hands": {"right": {"xyz": list(hand)}}}})


P = types.SimpleNamespace(slide=False, axis=np.array([0.0, 0.0, 1.0]), point=np.array([0.72, -0.622, 0.1]))
M = (P, "gas_cabinet_flammable", "door_right", 0.0, 1.571)
TURN = {"control": "turn", "hand": "right", "axis": [0.0, 0.0, 1.0], "angle_deg": 90}


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("HOST2_HINGE_BESIDE", "1")
    monkeypatch.setattr("rua.skills._facts.at", lambda sess, p: np.asarray(p, float))


def test_about_its_own_grip_point_the_distance_is_said():
    o = FAR.turn_line(ses(), M, TURN)
    assert o == {"line_off": {"mm": 581, "name": "door_right"}}
    s = SST._asked(TURN, dict({"axis_off_m": 0.0}, **o))
    assert "through its own grip point (581 mm from the line door_right turns about), angle_deg 90" in s


def test_about_the_hinge_nothing_is_said_and_about_another_point_it_is():
    assert FAR.turn_line(ses(), M, dict(TURN, center=[0.72, -0.622, 0.9])) == {}
    assert FAR.turn_line(ses(), M, dict(TURN, center=[0.72, -0.6, 0.9])) == {}                 # 22 mm: the arc is a little off, not another turn
    assert FAR.turn_line(ses(), M, dict(TURN, center=[0.62, -0.622, 0.9]))["line_off"]["mm"] == 100
    assert FAR.turn_line(ses(), M, dict(TURN, axis=[0.0, 0.0, -2.0]))["line_off"]["mm"] == 581  # the other way round it is the same line


@pytest.mark.parametrize("a", [dict(TURN, axis=[1.0, 0.0, 0.0]), dict(TURN, control="move"), None])
def test_another_axis_or_another_call_says_nothing(a):
    assert FAR.turn_line(ses(), M, a) == {}


def test_off_and_a_sliding_part_say_nothing(monkeypatch):
    assert FAR.turn_line(ses(), (types.SimpleNamespace(slide=True), *M[1:]), TURN) == {}
    monkeypatch.setenv("HOST2_HINGE_BESIDE", "0")
    assert FAR.turn_line(ses(), M, TURN) == {}
    assert SST._asked(TURN, {"axis_off_m": 0.0}) == "turn(right, about the vertical [0, 0, 1] through its own grip point, angle_deg 90)"
