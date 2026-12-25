"""HOST2_STOP_TURN: "held as now the right hand does not get there" is said of the hand as it was turned when it was asked: after another turn it is not known any more"""
import pytest

from rua.host2 import hand_words as HW
from rua.skills import _facts, _now
from rua.tests.test_first_text_1223 import _sess

AT, XYZ = [0.170, 0.264, 1.000], [0.170, 0.264, 1.060]                     # the thing's foot straight under the hand: the same at every turn about the upright
STOP = "the right wrist yaw would be 45 mm inside mt"


def line(asked, now, monkeypatch, on="1"):
    monkeypatch.setenv("HOST2_STOP_TURN", on)
    monkeypatch.setattr(_facts, "at", lambda sess, p: p)
    monkeypatch.setattr(_facts, "model_xyz", lambda sess, h: XYZ)
    s = _sess(XYZ, asked)
    s.ctx = {}
    _facts._turn_stopped(s, "left", [0.0, 0.0, 0.060], [0.684, 0.125, 0.6], STOP)
    ctx = dict(s.ctx["place_turn"])
    assert ("q" in ctx) is (on == "1")
    s = _sess(XYZ, now)
    s.ctx = {"place_turn": ctx}
    d = {"kind": "place", "name": "t", "hand": "left", "up_mm": 0.0, "tilt": 0.0, "at": AT, "place": {"name": "pan", "at": [0.684, 0.125, 0.6], "side_mm": 500.0, "up_mm": 400.0, "way": [0.5, -0.1, -0.4]}}
    _now._place_hand_at(s, d)
    return _now.text(d)


@pytest.mark.parametrize("now, known", [((20, 0, 90), True), ((23, 0, 90), True), ((16, 0, 91), True), ((0, 0, 90), False), ((35, 0, 90), False), ((20, 0, 70), False)])
def test_said_only_while_the_hand_is_turned_as_it_was(now, known, monkeypatch):
    said = line((20, 0, 90), now, monkeypatch)
    assert ("does not get there: " + STOP in said) is known and ("once the left hand is at" in said) is not known


def test_off_it_is_said_as_before(monkeypatch):
    assert "does not get there" in line((20, 0, 90), (0, 0, 90), monkeypatch, on="0")
