"""HOST2_GRIP_OFF_FACT: the live line of a pick says how far beside the grip point the axis of the thing held runs; HOST2_TOUCH_NOW: what it touches now though it counts as in the hand (rua/skills/_now.py)."""
from types import SimpleNamespace as NS

import pytest

from rua.skills import _facts as F
from rua.skills import _now as NW

SW = "HOST2_GRIP_OFF_FACT"


def sess(shape="nip"):
    return NS(ad=NS(observe=lambda bs: {"hands": {"left": {"shape": shape}, "right": {"shape": "open"}}}), bs=None, reward_mem={}, ctx={})


def line(top=(0.5, 0.1, 1.1), g=(0.507, 0.1, 1.09), hand="left"):
    return {"at": [0.5, 0.1, 1.0], "top": list(top), "hand": hand, "hands": [{"hand": "right", "grip": [0.0, 0.0, 0.0]}, {"hand": "left", "grip": list(g)}]}


def test_beside_the_axis_and_over_the_middle(monkeypatch):
    monkeypatch.setenv(SW, "1")
    r = NW.grip_off(sess(), line())
    assert r["beside_mm"] == pytest.approx(7.0) and r["over_mm"] == pytest.approx(40.0)
    r = NW.grip_off(sess(), line(top=(0.6, 0.1, 1.0), g=(0.52, 0.1, 0.996)))                  # lying in the hand
    assert r["beside_mm"] == pytest.approx(4.0) and r["over_mm"] == pytest.approx(-30.0)


def test_only_between_fingertips_only_held_only_with_the_switch(monkeypatch):
    monkeypatch.delenv(SW, raising=False)
    assert NW.grip_off(sess(), line()) is None
    monkeypatch.setenv(SW, "1")
    assert NW.grip_off(sess("power"), line()) is None and NW.grip_off(sess(), line(hand=None)) is None and NW.grip_off(sess(), dict(line(), top=None)) is None


class Watch:
    ALONE_N, n, had, alone = 0.05, "t", False, True

    def __init__(self, n_, was):
        self.p, self.was = (0.0, n_, 0.0), was

    def push(self):
        return self.p

    def touched(self):
        return self.was

    def carried(self):
        return not self.was

    def by(self):
        return ["rack_a"]


@pytest.mark.parametrize("sw, force, was, want", [("1", 0.14, False, "; touches rack_a now (0.14 N)"), ("0", 0.14, False, None), ("1", 0.02, False, None), ("1", 0.14, True, None)])
def test_a_thing_clear_on_the_way_and_against_a_neighbour_now(sw, force, was, want, monkeypatch):
    """'in the right hand, 59 mm above where it stood', and the verdict said no: at its end the arm had put it against the next instrument."""
    monkeypatch.setenv("HOST2_TOUCH_NOW", sw)
    monkeypatch.delenv("HOST2_IN_HAND_NOW", raising=False)                                  # that one has its own tests (test_in_hand_now_1223.py)
    monkeypatch.setattr(NW, "_called", lambda k: k)
    monkeypatch.setattr(F, "item", lambda s, c: {"n": "t", "base": [0.0, 0.0, 1.059], "tilt": 1.0, "held": True, "where": "", "cap": None})
    monkeypatch.setattr(F, "at", lambda s, p: list(p))
    monkeypatch.setattr(F, "hand_of", lambda s, it: "right")
    s = sess()
    s.reward_mem[("now0", "tube")], s.ctx["hold_watch"] = [0.0, 0.0, 1.0], Watch(force, was)
    t = NW._stands(NW._thing(s, "tube"))
    if want:
        assert t.startswith("in the right hand, 59 mm above where it stood") and t.endswith(want)
    else:
        assert " now (" not in t and ("still touches: rack_a" in t) == was
