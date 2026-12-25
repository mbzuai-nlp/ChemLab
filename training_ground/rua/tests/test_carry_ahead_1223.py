"""HOST2_CARRY_AHEAD (rua/host2/carry_ahead.py): of two turns of one size the one that leaves the fingers of a carrying hand more ahead is tried first."""
import math

import pytest

from rua.host2 import bodies as B, carry_ahead as CA

T = B.G1D.WALK_TURNS_DEG
at = lambda d, up=0.0: (math.cos(math.radians(d)) * math.cos(up), math.sin(math.radians(d)) * math.cos(up), math.sin(up))      # noqa: E731


@pytest.mark.parametrize("val", [None, "0", ""])
def test_off_the_order_is_the_old_one(monkeypatch, val):
    monkeypatch.delenv("HOST2_CARRY_AHEAD", raising=False) if val is None else monkeypatch.setenv("HOST2_CARRY_AHEAD", val)
    for d in (0, 90, -90, 180):
        assert CA.turns(T, at(d)) == T


def test_the_hand_that_picked_to_the_left_turns_ahead_first_and_the_least_turn_stays_first(monkeypatch):
    monkeypatch.setenv("HOST2_CARRY_AHEAD", "1")
    t = CA.turns(T, at(90))
    assert t[:7] == (0, -20, 20, -45, 45, -70, 70) and [abs(x) for x in t] == [abs(x) for x in T] and sorted(t) == sorted(T)
    assert CA.turns(T, at(-90)) == T                                             # to the right: + leads ahead, as it was
    assert CA.turns(T, at(0)) == T                                               # straight ahead: both alike, as it was
    assert CA.turns(T, at(180)) == T
    assert CA.turns(T, at(90, math.radians(80))) == T                            # fingers down or up


def test_the_walk_asks_in_this_order(monkeypatch):
    """walk_pose and take read it (the source: a host is needed to run them)."""
    import inspect
    for f in (B.G1D.walk_pose, B.G1D.take):
        assert "CA.turns(self.WALK_TURNS_DEG, (" in inspect.getsource(f)
