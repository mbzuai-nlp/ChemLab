"""HOST2_WALL_FREE=2 (rua/skills/_wall.py short_line): where a vessel's own wall is free, how wide, at which heights a hand's digits meet it."""
import types

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _facts as F
from rua.skills import _levels as LV
from rua.skills import _wall as W

K = dict(lo=0.962, hi=0.972, wide=0.020, stands_in=None)
WALL = dict(lo=0.9025, hi=0.950, wide=0.0228, foot=0.900, holder=None)


@pytest.mark.parametrize("v,pair,short", [("0", False, False), ("1", True, False), ("2", False, True)])
def test_one_or_the_other(monkeypatch, v, pair, short):
    monkeypatch.setenv("HOST2_WALL_FREE", v)
    assert (W.on(), W.short()) == (pair, short)


def test_off_says_nothing(monkeypatch):
    monkeypatch.setenv("HOST2_WALL_FREE", "0")
    assert W.line(None, "vial", {}) is None


def test_the_hold_that_held_is_named_and_the_one_that_slipped_is_not():
    rows = dict(W.met(C, LV, K, WALL))
    side = {s: (a, b) for s, a, b in rows["fingers forward, palm left or right"]}
    assert side["tip"][0] <= 0.933 <= side["tip"][1]                                    # by hand 8 of 8, 33 mm over the foot
    assert all(s != "nip" for got in rows.values() for s, _a, _b in got)
    assert all(a >= WALL["lo"] and b < K["lo"] for got in rows.values() for _s, a, b in got)


def test_the_sentence(monkeypatch):
    monkeypatch.setenv("HOST2_WALL_FREE", "2")
    monkeypatch.setattr(W, "scene", lambda sess, d: (K, WALL, [0.0, 0.0], None))
    monkeypatch.setattr(F, "closing", lambda sess: C)
    s = W.line(types.SimpleNamespace(), "vial", {})
    assert s.startswith("vial's own wall is free from z 0.902 (its foot) to 0.950, 23 mm across; the cap's lower edge is at 0.962 with the cap on.")
    assert "other hand" not in s and "should" not in s
    monkeypatch.setattr(W, "scene", lambda sess, d: (dict(K, stands_in="rack"), WALL, [0.0, 0.0], None))
    assert W.line(types.SimpleNamespace(), "vial", {}) is None                         # in a holder: as before, nothing
    monkeypatch.setattr(W, "scene", lambda sess, d: (K, None, [0.0, 0.0], None))
    assert "less than 10 mm of it is free" in W.line(types.SimpleNamespace(), "vial", {})
