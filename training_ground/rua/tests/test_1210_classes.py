"""12-10 round 1210_2158 (amendments CR, SW, TL): swirl watch, collateral threshold, actuate control - pure logic, no Isaac."""
import math
from types import SimpleNamespace

import pytest

from rua import api
from rua.isaac import checks as CH


class _Inner:
    """a container moved along a scripted path; held flag and tilt scripted too"""

    def __init__(self, path, held=True, tilt=0.0):
        self.path, self.i, self._held, self._tilt = path, 0, held, tilt

    def held(self, n):
        return self._held

    def pose(self, n):
        x, y = self.path[min(self.i, len(self.path) - 1)]
        return [x, y, 0.9], [0, 0, 0, 1]

    def tilt_deg(self, q):
        return self._tilt


def _circle(revs, r=0.012, per=16, c=(0.5, 0.0)):
    return [(c[0] + r * math.cos(2 * math.pi * k / per), c[1] + r * math.sin(2 * math.pi * k / per)) for k in range(int(revs * per) + 1)]


def _run(inner, n_extra_end=0):
    w = CH.SwirlWatch(inner, "flask", held0=True)
    for i in range(len(inner.path)):
        inner.i = i
        w.sample()
    return w.readout({})


def test_swirl_two_turns_held_ok():
    r = _run(_Inner(_circle(2.5)))
    assert r["code"] == "OK" and r["revolutions"] >= 2.0 and r["span_mm"] >= 10.0


def test_swirl_one_turn_not_enough():
    r = _run(_Inner(_circle(1.2)))
    assert r["code"] == "NOT_SWIRLED" and 0 < r["progress"] < 1


def test_swirl_back_and_forth_is_not_a_turn():
    path = [(0.5 + 0.012 * (k % 2), 0.0) for k in range(40)]          # shaking along a line: reversals are ignored
    r = _run(_Inner(path))
    assert r["code"] == "NOT_SWIRLED" and r["revolutions"] < 0.5


def test_swirl_tilted_counts_nothing():
    r = _run(_Inner(_circle(3), tilt=35.0))
    assert r["code"] == "TILTED"


def test_swirl_dropped():
    inner = _Inner(_circle(2.5))
    w = CH.SwirlWatch(inner, "flask", held0=True)
    for i in range(len(inner.path)):
        inner.i = i
        w.sample()
    inner._held = False
    assert w.readout({})["code"] == "DROPPED"


def test_collateral_threshold(monkeypatch):
    pre = {"a": {"loc": {"place": "cab:1"}, "pos": [0, 0, 0], "tilt_deg": 24.0, "text": "in cab:1"},
           "b": {"loc": {"place": "bench:1"}, "pos": [1, 0, 0], "tilt_deg": 0.0, "text": "on bench:1"},
           "c": {"loc": {"robot": "gripper"}, "pos": [2, 0, 0], "tilt_deg": 0.0, "text": "in the hand"}}
    now = {"a": {"loc": {"place": "cab:2"}, "pos": [0.0023, 0, 0], "tilt_deg": 24.5, "text": "in cab:2"},     # label flip, 2.3 mm
           "b": {"loc": {"place": "bench:2"}, "pos": [1.03, 0, 0], "tilt_deg": 0.0, "text": "on bench:2"},    # pushed 30 mm
           "c": {"loc": {"robot": "gripper"}, "pos": [2.2, 0, 0], "tilt_deg": 0.0, "text": "in the hand"}}
    monkeypatch.setattr(CH, "snapshot", lambda inner, skip=(): now)
    inner = SimpleNamespace(scene=SimpleNamespace(cid_of={}))
    bad = CH.collateral(inner, pre)
    assert [b["container"] for b in bad] == ["b"] and bad[0]["moved_mm"] == pytest.approx(30.0, abs=0.1)


