"""HOST2_OFF_SOFT, a hand that opens off a slim standing vessel takes its press off first."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import off_soft as O, spec as S


class Ses:
    dt = 0.005

    def __init__(self, grip="v", lean=0.0, wide=0.023, names=("v", "v_cap", "w")):
        self.grip, self.lean, self.wide, self.obj_names, self.runs, self.steps = grip, lean, wide, list(names), [], 0
        js = [f"left_hand_{n}_joint" for n in S.FINGER_ORDER]
        self.J = {n: i for i, n in enumerate(js)}
        self.q, self.lo, self.hi = np.zeros(len(js)), np.full(len(js), -3.0), np.full(len(js), 3.0)

    def gripped(self, side): return self.grip
    def opening(self, side): return self.wide
    def felt_pose(self, k): return np.zeros(3), np.array([math.sin(math.radians(self.lean)), 0.0, math.cos(math.radians(self.lean))])
    def _step(self, n=1): self.steps += n

    def _run_fingers(self, control, side, goal, shape=None, rate=None, **_kw):
        self.runs.append((goal, rate))
        return {"steps": 10}


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(O.ENV, raising=False)
    s = Ses()
    assert O.first(s, "left", "tip", 0.05) == 0 and s.runs == []


def test_press_off_then_slowly(monkeypatch):
    monkeypatch.setenv(O.ENV, "1")
    s = Ses()
    n = O.first(s, "left", "tip", 0.05)
    assert n >= 20 and len(s.runs) == 2                                                       # the opening asked for is hand()'s own
    assert all(v == 0.0 for v in s.runs[0][0].values()) and s.runs[0][1] is None              # where the digits stand
    assert s.runs[1][1] == O.rate(n) == pytest.approx(S.FINGER_RATE_RADS / 3) and O.rate(0) is None
    assert 0.0 < max(abs(v) for v in s.runs[1][0].values()) < 0.5


@pytest.mark.parametrize("kw,want", [(dict(grip="v_cap"), 0.05), (dict(grip=None), 0.05), (dict(grip="w"), 0.05), (dict(wide=0.056), 0.09), (dict(lean=30.0), 0.05), (dict(), 0.024), (dict(), 0.01)])
def test_not_for_others(monkeypatch, kw, want):
    monkeypatch.setenv(O.ENV, "1")
    s = Ses(**kw)
    assert O.first(s, "left", "tip", want) == 0 and s.runs == []


def _hand(monkeypatch, soft, answer):
    """session._do_hand with everything but its own lines made up"""
    from rua.bodies.unitree_g1d_dex3 import session as SE
    cls = next(c for c in vars(SE).values() if isinstance(c, type) and "_do_hand" in vars(c))
    asked = []
    monkeypatch.setattr(O, "first", lambda *a: soft)
    s = NS(_run_fingers=lambda *a, **kw: asked.append(kw) or dict(answer))
    return cls._do_hand(s, {"hand": "left", "shape": "tip", "value": 0.5}), asked


def test_one_opening_and_a_stop_in_it_is_the_calls_answer(monkeypatch):
    """the vessel leans on a finger in the slow opening: nothing pushes on afterwards, the call says it was stopped"""
    out, asked = _hand(monkeypatch, 40, {"status": "stopped", "steps": 7, "reason": "contact"})
    assert len(asked) == 1 and asked[0]["rate"] == pytest.approx(S.FINGER_RATE_RADS / 3)
    assert out["status"] == "stopped" and out["reason"] == "contact" and out["steps"] == 47


def test_without_the_rule_the_opening_is_as_before(monkeypatch):
    out, asked = _hand(monkeypatch, 0, {"status": "reached", "steps": 7})
    assert len(asked) == 1 and asked[0]["rate"] is None and out["steps"] == 7
