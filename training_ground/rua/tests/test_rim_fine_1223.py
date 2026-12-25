"""HOST2_RIM_FINE: the 50 mL holder at shimadzu_icpe9800:sample (wall 15.75 to 17.40 mm from the axis, 67.3 mm high, base plate 3 mm) round a 30 mm tube."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _facts as F

C, BENCH = np.array([0.609, 0.017]), 0.905


def bel_art(inner, outer, base_r=0.0383):
    def rays(p, d, reach):
        s, z = float(np.hypot(*(np.asarray(p[:2], float) - C))), float(p[2])
        zh, n = (BENCH + 0.0673, "holder_50/wall") if inner <= s <= outer else (BENCH + 0.003, "holder_50/plate") if s <= base_r else (BENCH, "GroundPlane/bench")
        return [(z - zh, n)] if 0.0 <= z - zh <= reach else []
    return rays


@pytest.fixture
def lab(monkeypatch):
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    monkeypatch.setattr(OB, "env_origin", lambda inner: np.zeros(3))
    monkeypatch.setattr(CL, "_skip", lambda inner, names=(): set(names or ()))
    monkeypatch.setattr(CL, "first_other", lambda hits, skip: next(iter(hits), None))
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    return lambda *w: monkeypatch.setattr(CL, "_rays", bel_art(*w))


def top(off=(0.0, 0.0)):
    b = np.array([C[0] + off[0], C[1] + off[1], 0.921])
    return F.holder_top(NS(inner=None), b, b + [0, 0, 0.103], 0.015, ("qtube50_1",))


def test_a_thin_wall_is_seen(lab, monkeypatch):
    lab(0.01575, 0.0174)
    monkeypatch.delenv("HOST2_RIM_FINE", raising=False)
    assert top() is None                                                  # as recorded: no word of the holder in runs 3 and 4
    monkeypatch.setenv("HOST2_RIM_FINE", "1")
    assert top() == {"name": "holder_50", "z": pytest.approx(0.972, abs=1e-3)}
    assert top((0.0005, -0.0004)) == {"name": "holder_50", "z": pytest.approx(0.972, abs=1e-3)}      # the tube stands a little beside the middle


def test_a_thick_wall_reads_the_same_and_an_open_bench_has_none(lab, monkeypatch):
    lab(0.0095, 0.0175)
    out = []
    for v in ("0", "1"):
        monkeypatch.setenv("HOST2_RIM_FINE", v)
        b = np.array([*C, 0.910])
        out.append(F.holder_top(NS(inner=None), b, b + [0, 0, 0.11], 0.0085, ("t",)))
    assert out[0] == out[1] == {"name": "holder_50", "z": pytest.approx(0.972, abs=1e-3)}
    lab(9.0, 9.0, 0.0)
    assert top() is None


def test_off_is_the_old_grid(monkeypatch):
    monkeypatch.setenv("HOST2_RIM_FINE", "0")
    assert np.array_equal(F.rim_steps(0.015), np.arange(0.0075, 0.015 + F.RIM_M, F.RIM_STEP_M))
