"""HOST2_THIN_HELD: a straight way is free only if the thin part of what the hand holds is free on it, too (_twohand/thinheld.py)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from rua.bodies._twohand import thinheld as TH

_sp = importlib.util.spec_from_file_location("around_tests_1222", Path(__file__).with_name("test_around_1222.py"))
ta = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(ta)
P, GOAL = (0.45, 0.25, 1.25), (0.45, 0.05, 1.25)


def _held(extra):
    """A thing like the 10 mL pipette (a handle of 31 mm, a shaft of 4 mm under it, 0.24 m long) hanging in the left hand; (finder, q, held words)."""
    rows = [ta.rod("/r/thing/handle", 0, P, 0.0155, 0.10), ta.rod("/r/thing/shaft", 0, (P[0], P[1], P[2] - 0.17), 0.002, 0.24), *extra]
    F = ta.finder(rows, ["/r/thing"])
    q = ta.with_hand_at(F, "left", P)
    js = F.b["arms"]["left"]
    mv = ta.mover(F, q, js)
    p, R = (v[0] for v in mv.at(mv.fk(np.array([[q[n] for n in js]])), "left_hand_palm_link", (0.0, 0.0, 0.0)))
    return F, q, dict(held={"left": ["/r/thing"]}, palm_w={"left": (R, p)})


def _both(monkeypatch, extra):
    out = []
    for v in ("0", "1"):
        F, q, kw = _held(extra)
        monkeypatch.setenv("HOST2_THIN_HELD", v)
        out.append(ta.go(F, q, "left", GOAL, **kw)[0])
    return out


PANE = ta.box("/r/pane", -1, (0.45, 0.15, 1.02), (0.30, 0.003, 0.10))          # 3 mm thick, only as high as the shaft's lower part


def test_a_thin_pane_is_met_by_the_thin_shaft(monkeypatch):
    before, now = _both(monkeypatch, [PANE])
    assert before is None                                    # (the hole: 6 mm into anything was free, a pane of 3 mm is never deeper)
    assert now is not None and "pane" in now.info["in_the_way"]


def test_off_is_off(monkeypatch):
    monkeypatch.setattr(TH, "through", lambda *a: pytest.fail("looked"))
    monkeypatch.delenv("HOST2_THIN_HELD", raising=False)
    F, q, kw = _held([PANE])
    assert ta.go(F, q, "left", GOAL, **kw)[0] is None


def test_a_wall_beside_the_way_stays_free(monkeypatch):
    F, q, kw = _held([])
    js = F.b["arms"]["left"]
    x = ta.solve(F, q, "left", GOAL, js)
    mv = ta.mover(F, q, js)
    p, R = mv.at(mv.fk(ta.swing(np.array([q[n] for n in js]), x[0] if isinstance(x, tuple) else x, 200)), "left_hand_palm_link", (0.0, 0.0, 0.0))
    end = np.einsum("nij,j->ni", R, (np.array([P[0], P[1], P[2] - 0.29]) - p[0]) @ R[0]) + p          # the shaft's lower end on the swing (it bends by 14 mm)
    k = int(end[:, 0].argmax())
    air = 0.0015
    wall = ta.box("/r/wall", -1, (end[k, 0] + 0.002 + air + 0.01, end[k, 1], end[k, 2] + 0.002), (0.02, 0.40, 0.004))
    assert 0.2 < k / len(end) < 0.8 and end[k, 0] - end[0, 0] > 0.005          # (it comes near on the way, not at the start)
    assert _both(monkeypatch, [wall]) == [None, None]


def test_what_it_touches_at_the_start_is_left_out(monkeypatch):
    rail = ta.box("/r/rail", -1, (0.45, 0.249, 1.02), (0.03, 0.006, 0.02))          # the shaft stands in it already: today's rule keeps that, this one does not judge it
    assert _both(monkeypatch, [rail]) == [None, None]


def test_the_limit_of_a_ball():
    s = np.array([[0, 0, 0, r] for r in (0.0029, 0.0043, 0.008, 0.0155)])
    assert np.allclose(TH.limit(s, 0.006), [0.003, 0.003, 0.0048, 0.006])
    assert np.allclose(TH.limit(s, 0.002), 0.002)            # never more than the thing was allowed before


def test_a_way_round_a_thin_thing_gets_more_time(monkeypatch):
    """21:41 by hand: stopped at the rail, 2.4 s were too short to find the way that was there."""
    got = {}

    def search(self, mv, sc, joints, X, goals, Ds, held, lever, info, until, *a, **k):
        got["s"] = until - ta.AR.time.perf_counter()
        info["way"] = "none found"
        return None, {}

    monkeypatch.setattr(ta.AR.Finder, "_search", search)
    monkeypatch.setattr(ta.AR.Finder, "_by_its_line", lambda self, *a: None)
    F, q, kw = _held([PANE])
    monkeypatch.setenv("HOST2_THIN_HELD", "1")
    ta.go(F, q, "left", GOAL, **kw)
    assert 0.0 < got.pop("s") <= 4.0                       # =1: stopped, looked for as long as before (ta.go asks for 4 s)
    monkeypatch.setenv("HOST2_THIN_HELD", "2")
    ta.go(F, q, "left", GOAL, **kw)
    assert got.pop("s") > 4.0
    monkeypatch.setattr(TH, "through", lambda *a: None)          # stopped by the old look: as before
    ta.go(F, q, "left", GOAL, **kw)
    assert got.get("s", 0.0) <= ta.AR.HELD_LIMIT_S
