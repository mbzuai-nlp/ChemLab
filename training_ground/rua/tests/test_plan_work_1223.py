"""HOST2_PLAN_WORK: the way finder's limits as counted work (rua/bodies/_twohand/planwork.py).
Default 0: around.py is what it was (its `time`, its Scene, Moving and Finder).  1: `time` is the counting clock; Scene.clear, pairs, clear_at, Moving.solve, Finder._nearest and
Finder.way count; the same plan gives the same way every time, whatever the machine does meanwhile; the wall's clock ends a plan only as the last stop.
The made-up balance of test_land_from_above_1223; no simulator."""
import importlib.util
import sys
import time

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import planwork as PW  # noqa: E402
from rua.tests import test_around_1222 as TA  # noqa: E402
from rua.tests import test_land_from_above_1223 as TL  # noqa: E402

COUNTED = (("Scene", "clear"), ("Scene", "pairs"), ("Scene", "clear_at"), ("Moving", "solve"), ("Finder", "way"))


def finder_loaded_again(monkeypatch, value, fair=None):
    """around.py read once more, as a module of its own, with the switch at `value` (it is read when the finder is loaded)"""
    for k, v in (("HOST2_PLAN_WORK", value), ("HOST2_FAIR_PLAN_CLOCK", fair)):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location("rua.bodies._twohand.around_read_again_work_1223", TA.AR.__file__)
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, m)
    spec.loader.exec_module(m)
    return m


def is_counted(m):
    return [bool(getattr(getattr(m, c).__dict__[n], "_plan_work", False)) for c, n in COUNTED] + [bool(getattr(getattr(m.Finder.__dict__["_nearest"], "__func__", None), "_plan_work", False))]


@pytest.mark.parametrize("value", [None, "0", "2", "yes"])
def test_by_default_nothing_of_the_finder_is_touched(monkeypatch, value):
    m = finder_loaded_again(monkeypatch, value)
    assert not PW.on() and m.time is not PW.CLOCK and not isinstance(m.time, PW.Work)
    assert is_counted(m) == [False] * 6


def test_the_switch_puts_the_counting_clock_in(monkeypatch):
    m = finder_loaded_again(monkeypatch, "1")
    assert PW.on() and m.time is PW.CLOCK and is_counted(m) == [True] * 6
    assert m.time.sleep is time.sleep
    assert PW.install(m) and is_counted(m) == [True] * 6                     # put in twice: counted once
    assert not getattr(m.Scene.__dict__["clear"].__wrapped__, "_plan_work", False)


def test_it_takes_the_place_of_the_fair_clock(monkeypatch):
    m = finder_loaded_again(monkeypatch, "1", fair="1")
    assert m.time is PW.CLOCK


def test_the_clock_counts_and_does_not_pass():
    c = PW.Work()
    a = c.perf_counter()
    time.sleep(0.05)
    assert c.perf_counter() - a == pytest.approx(PW.S_READ)                  # 50 ms on the wall: one look at the clock
    c.did("clear", 1000, PW.S_CLEAR)
    c.did("solve", 64 * 10, PW.S_SOLVE)
    assert c.perf_counter() - a == pytest.approx(2 * PW.S_READ + 1000 * PW.S_CLEAR + 640 * PW.S_SOLVE)
    assert c.at().units["clear"] == 1000 and c.at().units["solve"] == 640


def test_a_loop_that_only_looks_at_the_clock_ends():
    c = PW.Work()
    until, n = c.perf_counter() + 0.01, 0
    while c.perf_counter() < until:
        n += 1
    assert n == pytest.approx(0.01 / PW.S_READ, abs=2)


def test_the_wall_is_the_last_stop_only(monkeypatch):
    c = PW.Work()
    c.begin()
    a = c.perf_counter()
    assert c.perf_counter() - a < 1.0 and not c.at().stopped
    monkeypatch.setattr(PW, "STOP_WALL_S", 0.0)                              # the plan is "too long on the wall" at once
    assert c.perf_counter() - a > 1e3 and c.at().stopped                     # every limit is over
    b = c.perf_counter()
    given_back = b + PW.JUMP_S                                               # a limit that was given the jump back (the landing rule gives its share back)
    assert c.perf_counter() > given_back                                     # is over at the next look: it jumps at every look from then on
    assert c.end().get("stopped_by_wall") is True
    monkeypatch.setattr(PW, "STOP_WALL_S", 20.0)
    c.begin()                                                                # the next plan: not stopped, and the count begins anew
    assert c.perf_counter() == pytest.approx(PW.S_READ) and not c.at().stopped
    took = c.end()
    assert "stopped_by_wall" not in took and took["work"] == {"reads": 1} and took["wall_ms"] >= 0
    assert PW.STOP_WALL_S == 20.0


def test_a_plan_cut_by_the_wall_ends_and_the_next_one_is_whole(counting, monkeypatch):
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    F, _q, _kw, _G, w0, _j, _x = TL.way(0.0, roof=0.004)
    whole = dict(F.last["work"])
    monkeypatch.setattr(PW, "STOP_WALL_S", 0.0)
    t0 = time.perf_counter()
    F, _q, _kw, _G, _w, _j, _x = TL.way(0.0, roof=0.004)
    assert F.last.get("stopped_by_wall") is True and time.perf_counter() - t0 < 20.0
    assert F.last["work"].get("clear", 0) <= whole.get("clear", 0)
    monkeypatch.setattr(PW, "STOP_WALL_S", 20.0)
    F, _q, _kw, _G, w1, _j, _x = TL.way(0.0, roof=0.004)
    assert "stopped_by_wall" not in F.last and F.last["work"] == whole and same_way(w0, w1)


def test_a_plan_inside_a_plan_is_one_plan():
    c = PW.Work()
    c.begin()
    c.did("pairs", 3, PW.S_PAIRS)
    c.begin()
    c.did("pairs", 2, PW.S_PAIRS)
    assert c.end() == {}
    assert c.end()["work"] == {"pairs": 5}


@pytest.fixture
def counting(monkeypatch):
    """the finder of the other tests with the counting put in, and taken away again"""
    AR = TA.AR
    kept = {(c, n): getattr(AR, c).__dict__[n] for c, n in COUNTED}
    was = AR.time
    monkeypatch.setenv("HOST2_PLAN_WORK", "1")
    assert PW.install(AR)
    yield AR
    for (c, n), f in kept.items():
        setattr(getattr(AR, c), n, f)
    AR.time = was


def same_way(a, b):
    return (a is None) == (b is None) and (a is None or ((a.Q is None) == (b.Q is None) and bool(a.goals) == bool(b.goals) and (a.Q is None or (a.Q.shape == b.Q.shape and bool(np.array_equal(a.Q, b.Q))))))


@pytest.mark.parametrize("dz0, kw", [(0.03, {}), (0.0, {}), (0.0, {"roof": 0.004})])
def test_the_same_plan_is_the_same_way_every_time(counting, monkeypatch, dz0, kw):
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    F, _q, _kw, _G, w0, _j, _x = TL.way(dz0, **kw)
    work0 = dict(F.last["work"])
    assert work0.get("clear", 0) > 0 and F.last["wall_ms"] >= 0 and "stopped_by_wall" not in F.last
    for busy in (0.0, 0.02):                                                 # the second time the machine is slower: every look at the room waits
        if busy:
            f = counting.Scene.__dict__["clear"]

            def slow(self, *a, _f=f, **k):
                time.sleep(busy)
                return _f(self, *a, **k)

            monkeypatch.setattr(counting.Scene, "clear", slow)
        F, _q, _kw, _G, w1, _j, _x = TL.way(dz0, **kw)
        assert same_way(w0, w1), "the same start gave another way"
        assert F.last["work"] == work0                                       # and the same work, to the pose
    if w0 is not None:
        assert w0.info["plan_ms"] == w1.info["plan_ms"]                      # counted milliseconds: the same number


def test_a_way_is_still_found(counting, monkeypatch):
    monkeypatch.setenv("HOST2_LAND_FROM_ABOVE", "1")
    F, q, kw, G, w, joints, _x = TL.way(0.03)
    assert w is not None and w.Q is not None and not w.goals
    assert TL.over_the_pan(F, q, kw, G, w.Q, joints) >= counting.LAND_M - 0.0005



def test_the_table_of_nearest_nodes_is_counted_and_is_the_same_table(monkeypatch):
    """Finder._nearest works in numpy between its looks at the clock: with the switch on its blocks are counted (nodes x nodes x joints), so its limit ends
    it; where it is not cut, the table is the one of before."""
    m0, m = finder_loaded_again(monkeypatch, "0"), finder_loaded_again(monkeypatch, "1")
    rng = np.random.default_rng(0)
    A = rng.normal(size=(700, 9))
    ix, fresh = np.arange(700), np.arange(700)[::3]
    nb0, c0 = m0.Finder._nearest(A, fresh, ix, np.ones(9), 12, time.perf_counter() + 1e6)
    PW.CLOCK.begin()
    try:
        t = m.time.perf_counter()
        nb, c = m.Finder._nearest(A, fresh, ix, np.ones(9), 12, t + 1e6)
        took = m.time.perf_counter() - t
        assert np.array_equal(np.sort(nb, 1), np.sort(nb0, 1)) and np.allclose(np.sort(c, 1), np.sort(c0, 1))
        assert took == pytest.approx(len(fresh) * 700 * 9 * PW.S_NEAR + (len(range(0, len(fresh), 64)) - 1 + 1) * PW.S_READ)
        B = rng.normal(size=(20000, 9))                      # (a table of 20000 x 20000: 14 counted seconds; its limit of 0.2 ends it, on any machine at the same block)
        iy = np.arange(len(B))
        cut = [len(m.Finder._nearest(B, iy, iy, np.ones(9), 12, m.time.perf_counter() + 0.2)[0]) for _ in range(2)]
        assert 0 < cut[0] == cut[1] < len(B) and cut[0] % 64 == 0
    finally:
        PW.CLOCK.end()
