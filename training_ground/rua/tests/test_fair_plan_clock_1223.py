"""HOST2_FAIR_PLAN_CLOCK: the way finder's limits count the time its thread could have had a core (rua/bodies/_twohand/fairclock.py).
Default 0: `time` in around.py is what it was.  1: it is fairclock.CLOCK: the wall's seconds less the seconds the thread stood in the queue for a core,
a second of it never longer than MOST seconds of the wall.  The made-up balance of test_land_from_above_1223; no simulator."""
import importlib.util
import sys
import threading
import time

import pytest

pytest.importorskip("warp")
from rua.bodies._twohand import fairclock as FC  # noqa: E402
from rua.tests import test_land_from_above_1223 as TL  # noqa: E402

AR = TL.AR


def finder_loaded_again(monkeypatch, value):
    """around.py read once more, as a module of its own, with the switch at `value` (the switch is read when the finder is loaded)"""
    if value is None:
        monkeypatch.delenv("HOST2_FAIR_PLAN_CLOCK", raising=False)
    else:
        monkeypatch.setenv("HOST2_FAIR_PLAN_CLOCK", value)
    monkeypatch.delenv("HOST2_PLAN_WORK", raising=False)     # (counted work takes this clock's place when it is on: this file tests the fair clock by itself)
    spec = importlib.util.spec_from_file_location("rua.bodies._twohand.around_read_again_1223", AR.__file__)
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, m)           # (the file's last lines look the module up by its name: picture_keep)
    spec.loader.exec_module(m)
    return m


class Two:
    """a wall clock and a queue of a test's own: tick(wall seconds, of which waited)"""

    def __init__(self):
        self.t, self.w = 100.0, 7.0

    def tick(self, d, waited=0.0):
        self.t, self.w = self.t + d, self.w + waited

    def clock(self, **kw):
        return FC.Clock(wall=lambda: self.t, waited=lambda: self.w, **kw)


@pytest.mark.parametrize("value", [None, "0", "2", "yes"])
def test_by_default_the_finder_has_the_clock_it_had(monkeypatch, value):
    m = finder_loaded_again(monkeypatch, value)
    assert m.time is not FC.CLOCK and not isinstance(m.time, FC.Clock)
    assert not FC.on()


def test_the_switch_gives_the_finder_the_fair_clock(monkeypatch):
    m = finder_loaded_again(monkeypatch, "1")
    assert m.time is FC.CLOCK and FC.on()
    assert m.time.sleep is time.sleep and m.time.time is time.time           # everything but perf_counter is the module's own


def test_a_thread_that_never_waits_has_the_walls_seconds():
    two = Two()
    c = two.clock()
    a = c.perf_counter()
    for _ in range(10):
        two.tick(0.12)
    assert c.perf_counter() - a == pytest.approx(1.2)


def test_the_time_in_the_queue_is_not_counted():
    two = Two()
    c = two.clock()
    a = c.perf_counter()
    two.tick(1.0, waited=0.6)
    assert c.perf_counter() - a == pytest.approx(0.4)
    two.tick(0.5)
    assert c.perf_counter() - a == pytest.approx(0.9)


def test_a_second_never_lasts_longer_than_most():
    two = Two()
    c = two.clock()
    a = c.perf_counter()
    two.tick(1.0, waited=0.95)                                               # hardly ever on a core
    assert c.perf_counter() - a == pytest.approx(1.0 / FC.MOST)
    assert FC.MOST == 4.0
    two.tick(2.0, waited=2.5)                                                # (more waiting than time: the queue's count is late by a tick)
    assert c.perf_counter() - a == pytest.approx(3.0 / FC.MOST)
    two.tick(1.0)                                                            # a free core again: only OWED_S of what was let off is taken back
    assert c.perf_counter() - a == pytest.approx(3.0 / FC.MOST + 1.0 - FC.OWED_S)


def test_it_never_runs_back_and_each_thread_has_its_own():
    c = FC.Clock()
    v = [c.perf_counter() for _ in range(2000)]
    assert all(b >= a for a, b in zip(v, v[1:]))
    assert c._waited() >= 0.0 and c.reads == 2000
    got = []
    t = threading.Thread(target=lambda: got.append((c.perf_counter(), c._at.fd)))
    t.start()
    t.join()
    assert got and got[0][1] != c._at.fd                                     # its own file of /proc, its own count
    assert abs(got[0][0] - time.perf_counter()) < 5.0                        # a new thread starts at the wall's time


def test_a_limit_lasts_twice_as_long_for_a_thread_that_waits_half_of_the_time():
    t0 = time.perf_counter()
    c = FC.Clock(waited=lambda: 0.5 * (time.perf_counter() - t0))
    a, n = c.perf_counter(), 0
    while c.perf_counter() < a + 0.1:
        n += 1
    took, fair = time.perf_counter() - t0, c.perf_counter() - a
    assert took > 0.19 and n > 10                                            # (no upper end: beside sixty simulators the test itself waits for a core)
    assert fair <= 0.55 * (time.perf_counter() - t0) + 0.01
    assert c._at.owed <= FC.OWED_S


def test_the_finder_finds_the_same_way_on_the_fair_clock(monkeypatch):
    _F, _q, _kw, _G, w0, _j, _x = TL.way(0.03)
    c = FC.Clock()
    monkeypatch.setattr(AR, "time", c)
    F, _q, _kw, _G, w1, _j, _x = TL.way(0.03)
    assert (w0 is None) == (w1 is None) and (w0.Q is None) == (w1.Q is None) and bool(w0.goals) == bool(w1.goals)
    assert w1.Q is not None and not w1.goals                                 # a way to the goal itself
    assert 0 < c.reads < 20000                                               # the price: reads of /proc in one plan (1.8 microseconds each)
    assert w1.info["plan_ms"] >= 0
