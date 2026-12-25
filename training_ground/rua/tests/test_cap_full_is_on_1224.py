"""HOST2_CAP_FULL_IS_ON: a cap whose count gets full while no hand grips it is on; run on the lab's own ScrewCap (test_cap_true_turn_1223.py)"""
import math

import numpy as np
import pytest

from rua.host2 import cap_true as TT
from rua.tests.test_cap_true_turn_1223 import World, caps  # noqa: F401

# run5, slot 42, sensitiser v62: the opening fingers took the cap 14 deg back, the next grip turned it on again, and the fingers that opened after it gave the 14 deg back: 459 of 450, no hand on it
LAST = [(-30, -30, 0, "g"), (30, 14, 0, "o"), (-15, -15, 0, "g"), (30, -14, 0, "o")]


def world(caps, mp, full, true=2, **k):
    mp.setenv("HOST2_CAP_FULL_IS_ON", str(int(full)))
    return World(caps, true, mp=mp, **k)


def test_the_two_of_run5(caps, monkeypatch):
    w = world(caps, monkeypatch, 0, count0=410)
    n = w.play(LAST)
    assert n[-2] < 450 <= n[-1] and not bool(w.sem.on[0]) and int(w.sem.closed[0]) == 0                      # as it was: told full, judged off
    assert w.play([(0, 0, 0, "o")] * 3)[-1] >= 450 and not bool(w.sem.on[0])                                 # .. for good
    w = world(caps, monkeypatch, 1, count0=410)
    w.play(LAST)
    assert bool(w.sem.on[0]) and int(w.sem.closed[0]) == 1 and float(w.sem.twist[0]) == 0.0 and w.up == pytest.approx(0.0, abs=1e-3)
    w.play([(0, 0, 0, "o")] * 3)
    assert bool(w.sem.on[0]) and int(w.sem.closed[0]) == 1


def test_short_of_the_whole_way_it_stays_off(caps, monkeypatch):
    w = world(caps, monkeypatch, 1, count0=402)
    n = w.play(LAST + [(0, 0, 0, "o")] * 3)
    assert 440 < n[-1] < 450 and not bool(w.sem.on[0]) and int(w.sem.closed[0]) == 0
    w = world(caps, monkeypatch, 1, count0=440)
    w.play([(0, -400, 0, "o"), (0, 0, 90, "o")])                                                            # turned on by nobody's grip: adds nothing, closes nothing
    assert not bool(w.sem.on[0]) and w.count() == pytest.approx(440, abs=0.2)


def test_nothing_is_on_that_has_not_turned_the_whole_way(caps, monkeypatch):
    rng, shut = np.random.default_rng(1224), [0, 0]
    for k in range(30):
        n0, U = float(rng.integers(60, 110)), lambda a, b: float(rng.integers(a, b))
        plan = [z for _ in range(2) for z in ((-20, U(-22, -8), U(-3, 3), "g"), (20, U(-5, 20), U(-3, 3), "o"), (-10, U(-12, -4), 0.0, "g"), (20, U(-20, 5), 0.0, "o"))]
        ws = [world(caps, monkeypatch, on, need=120.0, count0=n0) for on in (0, 1)]
        real = n0
        for h, c, b, st in plan:
            m = []
            for on, w in enumerate(ws):
                monkeypatch.setenv("HOST2_CAP_FULL_IS_ON", str(on))                                         # (read at every step)
                m.append(w.play([(h, c, b, st)])[-1])
            low = real
            real = max(0.0, real - (c - b))
            if bool(ws[1].sem.on[0]):
                shut[1] += 1
                assert max(low, real) >= 120.0 - 0.3
                shut[0] += bool(ws[0].sem.on[0])
                break
            assert m[0] == m[1]                                                                             # until then to the last digit the same
    assert shut[1] > shut[0] > 0                                                                            # some closed in a grip (both), some without (only with the switch)


def test_in_a_grip_uncapping_and_the_other_values_as_before(caps, monkeypatch):
    got = []
    for on in (0, 1):
        w = world(caps, monkeypatch, on, count0=5)
        a = w.play([(-30, -30, 0, "g"), (30, 5, 0, "o")] * 20)
        v = world(caps, monkeypatch, on, on=True)
        b = v.play([(60, 60, 0, "g"), (-60, 0, 0, "o")] * 9)
        u = world(caps, monkeypatch, on, true=1, count0=410)
        c = u.play(LAST)
        got.append((a, w.cap, int(w.sem.closed[0]), b, v.cap, int(v.sem.opened[0]), c, bool(u.sem.on[0])))
    assert got[0] == got[1] and got[0][2] == 1 and got[0][5] == 1


def test_which_value_is_which(monkeypatch):
    for t, f, want in (("2", "1", True), ("2", "0", False), ("1", "1", False), ("0", "1", False)):
        monkeypatch.setenv(TT.ENV, t); monkeypatch.setenv("HOST2_CAP_FULL_IS_ON", f)
        assert TT.full_is_on() is want


def test_the_run_passes_the_switch():
    from rua.rl_lab import fleet

    assert "HOST2_CAP_FULL_IS_ON=${HOST2_CAP_FULL_IS_ON:-0}" in fleet.start_script()
