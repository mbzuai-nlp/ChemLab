"""HOST2_SHIFT_TOLD=2: the shift that is no fault, with each place's own circle (rua/skills/_now.py shift_ok_by_kind, circle)."""
import math
import random

import pytest

from rua.skills import _now as N

KEY = [(("place", "bench"), ("position", f"P{i}")) for i in range(6)]


def where(at, targets, r):
    """the lab's rule for a thing that stands upright (executor.py where()): the nearest place whose circle takes it; else the nearest one within 300 mm that is no pad for caps"""
    near = sorted((math.dist(at, xy), i, k, cap, kind) for i, (xy, kind, k, cap) in enumerate(targets))
    took = [q for q in near if q[0] < (max(0.01, 0.075 - r) if q[4] == "pad" else 0.05 if q[4] == "storage" else 0.04)]
    took = took[:1] or [q for q in near if q[0] < 0.30 and not q[3]][:1]
    return took[0][2] if took else "elsewhere"


def limit(targets, p0, r, fn=N.shift_ok_by_kind):
    rows = [(math.dist(xy, p0), 0.0, k, cap, N.circle(kind, r), N.circle(kind, r, own=True)) for xy, kind, k, cap in targets]
    return fn(p0, KEY[0], rows if fn is N.shift_ok_by_kind else [q[:4] for q in rows])


def test_what_it_allows_the_lab_allows_and_it_never_says_less_than_1():
    rnd, more, said = random.Random(5), 0, 0
    for _ in range(3000):
        r = rnd.choice([0.0085, 0.014, 0.029, 0.048])
        targets = [((0.0, 0.0), rnd.choice(["pad", "holder", "storage"]), KEY[0], False)]
        for i in range(1, rnd.randint(2, 6)):
            a, d, cap = rnd.uniform(0, 6.3), rnd.choice([0.045, 0.05, 0.07, 0.1, 0.19, 0.38]), rnd.random() < 0.3
            targets.append(((d * math.cos(a), d * math.sin(a)), "pad" if cap else rnd.choice(["pad", "holder", "storage"]), None if cap else KEY[i], cap))
        p0 = (rnd.uniform(-0.01, 0.01), rnd.uniform(-0.01, 0.01))
        v = limit(targets, p0, r)
        one = limit(targets, p0, r, N.shift_ok)
        assert v is not None and v >= one - 1e-6
        more += v > one + 1.0
        for _s in range(12 if v > 0.1 else 0):
            a, s = rnd.uniform(0, 6.3), 1e-3 * v * rnd.choice([1.0, 1.0, rnd.random()]) - 1e-6
            assert where((p0[0] + s * math.cos(a), p0[1] + s * math.sin(a)), targets, r) == KEY[0]
            said += 1
    assert more > 500 and said > 10000


@pytest.mark.parametrize("targets, r, mm", [
    ([((0, 0), "holder", KEY[0], False), ((0.05, 0), "holder", KEY[1], False), ((-0.05, 0), "holder", KEY[2], False)], 0.0085, 25.0),          # a rack's cell, 50 mm from the next
    ([((0, 0), "pad", KEY[0], False), ((0.07, 0), "pad", None, True)], 0.048, 43.0),                                                          # a bottle with a cap's pad 70 mm away
    ([((0, 0), "pad", KEY[0], False), ((0.376, 0), "pad", KEY[1], False)], 0.048, 188.0)])
def test_numbers(targets, r, mm):
    assert limit(targets, (0.0, 0.0), r) == pytest.approx(mm, abs=0.1)


def test_a_seat_with_a_finer_rule_gives_no_circle_of_its_own():
    assert N.circle("seat", 0.01, own=True) == 0.0 and N.circle("holder", 0.01, 0.005, own=True) == 0.0 and N.circle("ring", 0.01, 0.05) == pytest.approx(0.1)
    assert N.shift_ok_by_kind((0, 0), KEY[0], [(0.0, 0.0, KEY[1], False, 0.04, 0.04)]) is None and N.shift_ok_by_kind((0, 0), None, []) is None


def test_off_and_one_are_as_they_were():
    import os
    v = os.environ.get("HOST2_SHIFT_TOLD", "0")
    assert N.SHIFT_BY_KIND is (v == "2") and N.SHIFT_TOLD is (v in ("1", "2"))
