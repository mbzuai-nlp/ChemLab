"""HOST2_SHIFT_TOLD=1: the line of uncap and recap says how far the container may stand from where it stood (rua/skills/_now.py shift_ok)."""
import pytest

from rua.skills import _now as N

A, B = (("place", "bench"), ("position", "P1")), (("place", "bench"), ("position", "P2"))


def moved(shift, places_x, own_tol, half=0.075):
    """the lab's where() on a line (executor.py): the nearest place whose circle takes it, else the nearest one within 300 mm"""
    near = sorted((abs(x - shift), k) for x, k in places_x)
    took = [q for q in near if q[0] < own_tol] or [q for q in near if q[0] < 0.300]
    return not took or took[0][1] != A


@pytest.mark.parametrize("gap", [0.12, 0.15, 0.188, 0.26, 0.5, 0.9])
@pytest.mark.parametrize("off", [0.0, 0.011])
def test_a_shift_it_allows_is_one_the_judge_allows(gap, off):
    v = N.shift_ok((0, 0, 0), A, [(off, 0.0, A, False), (gap, 0.0, B, False), (0.02, 0.4, B, False)])          # the last one: a shelf above
    assert v == pytest.approx(1e3 * min(0.300 - off, 0.5 * (gap - off), gap - 0.075))
    for tol in (0.010, 0.046, 0.075):
        for sign in (1, -1):
            assert not moved(sign * (1e-3 * v - 1e-6), [(sign * off, A), (gap, B)], tol)


def test_close_neighbours_and_no_place_say_nothing():
    assert N.shift_ok((0, 0, 0), A, [(0.0, 0.0, A, False), (0.06, 0.0, B, False)]) == 0.0
    assert N.shift_ok((0, 0, 0), A, [(0.0, 0.0, A, False), (0.1, 0.0, None, True)]) == pytest.approx(25.0)          # a pad for caps beside it
    assert N.shift_ok((0, 0, 0), A, [(0.1, 0.0, B, False)]) is None and N.shift_ok((0, 0, 0), None, [(0.0, 0.0, A, False)]) is None


def test_the_line():
    d = {"tilt": 0.0, "side_mm": 15.2, "how": "upright", "on": "at bench:P1"}
    old = "stands upright at bench:P1, 15 mm from where it stood"
    assert N._stands(d) == old and N._stands(dict(d, shift_ok_mm=None)) == old and N._stands(dict(d, shift_ok_mm=9.0)) == old
    assert N._stands(dict(d, shift_ok_mm=71.8)) == old + " (up to 71 mm is no fault)"
    assert N._stands(dict(d, side_mm=1.0, shift_ok_mm=71.8)) == "stands upright at bench:P1"
