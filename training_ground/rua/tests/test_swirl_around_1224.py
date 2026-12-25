"""RUA_SWIRL_AROUND=1 counts whole rounds about one point beside the turning of the direction of travel.  A round that was made counts, nothing that is no swirl passes by it, and 2 rounds stay 2."""
import math
import os

import pytest

pytest.importorskip("numpy")
from rua.skills.swirl import around as AR  # noqa: E402
from rua.skills.swirl import judge as J  # noqa: E402


class Inner:
    p, tilt = (0.0, 0.0, 1.0), 0.0
    def held(self, n): return True
    def pose(self, n): return self.p, (1.0, 0.0, 0.0, 0.0)
    def tilt_deg(self, q): return self.tilt


@pytest.fixture(autouse=True)
def as_trained(monkeypatch):
    monkeypatch.setattr(J, "COUNT", True)
    monkeypatch.setattr(J, "STROKES", True)
    monkeypatch.setattr(J.SwirlWatch, "STEP_MIN_MM", 3.0)


def watch(pts, on, monkeypatch, held=None, tilt=None):
    monkeypatch.setenv(AR.ENV, "1" if on else "0")
    i = Inner()
    w = J.SwirlWatch(i, "a", False, (0.0, 0.0))
    now = [True]
    w._held = lambda: now[0]
    for k, (x, y) in enumerate(pts):
        i.p, i.tilt, now[0] = (x / 1e3, y / 1e3, 1.0), 0.0 if tilt is None else tilt[k], True if held is None else held[k]
        w.sample()
    return w.readout({})


def rounds(*a, **k): return watch(*a, **k)["revolutions"]


def drive(goals, over=0.0, aside=0.0, every=3.0):
    """Straight moves with a swing of over mm past each stop and aside mm beside it."""
    out = [goals[0]]
    for a, b in zip(goals, goals[1:]):
        n = math.dist(a, b)
        if n < 0.01:
            continue
        u, k = ((b[0] - a[0]) / n, (b[1] - a[1]) / n), max(2, int(n / every))
        out += [(a[0] + u[0] * n * j / k, a[1] + u[1] * n * j / k) for j in range(1, k + 1)]
        out += [(b[0] + u[0] * o - u[1] * aside, b[1] + u[1] * o + u[0] * aside) for o in (over, over / 2)] + [b]
    return out


def ring(r, n, made, way=1):
    return [(r * math.cos(way * 2 * math.pi * i / n), r * math.sin(way * 2 * math.pi * i / n)) for i in range(int(round(made * n)) + 1)]


def strokes(r, ways, k=24):
    return [p for i in range(k) for p in ((0.0, 0.0), (r * math.cos(2 * math.pi * i / ways), r * math.sin(2 * math.pi * i / ways)))]


def arcs(r, deg, k=12):
    return [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for i in range(k) for a in (range(0, deg + 1, 15) if i % 2 == 0 else range(deg, -1, -15))]


@pytest.mark.parametrize("way", (1, -1))
@pytest.mark.parametrize("n", (5, 6, 8))
@pytest.mark.parametrize("wide", (25.0, 30.0, 40.0, 60.0))
def test_a_swirl_with_a_swing_back_at_each_stop_is_two_rounds(wide, n, way, monkeypatch):
    p = drive(ring(wide / 2, n, 2.5, way), 8.0)
    assert rounds(p, False, monkeypatch) < 1.0 and rounds(p, True, monkeypatch) >= 2.0
    assert watch(p, True, monkeypatch)["revolutions"] <= 2.5


@pytest.mark.parametrize("over", (0.0, 4.0, 8.0))
@pytest.mark.parametrize("made", (0.6, 1.2, 1.6, 1.8))
def test_fewer_than_two_rounds_are_never_two(made, over, monkeypatch):
    for n in (5, 6, 8, 12):
        if int(round(made * n)) < 2 * n:
            assert rounds(drive(ring(20.0, n, made), over), True, monkeypatch) < 2.0


@pytest.mark.parametrize("over,aside", [(0.0, 0.0), (2.5, 0.0), (4.0, 3.0), (6.0, 0.0), (8.0, 3.0)])
def test_what_is_no_swirl_passes_no_more_than_before(over, aside, monkeypatch):
    none = [strokes(r, w) for r in (10.0, 20.0, 40.0) for w in range(1, 13)] + [strokes(30.0, 360 / 61)] + [arcs(r, d) for r in (20.0, 40.0) for d in (90, 180, 270)]
    none += [[((-1) ** i * 30.0, 0.0) for i in range(24)], [((-1) ** i * 30.0, 4.0 * (-1) ** (i // 2)) for i in range(24)], [(3.0 * i, 0.0) for i in range(100)]]
    none.append([(40.0 * math.sin(t), 40.0 * math.sin(t) * math.cos(t)) for t in (2 * math.pi * i / 24 for i in range(24 * 6 + 1))])
    for p in none:
        q = drive(p, over, aside)
        a, b = rounds(q, False, monkeypatch), rounds(q, True, monkeypatch)
        assert b == a or b < 2.0


def test_a_straight_carry_is_no_part_of_a_round(monkeypatch):
    assert rounds([(3.0 * i, 0.0) for i in range(120)], True, monkeypatch) == 0.0


def test_what_moves_in_no_hand_or_leans_too_far_goes_round_nothing(monkeypatch):
    p = drive(ring(20.0, 8, 2.5), 8.0)
    n = len(p)
    assert rounds(p, True, monkeypatch) == 2.0
    third = [not (n // 3 < i < n // 3 + 12) for i in range(n)]
    assert rounds(p, True, monkeypatch, held=third) < 2.0
    assert rounds(p, True, monkeypatch, tilt=[0.0 if t else 25.0 for t in third]) < 2.0
    k = next(i for i in range(n // 3, n) if math.dist(p[i - 1], p[i + 1]) < 6.0 and math.dist(p[i - 1], p[i]) > 1.0)
    assert rounds(p, True, monkeypatch, held=[i != k for i in range(n)]) == 2.0      # one empty reading, the thing less than 6 mm on


def test_off_it_is_not_there(monkeypatch):
    monkeypatch.delenv(AR.ENV, raising=False)
    assert J.SwirlWatch(Inner(), "a", False).around is None
