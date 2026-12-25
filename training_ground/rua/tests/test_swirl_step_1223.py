"""RUA_SWIRL_STEP_MM: the direction of a swirl is read every 3 mm, so that the swing at each stop of a wide circle takes no turns away; strokes to and fro still count nothing."""
import importlib
import math

import pytest

from rua.skills.swirl import judge as J

# mm; rinse_water_rx in the right hand of the G1-D, 28 moves of 14 a round at 0.15 m/s round a circle of 50 mm: 2.00 rounds (lab 2, slot 90), every sample of the lab's own watch
DRIVEN = [
    (57.3, 122.8), (58, 122.9), (56.3, 123), (52.1, 121.8), (44.6, 118.5), (38, 119.4), (40.4, 118.7), (37.8, 118.4), (35.7, 117.5), (34.9, 117.4), (34.8, 117.6), (35.2, 117.8),
    (35.8, 117.3), (33.3, 115.3), (28, 110.6), (19.2, 107.8), (20.3, 106.4), (19, 104.6), (17.6, 103.6), (17.3, 103.6), (17.7, 103.8), (18.2, 103.2), (16.7, 99.8), (13.4, 92.7),
    (8.2, 86.5), (6.9, 83.5), (7, 83.1), (8.1, 83.8), (10.2, 81.3), (10.7, 70), (4.9, 60.2), (5.1, 60.1), (8.6, 61.6), (12, 56.9), (15.9, 45.5), (15.7, 39.7), (16.7, 40.9), (18.9, 41.2),
    (25, 36.2), (33.4, 28.8), (34.6, 26.8), (34.8, 27.7), (37.4, 27.3), (46.9, 24.7), (56.5, 23), (57.1, 22.9), (56.6, 23), (60.4, 23.6), (72.1, 26), (80, 28.5), (79, 28.3), (78, 28.3),
    (82.6, 32.2), (93.5, 39.7), (98.9, 42.9), (96.1, 42.1), (94.6, 43.4), (98.2, 51.1), (106.5, 60.2), (109.7, 62.2), (105.5, 62), (104.1, 62.3), (104.1, 64.8), (104.5, 69.2),
    (103.9, 75.6), (106.5, 81), (107.3, 82.8), (106.7, 84), (105.4, 84.2), (103.9, 85.3), (102.8, 87.9), (101.1, 91.3), (98.9, 95.6), (98, 100.4), (98.4, 100.9), (97.5, 101.8), (96.9, 103),
    (96.4, 103.8), (95.9, 104.1), (95.3, 105.1), (91.8, 107.7), (86.2, 111), (83.9, 114.5), (82.2, 115.3), (79.5, 116.1), (77.5, 116.9), (77, 117.7), (77.2, 118.2), (78.1, 118.1),
    (76.4, 118.4), (66.4, 120.4), (55.1, 122.8), (54.5, 123), (56.5, 122.8), (54.9, 121.8), (42.3, 118.4), (29.4, 116.9), (31.7, 117.6), (35.3, 117.8), (35, 115.7), (26.5, 108.4),
    (13.4, 103.1), (13.3, 103), (17.7, 104.1), (18.9, 102.3), (15.2, 94), (6.4, 84.7), (4, 82.4), (7.2, 83.8), (9.4, 82.9), (9.7, 75.1), (6.9, 64.1), (4.8, 60.3), (6.6, 61.3), (8.9, 61.3),
    (12.9, 54.4), (16.3, 43.2), (15.5, 40), (16.9, 41.6), (19.7, 40.6), (27.5, 34), (34.1, 27.8), (33.9, 27.2), (34.6, 28.1), (38.9, 27), (50.6, 24.1), (57, 23), (56.1, 23.1), (56.4, 23.2),
    (62.7, 24.3), (76.1, 27.1), (79.5, 28.9), (77.6, 28.5), (78.1, 29.1), (85.2, 34.5), (95.7, 41.6), (97.5, 43.1), (94.9, 42.2), (94.6, 45.1), (99.7, 54.9), (107.9, 62.4), (107.9, 62.5),
    (104.3, 62.1), (102.9, 64.1), (103.2, 70.3), (104.5, 78.4), (107, 83.2), (106.9, 84.4), (105.2, 84.5), (103.6, 85), (102.1, 87.8), (100.1, 92.4), (97.9, 98), (97.8, 101.8),
    (96.9, 103.5), (96.3, 104.3), (95.3, 104.4), (93.1, 105.3), (88.6, 108.6), (82.4, 113.6), (80.5, 117), (79.4, 118.1), (78.6, 118.3), (77.5, 118.4), (74.1, 119.1), (65.7, 120.7),
    (56.7, 122.7), (54.7, 123.1), (56, 123),
]


class Inner:
    p = (0.0, 0.0, 1.0)

    def held(self, n): return True
    def pose(self, n): return self.p, (1.0, 0.0, 0.0, 0.0)
    def tilt_deg(self, q): return 0.0


@pytest.fixture(params=["1", "3"])
def step(request, monkeypatch):
    monkeypatch.setenv("RUA_SWIRL_COUNT", "1"); monkeypatch.setenv("RUA_SWIRL_STROKES", "0"); monkeypatch.setenv("RUA_SWIRL_STEP_MM", request.param)
    importlib.reload(J)
    yield float(request.param)
    monkeypatch.undo(); importlib.reload(J)


def rounds(points):
    i = Inner(); w = J.SwirlWatch(i, "a", False, (0.0, 0.0))
    for x, y in points:
        i.p = (x / 1e3, y / 1e3, 1.0); w.sample()
    return w.readout({})["revolutions"]


def moves(goals, over=2.5, every=2.0):
    """Straight moves between the goals, a swing of `over` mm past each and back."""
    out = []
    for a, b in zip(goals, goals[1:]):
        n = math.dist(a, b); u = ((b[0] - a[0]) / n, (b[1] - a[1]) / n); k = max(2, int(n / every))
        out += [(a[0] + u[0] * n * j / k, a[1] + u[1] * n * j / k) for j in range(1, k + 1)] + [(b[0] + u[0] * over, b[1] + u[1] * over), b]
    return out


def ring(r, n, made):
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(int(round(made * n)) + 1)]


def test_a_wide_circle_as_it_was_driven(step):
    got = rounds(DRIVEN)
    assert got == pytest.approx(1.94, abs=0.03) if step == 3.0 else got == pytest.approx(1.53, abs=0.03)


@pytest.mark.parametrize("r", [6, 8, 12, 17, 30, 50])
@pytest.mark.parametrize("n", [8, 14, 24])
def test_clean_circles_are_read_as_before(step, r, n):
    assert 1.95 <= rounds(moves(ring(r, n, 2.1))) <= 2.1


@pytest.mark.parametrize("r,n", [(17, 8), (50, 14), (12, 12)])
def test_less_than_two_rounds_is_never_two(step, r, n):
    assert rounds(moves(ring(r, n, 1.9))) < 2.0


def test_to_and_fro_is_no_round(step):
    assert rounds(moves([(0, 0), (40, 0)] * 20)) < 0.2 and rounds(moves([(0, 0), (20, 5), (40, 0), (20, 5)] * 10)) < 0.2
    for dirs in (1, 2, 8, 12):
        goals = [(0, 0)]
        for i in range(24):
            a = 2 * math.pi * (i % dirs) / dirs
            goals += [(30 * math.cos(a), 30 * math.sin(a)), (0, 0)]
        assert rounds(moves(goals)) < 0.2
