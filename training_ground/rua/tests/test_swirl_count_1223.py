"""swirl's count of turns: the same circle, driven point by point, counts the same however the samples fall; back and forth counts nothing.
The drawn path is what the simulator showed (icp k 148): a straight way to each point, 2.5 mm past it and back, a short stand."""
import importlib.util
import math
import random

import pytest

import rua.skills.swirl.judge as J0


@pytest.fixture(autouse=True)
def on(monkeypatch):
    """the module as a host with RUA_SWIRL_COUNT=1 loads it"""
    monkeypatch.setenv("RUA_SWIRL_COUNT", "1"); global J
    spec = importlib.util.spec_from_file_location("swirl_judge_on", J0.__file__); J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)


class Lab:
    """as much of the scene as the watch reads"""
    def __init__(self): self.p, self.h = (0.0, 0.0, 1.0), True
    def held(self, n): return self.h
    def pose(self, n): return self.p, (1.0, 0.0, 0.0, 0.0)
    def tilt_deg(self, q): return 0.0


def path(points, v=120.0, over=2.5, hz=12.0, phase=0.0):
    rnd, out, t, nxt = random.Random(int(phase * 1e6)), [], 0.0, phase / hz
    for a, b in zip(points, points[1:]):
        L = math.dist(a, b); T = L / v; m = int((T + 0.18) * 480)
        for i in range(m):
            s = i / 480; d = L * s / T if s < T else L + (over * math.sin((s - T) / 0.10 * math.pi) if s - T < 0.10 else 0.0)
            if t + s >= nxt:
                out.append(tuple(1e-3 * (p + (q - p) / L * d + rnd.gauss(0, 0.1)) for p, q in zip(a, b))); nxt += 1 / hz
        t += m / 480
    return out


def turns(points, **k):
    lab = Lab(); w = J.SwirlWatch(lab, "flask", True)
    for x, y in path(points, **k):
        lab.p = (x, y, 1.0); w.sample()
    return w.readout({})


def ring(n, r, made, way=1):
    return [(r * math.cos(way * 2 * math.pi * i / n), r * math.sin(way * 2 * math.pi * i / n)) for i in range(int(round(made * n)) + 1)]


@pytest.mark.parametrize("n,r,way", [(8, 17, 1), (8, 12, 1), (8, 17, -1), (6, 10, 1), (4, 17, 1)])
def test_two_and_a_half_turns_count_whenever_the_samples_fall(n, r, way):
    got = [turns(ring(n, r, 2.5, way), phase=i / 40) for i in range(40)]
    assert all(g["code"] == "OK" for g in got) and all(2.0 <= g["revolutions"] <= 2.6 for g in got), sorted(g["revolutions"] for g in got)


@pytest.mark.parametrize("made", [1.0, 1.5, 1.75])
def test_fewer_turns_than_asked_are_never_read_as_enough(made):
    assert all(turns(ring(8, 17, made), phase=i / 40)["code"] == "NOT_SWIRLED" for i in range(40))


def test_back_and_forth_counts_nothing():
    assert max(turns([(17.0 if i % 2 else -17.0, 0.0) for i in range(33)], phase=i_ / 40)["revolutions"] for i_ in range(40)) < 0.2


def test_strokes_out_and_back_in_eight_or_more_directions_are_no_swirl():
    for n in (8, 10, 12):
        star = [q for i in range(4 * n) for q in ((0.0, 0.0), (17 * math.cos(2 * math.pi * i / n), 17 * math.sin(2 * math.pi * i / n)))]
        assert max(turns(star, phase=i / 40)["revolutions"] for i in range(40)) < 1.0, n


def test_the_way_back_to_the_place_takes_no_turns_away_and_two_halves_are_no_whole():
    there = [(-60.0, 0.0), (17.0, 0.0)] + ring(8, 17, 2.25)[1:] + [(-60.0, 0.0), (-60.0, -20.0), (0.0, -20.0)]
    assert all(turns(there, phase=i / 40)["code"] == "OK" for i in range(40))
    a = ring(8, 17, 1.25); assert all(turns(a + a[-2::-1], phase=i / 40)["code"] == "NOT_SWIRLED" for i in range(40))


def test_a_step_back_in_between_ends_no_swirl():
    """run2, slot 12, ep Le18a6fbe480 verb 33 (the model's own, mm): 0.9 turns, 12.6 mm back and forward again, 1.7 turns"""
    p = [(-13, -128), (-8, -121), (-4, -112), (-3, -103), (-4, -94), (-8, -86), (-13, -78), (-21, -73), (-29, -69), (-38, -68), (-47, -69), (-56, -73), (-44, -69), (-56, -73), (-65, -81), (-71, -91),
         (-73, -103), (-71, -115), (-65, -126), (-56, -134), (-44, -138), (-32, -138), (-21, -134), (-11, -126), (-3, -106), (-5, -91), (-13, -78), (-26, -70), (-41, -68), (-56, -73), (-67, -83), (-73, -97),
         (-72, -112), (-65, -126), (-53, -135), (-38, -138), (-38, -103)]
    assert all(turns(p, phase=i / 40)["code"] == "OK" for i in range(40))


def test_without_the_switch_all_is_as_before(monkeypatch):
    monkeypatch.setenv("RUA_SWIRL_COUNT", "0"); global J
    spec = importlib.util.spec_from_file_location("swirl_judge_off", J0.__file__); J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
    assert J.SwirlWatch.STEP_MIN_MM == 0.3 and min(turns(ring(8, 17, 2.5), phase=i / 40)["revolutions"] for i in range(40)) < 1.0
