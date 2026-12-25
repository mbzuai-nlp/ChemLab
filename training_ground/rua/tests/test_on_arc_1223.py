"""HOST2_TURN_ON_ARC=1: between two solved places of a turn the hand stays on its arc (rua/bodies/unitree_g1d_dex3/on_arc.py)."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import on_arc as OA

LINKS = (0.30, 0.25, 0.20, 0.10)          # a flat arm with one joint more than place and turn of the hand need
SWING = 0.8                              # rad


def hand(x):
    a = np.cumsum(x)
    return np.array([float(np.dot(LINKS, np.cos(a))), float(np.dot(LINKS, np.sin(a))), 0.0]), float(a[-1])


class Arc:
    """the hand on a circle of 4 cm, turning with it"""
    joints = ["a", "b", "c", "d"]
    side = "left"
    lo, hi = np.full(4, -3.0), np.full(4, 3.0)

    def __init__(self):
        self.q, self.task = {}, types.SimpleNamespace(local=None)
        self.ses = types.SimpleNamespace(_model_pose=lambda q, side, loc: (hand([q[j] for j in self.joints])[0], KM.rot_axis(np.array([0.0, 0.0, 1.0]), hand([q[j] for j in self.joints])[1]), None, None))

    def pose(self, ang):
        return np.array([0.50 + 0.04 * math.cos(ang), 0.10 + 0.04 * math.sin(ang), 0.0]), KM.rot_axis(np.array([0.0, 0.0, 1.0]), ang - 0.4)

    def solve(self, x, ang, pull=True):
        x = np.array(x, float)
        for _ in range(60):
            p, a = hand(x)
            e = np.array([*(self.pose(ang)[0] - p)[:2], math.remainder(ang - 0.4 - a, 2 * math.pi)])
            if np.linalg.norm(e) < 1e-7:
                return x, True
            c = np.cumsum(x)
            J = np.array([[-sum(LINKS[k] * math.sin(c[k]) for k in range(j, 4)) for j in range(4)], [sum(LINKS[k] * math.cos(c[k]) for k in range(j, 4)) for j in range(4)], [1.0] * 4])
            x = x + J.T @ np.linalg.solve(J @ J.T + 1e-9 * np.eye(3), e)
        return x, False


def path(elbow):
    """five places on the arc; from the first to the second the elbow swings by `elbow` rad"""
    arc = Arc()
    th = np.radians([0.0, 4.0, 8.0, 12.0, 16.0])
    x, ok = arc.solve([0.9, -1.2, -0.6, 0.5], th[0])
    assert ok
    P = [x]
    for i, t in enumerate(th[1:]):
        g = P[-1] + (np.array([elbow, -elbow, 0.0, 0.0]) if i == 0 else 0.0)
        y, ok = arc.solve(g, t)
        assert ok
        P.append(y)
    return arc, th, np.array(P)


def beside(arc, th, P, n=20):
    """mm: the furthest that hand comes off the arc on the straight way through the joints"""
    m = 0.0
    for i in range(1, len(th)):
        for u in np.linspace(0, 1, n):
            m = max(m, float(np.linalg.norm(OA.off(arc, (1 - u) * P[i - 1] + u * P[i], (1 - u) * th[i - 1] + u * th[i])[0])))
    return 1e3 * m


def test_a_swinging_elbow_took_the_hand_off_its_arc_and_no_longer_does():
    arc, th, P = path(SWING)
    was = beside(arc, th, P)
    T, X = OA.fill(arc, th, P)
    assert was > 2.0 and beside(arc, T, X) < 0.8
    assert len(T) > len(th) and np.all(np.diff(T) > 0) and T[0] == th[0] and T[-1] == th[-1]
    assert np.allclose(X[0], P[0]) and np.allclose(X[-1], P[-1])
    assert all(any(np.allclose(p, x) for x in X) for p in P)                      # every place that was there still is


def test_an_even_path_stays_as_it_was():
    arc, th, P = path(0.0)
    T, X = OA.fill(arc, th, P)
    assert np.allclose(T, th) and np.allclose(X, P)


def test_the_other_way_round_and_a_begin_that_is_a_little_off():
    arc, th, P = path(SWING)
    P = P.copy()
    P[0] = P[0] + 0.001                                                            # the arm's targets as the stroke begins: 0.7 mm beside the arc
    T, X = OA.fill(arc, th[::-1], P[::-1])
    assert np.all(np.diff(T) < 0) and beside(arc, T, X) < 1.6 and np.allclose(X[-1], P[0])


def test_a_place_that_is_not_found_leaves_the_piece_as_it_was():
    arc, th, P = path(SWING)
    arc.solve = lambda x, ang, pull=True: (x, False)
    T, X = OA.fill(arc, th, P)
    assert np.allclose(T, th) and np.allclose(X, P)


@pytest.mark.parametrize("v, want", [(None, False), ("0", False), ("1", True)])
def test_the_switch(monkeypatch, v, want):
    monkeypatch.delenv(OA.ENV, raising=False)
    if v is not None:
        monkeypatch.setenv(OA.ENV, v)
    assert OA.on() is want
