"""HOST2_CAP_OTHER_HAND (host2/cap_other_hand.py, bodies/unitree_g1d_dex3/regrip.py): the open hand goes over the cap as it stands; the parts that need no simulator."""
import math
import types

import numpy as np
import pytest

from rua.host2 import cap_other_hand as O

UP = np.array([0.0, 0.0, 1.0])
CAP = np.array([0.34, -0.06, 1.18])


def _hand(reach=(-60, 60)):
    """a hand that takes the arc's pose, short of it by `lack` at first"""
    arc = types.SimpleNamespace(axis=UP, p0=CAP + [0.1, 0.02, 0.05], c=CAP.copy(), moved=False)
    st = {"p": None}
    arc.pose = lambda a: arc.c + O._rot(UP, a) @ (arc.p0 - arc.c)
    arc.table = lambda A, Q, at, lo, hi: (A, Q, max(lo, math.radians(reach[0])), min(hi, math.radians(reach[1])))
    return arc, st, types.SimpleNamespace(dt=1 / 120, hand_pose=lambda side: (st["p"], None))


def test_over_the_cap_as_it_stands():
    arc, st, ses = _hand()
    at, lack = math.radians(-40), np.array([0.0012, 0.0, -0.0010])
    begin = (arc.p0.copy(), arc.c.copy(), CAP.copy(), CAP + [0.002, -0.0015, 0.003])                       # the first grip: 2.5 mm beside the cap's middle, 3 mm above it
    st["p"] = arc.pose(at)
    now = CAP + [0.004, -0.003, -0.002]                                                                      # the cap stands 5 mm aside
    A = np.radians([-60, 0, 60])

    def go(n, table):
        st["p"] = arc.pose(at) + lack                                                                        # (the arm's own error)
        return n
    r = O.over(ses, "right", arc, begin, at, now, (A, A, A[0], A[-1]), go)
    hand = begin[0] - begin[3]                                                                               # hand less the middle between the tips
    tips = st["p"] - O._rot(UP, at) @ hand
    assert r is not None and r[0] > 0 and np.linalg.norm(tips - now - [0.0, 0.0, 0.003]) < O.PLACE_M         # over its middle, as high above it as at first
    assert np.linalg.norm(arc.c - now) < 0.003 and arc.moved


def test_nothing_is_changed_when_the_cap_is_lost_or_out_of_reach():
    for reach, now in (((-60, 60), CAP + [0.03, 0, 0]), ((-10, 10), CAP + [0.004, 0, 0])):
        arc, st, ses = _hand(reach)
        p0, begin = arc.p0.copy(), (arc.p0.copy(), arc.c.copy(), CAP.copy(), CAP.copy())
        st["p"] = arc.pose(0.0)
        A = np.radians([-60, 0, 60])
        assert O.over(ses, "right", arc, begin, 0.0, now, (A, A, A[0], A[-1]), lambda n, t: 1 / 0) is None
        assert np.array_equal(arc.p0, p0) and np.array_equal(arc.c, CAP) and not arc.moved


@pytest.mark.parametrize("his,cut", [((0.0, 1.0, 0.0), (-42, 42)), ((math.cos(math.radians(100)), math.sin(math.radians(100)), 0.0), (-32, 52)), ((1.0, 0.0, 0.0), (-60, 60))])
def test_the_two_hands_tips_stay_across_each_other(his, cut):
    """his tips along y, mine along x: 42 deg each way leave 48 between; the same way from the start: as it was (nothing better in this arc's middle)"""
    pads = {("right", "thumb"): np.array([1.0, 0.0, 0.2]) * 0.006, ("right", "index"): -np.array([1.0, 0.0, 0.0]) * 0.006, ("left", "thumb"): np.array(his) * 0.006, ("left", "index"): -np.array(his) * 0.006}
    ses = types.SimpleNamespace(_faced=lambda s: (None, ("index",)), _pad=lambda s, f, t: pads[(s, f)])
    lo, hi = O.across(ses, "right", types.SimpleNamespace(axis=UP), math.radians(-60), math.radians(60))
    assert abs(math.degrees(lo) - cut[0]) <= 1.01 and abs(math.degrees(hi) - cut[1]) <= 1.01


def test_how_far_beside():
    arc = types.SimpleNamespace(axis=UP)
    assert O.beside(arc, (None, None, CAP, CAP + [0.003, 0.004, 0.009])) == pytest.approx(0.005)
