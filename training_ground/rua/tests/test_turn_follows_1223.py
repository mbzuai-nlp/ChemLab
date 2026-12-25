"""HOST2_TURN_FOLLOWS=1: the hand that screws a cap on goes down with it (rua/host2/turn_follows.py)."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.host2 import turn_follows as TD

CAP = "jar_cap"


class World:
    """a cap over a bottle that stands at z 1.0; the hand's height is what the module asked for; held: the fingers carry the cap along"""

    def __init__(self, count=0.0, lift=0.0, comes=True, lifts_bottle=False):
        self.count, self.lift, self.comes, self.lifts_bottle, self.dz, self.dt = count, lift, comes, lifts_bottle, 0.0, 1.0 / 120.0
        self.on, self.beside, self.cap_rest, self.cap_height, self.drift = False, 0.0, {}, self.read, 0.0

    def hand_pose(self, side):
        return (0.5, 0.0, 1.03 + self.dz + self.drift), None

    def h(self):
        return 0.005 * (1.0 - self.count / 450.0)

    def read(self, cap):
        if self.on or cap != CAP:
            return None
        z = 1.0 + 0.005 + self.lift + (self.dz + self.drift if self.comes else 0.0)
        z = max(z, 1.0 + self.h())
        seat = z - self.h() if self.lifts_bottle else 1.0
        return z, (0.5, 0.0, seat), self.h(), self.beside


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv(TD.ENV, "1")


def run(w, d, steps):
    for _ in range(steps):
        w.dz = d.tick()
    return 1e3 * w.dz


def test_only_a_loose_cap_over_its_bottle_the_closing_way(monkeypatch):
    w = World()
    assert TD.begin(w, "left", CAP, -1.0) is not None
    assert TD.begin(w, "left", CAP, 1.0) is None and TD.begin(w, "left", "handwheel", -1.0) is None and TD.begin(w, "left", CAP, -0.5) is None and TD.begin(types.SimpleNamespace(), "left", CAP, -1.0) is None
    for k, v in (("on", True), ("beside", 0.03), ("lift", 0.012)):
        assert TD.begin(World(**{k: v}) if k == "lift" else _with(k, v), "left", CAP, -1.0) is None, k
    monkeypatch.setenv(TD.ENV, "0")
    assert TD.begin(w, "left", CAP, -1.0) is None


def _with(k, v):
    w = World()
    setattr(w, k, v)
    return w


def test_what_the_closing_fingers_lifted_is_given_back():
    w = World(lift=0.0038)
    d = TD.begin(w, "left", CAP, -1.0)
    assert run(w, d, TD.EVERY * TD.WAIT) == 0.0                                                         # the fingers press up first
    assert run(w, d, 60) == pytest.approx(-3.8, abs=0.35) and d.sits
    assert w.read(CAP)[0] == pytest.approx(1.005, abs=4e-4)


def test_a_cap_that_goes_up_as_the_stroke_begins_is_brought_down_again():
    """lab 1, 12-23 17:01: the cap went up 2.5 mm as the hand began to turn; that was taken for sliding fingers, the hand stayed, three strokes of 120 deg counted 4 to 12 (cap 7.5 to 8.4 mm over its seat)"""
    w = World(lift=0.0005)
    d = TD.begin(w, "left", CAP, -1.0)
    w.drift = -0.002
    run(w, d, TD.EVERY * TD.WAIT)
    w.drift, w.lift = 0.0, 0.003
    assert run(w, d, 90) == pytest.approx(-3.0, abs=0.35) and w.read(CAP)[0] == pytest.approx(1.005, abs=4e-4)


def test_it_goes_down_with_the_thread_and_the_bottle_stays_on_the_bench():
    w = World(lifts_bottle=True)
    d = TD.begin(w, "left", CAP, -1.0)
    run(w, d, 60)
    for _ in range(100):                                                                                  # 124 deg in a grip of 4 s
        w.count += 1.24
        run(w, d, 5)
    assert 1e3 * w.dz == pytest.approx(-5.0 * 124 / 450, abs=0.4) and w.read(CAP)[1][2] == pytest.approx(1.0, abs=4e-4)
    w.lift = 0.001                                                                                        # the hand opens: the cap sinks to its thread, the bottle to the bench
    w.lifts_bottle = False
    assert 1e3 * d.between() == pytest.approx(-5.0 * 124 / 450, abs=0.01) and d.z0 is None and not d.sits


def test_fingers_that_slide_go_no_lower():
    w = World(lift=0.004, comes=False)
    d = TD.begin(w, "left", CAP, -1.0)
    assert run(w, d, 600) == pytest.approx(-1e3 * TD.SLID_M, abs=0.01) and d.sits


class Hangs(World):
    """the closing fingers push cap and bottle up together (jump): the bottle hangs in the hand"""
    jump = 0.0

    def read(self, cap):
        z = max(1.0 + 0.005 + self.dz + self.jump, 1.0 + self.h())
        return z, (0.5, 0.0, max(1.0, z - self.h())), self.h(), 0.0


@pytest.mark.parametrize("sets", ["0", "1"])
def test_a_bottle_that_hangs_in_the_hand_is_set_down(monkeypatch, sets):
    """12-23, lab 1: the hand was 3 mm down with the thread, cap and bottle went up 1.6 mm: taken for sliding fingers, the hand stayed, the bottle turned along 131 deg"""
    monkeypatch.setenv(TD.ENV_DOWN, sets)
    w = Hangs()
    d = TD.begin(w, "left", CAP, -1.0)
    run(w, d, 60)
    for _ in range(270):
        w.count += 1.0
        run(w, d, 2)
    w.jump = 0.0027
    run(w, d, 120)
    up = 1e3 * (w.read(CAP)[1][2] - 1.0)
    assert up < 1e3 * TD.HANGS_M if sets == "1" else up > 2.5


def test_setting_down_ends_at_the_bench_and_sliding_fingers_still_stop(monkeypatch):
    monkeypatch.setenv(TD.ENV_DOWN, "1")
    w = World(lift=0.004, comes=False)                                                                    # the bottle stands, the fingers slide down the cap
    assert run(w, TD.begin(w, "left", CAP, -1.0), 600) == pytest.approx(-1e3 * TD.SLID_M, abs=0.01)
    w = Hangs()
    d = TD.begin(w, "left", CAP, -1.0)                                                                    # (seen standing first: that is where it rests)
    w.jump = 0.0027
    assert run(w, d, 600) == pytest.approx(-2.7, abs=0.65)                    # no further than it hung


def test_an_arm_that_drifts_up_with_cap_and_bottle_is_brought_down():
    w = World(lifts_bottle=True)
    d = TD.begin(w, "left", CAP, -1.0)
    run(w, d, 60)
    w.drift = 0.002                                                                                       # seen by hand: 2 mm over a stroke, the bottle hanging from the cap
    assert run(w, d, 60) == pytest.approx(-2.0, abs=0.4) and w.read(CAP)[1][2] == pytest.approx(1.0, abs=4e-4)


def test_a_cap_that_jams_is_not_pressed():
    w = World(lift=0.004, comes=False)
    d, up = TD.begin(w, "left", CAP, -1.0), []
    for i in range(600):
        up.append(2.0 + max(0.0, -8e3 * w.dz))                                                            # 8 N a mm once it sits
        w.dz = d.tick(lambda: up[-1])
    assert -0.80 < 1e3 * w.dz < -0.5 and max(up) - 2.0 < 7.0


def test_the_arc_goes_round_the_cap_as_it_lies_in_the_grip():
    arc = RG._Arc.__new__(RG._Arc)
    arc.axis, arc.c, arc.p0, arc.R0 = np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0, 1.0]), np.array([0.55, 0.0, 1.03]), np.eye(3)
    at, cap = math.radians(70.0), np.array([0.508, 0.004, 1.02])
    arc.dz = -0.002
    p, R = arc.pose(at)
    arc.about(at, cap)
    q, R2 = arc.pose(at)
    assert arc.moved and np.allclose(p, q) and np.allclose(R, R2)                                         # the hand stays where it is
    h = lambda a: arc.pose(a)[1].T @ (cap - arc.pose(a)[0])                                               # the cap in the hand's own frame
    assert np.allclose(h(at), h(at - 2.0)) and np.allclose(h(at), h(0.0))                                 # and carries the cap round its own axis: it stays over its bottle
    arc.moved = False
    arc.about(at, cap)
    assert not arc.moved


def test_the_moved_arc_ends_where_the_arm_does():
    arc = RG._Arc.__new__(RG._Arc)
    arc.axis, arc.c, arc.p0, arc.R0 = np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0, 1.0]), np.array([0.55, 0.0, 1.03]), np.eye(3)
    arc.joints, arc.ses = ["j"], types.SimpleNamespace(tgt=[0.9], J={"j": 0})
    end = [-0.7]
    arc.solve = lambda x, ang, pull=True: (np.array([ang]), ang > end[0])
    A = np.linspace(-1.0, 1.0, 21)
    a, q, lo, hi = arc.round_cap(A, A[:, None], 0.9, -1.0, 1.0, [0.51, 0.0, 1.0])
    assert arc.moved and lo == pytest.approx(-0.6) and hi == pytest.approx(1.0) and a[0] == pytest.approx(lo) and np.allclose(q[:, 0], a) and (np.diff(a) > 0).all()
    was, end[0] = (arc.c.copy(), arc.p0.copy()), 0.2                                                      # the arm would reach half of it: the arc stays as it was
    b = arc.round_cap(a, q, 0.9, lo, hi, [0.53, 0.0, 1.0])
    assert b[0] is a and b[2:] == (lo, hi) and np.allclose(arc.c, was[0]) and np.allclose(arc.p0, was[1])
    assert arc.round_cap(a, q, 0.9, lo, hi, arc.c + [0, 0, 0.02])[0] is a


def test_the_arc_goes_down_as_a_whole():
    arc = RG._Arc.__new__(RG._Arc)
    arc.axis, arc.c, arc.p0, arc.R0 = np.array([0.0, 0.0, 1.0]), np.array([0.5, 0.0, 1.0]), np.array([0.55, 0.0, 1.03]), np.eye(3)
    p, R = arc.pose(math.radians(-90.0))
    assert np.allclose(p, [0.5, -0.05, 1.03])
    arc.dz = -0.003
    q, R2 = arc.pose(math.radians(-90.0))
    assert np.allclose(q, [0.5, -0.05, 1.027]) and np.allclose(R, R2)


def test_installed_from_the_rule_s_own_numbers(monkeypatch):
    import torch
    n = lambda *v: torch.tensor([list(v)])
    sem = types.SimpleNamespace(cfg=types.SimpleNamespace(cap=CAP, screw_rad=math.radians(450.0), thread_start_m=0.005), on=torch.tensor([False]), twist=torch.tensor([-math.radians(225.0)]),
                                seat_pose_w=lambda: (n(1.0, 2.0, 0.9), n(0.0, 0.0, 0.0, 1.0)), _cap=types.SimpleNamespace(data=types.SimpleNamespace(root_link_pos_w=n(1.003, 2.0, 0.904))))
    bs = types.SimpleNamespace()
    TD.install(bs, [sem], 0)
    z, seat, h, beside = bs.cap_height(CAP)
    assert z == pytest.approx(0.904) and seat == pytest.approx((1.0, 2.0, 0.9)) and h == pytest.approx(0.0025) and beside == pytest.approx(0.003, abs=1e-5) and bs.cap_height("other_cap") is None
    sem.on = torch.tensor([True])
    assert bs.cap_height(CAP) is None
    TD.uninstall(bs)
    assert not hasattr(bs, "cap_height") and not hasattr(bs, "cap_rest")
