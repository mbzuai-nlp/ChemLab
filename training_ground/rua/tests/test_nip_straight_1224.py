"""HOST2_NIP_STRAIGHT: the last push of a nip goes from tip to tip (bodies/unitree_g1d_dex3/straight.py).  No simulator."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import kin, spec as S, straight as ST


class Hand:
    def __init__(self, side, width=0.0112):
        self.K, self.names = kin.Kin(), [f"{s}_hand_{j}_joint" for s in ("left", "right") for j in S.FINGER_ORDER]
        self.J = {n: i for i, n in enumerate(self.names)}
        self.q = np.zeros(len(self.names)); self.lo, self.hi = np.full(len(self.names), -3.0), np.full(len(self.names), 3.0)
        for n, v in S.shape_joint_q(side, "nip", S.aperture_to_t("nip", width)).items():
            self.q[self.J[n]] = v
        self.tgt = self.q.copy()

        self.obj_mass, self.on, self.N, self.steps = {"vial": 0.00196, "vial_cap": 0.00024, "jar": 0.2, "jar_cap": 0.01}, "vial", iter(()), 0

    def _digits_on(self, side):
        return {"thumb": self.on, "index": self.on}

    def _step(self, n=1):
        self.steps += n

    def finger_force(self, side):
        a = next(self.N, 3.0)
        return {"thumb": a, "index": 3.0, "middle": 0.0}

    def qdict(self):
        return {n: float(self.q[i]) for n, i in self.J.items()}


@pytest.mark.parametrize("side", ["left", "right"])
def test_straight(side, monkeypatch):
    h = Hand(side)
    goal = S.shape_joint_q(side, "nip", 1.0)
    old = {n: float(np.copysign(0.07, goal[n] - h.q[h.J[n]])) for js in ST.JOINTS.values() for n in (f"{side}_hand_{j}_joint" for j in js)}
    was, now = ST.ratio(h, side, old, S), ST.ratio(h, side, ST.leads(h, side, 0.07, S), S)
    assert min(was.values()) > 0.75                      # beyond what the pads hold: they slid along the thing
    assert max(now.values()) < 0.02
    monkeypatch.setenv(ST.ENV, "0")
    assert not ST.press(h, side, "nip", 0.07, ("thumb", "index"), S) and np.array_equal(h.tgt, h.q)
    monkeypatch.setenv(ST.ENV, "1")
    assert not ST.press(h, side, "power", 0.07, ("thumb", "index"), S) and not ST.press(h, side, "nip", 0.07, ("thumb",), S) and np.array_equal(h.tgt, h.q)
    assert ST.press(h, side, "nip", 0.07, ("thumb", "index", "middle"), S)
    moved = {n for n, i in h.J.items() if h.tgt[i] != h.q[i]}
    assert moved == set(old) and max(abs(h.tgt - h.q)) < 0.07          # no joint goes further than the old lead


def test_near_joints_still_close():
    for side in ("left", "right"):
        h = Hand(side); goal = S.shape_joint_q(side, "nip", 1.0); d = ST.leads(h, side, 0.07, S)
        for j in ("thumb_1", "index_0"):
            n = f"{side}_hand_{j}_joint"
            assert d[n] * (goal[n] - h.q[h.J[n]]) > 0


def test_only_on_the_very_light_ones(monkeypatch):
    h = Hand("right")
    for thing, one, two in (("vial", True, True), ("vial_cap", True, True), ("jar", False, True), ("jar_cap", False, True), ("beaker", False, True)):
        h.on = thing
        for v, want in (("0", False), ("1", one), ("2", two)):
            monkeypatch.setenv(ST.ENV, v)
            assert ST.press(h, "right", "nip", 0.07, ("thumb", "index"), S) is want


def test_the_reading_waits_until_both_press():
    h = Hand("right"); h.N = iter([0.0, 9.0, 0.0, 10.0] * 6)                       # it rattles for 24 steps
    assert ST.settle(h, "right", "nip", 0.07, S) == 23 + ST.SETTLE_ROW and np.array_equal(h.tgt, h.q)      # nothing pressed again
    h = Hand("right"); h.N = iter([0.0] * (ST.SETTLE_STEPS + 2))
    assert ST.settle(h, "right", "nip", 0.07, S) == ST.SETTLE_STEPS + 2 + ST.SETTLE_ROW and not np.array_equal(h.tgt, h.q)      # pressed again once
    h = Hand("right"); h.N = iter([0.0] * 1000)
    assert ST.settle(h, "right", "nip", 0.07, S) == (ST.SETTLE_AGAIN + 1) * ST.SETTLE_STEPS


def test_not_on_a_loose_cap(monkeypatch):
    h = Hand("right"); h.on = "vial_cap"; monkeypatch.setenv(ST.ENV, "1")
    h.cap_on_thread = lambda c: False
    assert not ST.press(h, "right", "nip", 0.07, ("thumb", "index"), S)
    h.cap_on_thread = lambda c: True
    assert ST.press(h, "right", "nip", 0.07, ("thumb", "index"), S)
