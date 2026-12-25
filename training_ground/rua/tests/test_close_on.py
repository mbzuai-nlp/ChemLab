"""HOST2_CLOSE_ON (rua/bodies/unitree_g1d_dex3/close_on.py): a closing does not stop before both sides press."""
import inspect

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import close_on as CO
from rua.bodies.unitree_g1d_dex3 import spec as S


class Hand:
    """Thumb and index on one line: a digit's place is its share of the closing (0 open .. 1 end), the thumb comes from -20 mm, the index from +20 mm, both end at 0; a thing (lo, hi) in mm that slides when pushed."""
    dt = 1.0 / 120.0

    def __init__(self, thumb, index, thing, stuck=False):
        self.names = [f"left_hand_{j}_joint" for js in S.FINGERS.values() for j in js]
        self.J = {n: i for i, n in enumerate(self.names)}
        self.lo, self.hi = np.full(len(self.names), -2.0), np.full(len(self.names), 2.0)
        self.q = np.array([{"t": thumb, "i": index, "m": 0.0}[n.split("_")[2][0]] for n in self.names], float)
        self.tgt, self.thing, self.stuck, self.n, self.moved = self.q.copy(), list(thing), stuck, 0, 0.0

    def at(self, f):
        s = float(np.mean([self.q[self.J[f"left_hand_{j}_joint"]] for j in S.FINGERS[f]]))
        return -20.0 + 20.0 * s if f == "thumb" else 20.0 - 20.0 * s

    def _step(self, n=1):
        for _ in range(n):
            self.n += 1
            old = self.q.copy()
            self.q = self.q + np.clip(self.tgt - self.q, -0.02, 0.02)
            lo, hi = self.thing
            push = max(0.0, self.at("thumb") - lo) - max(0.0, hi - self.at("index"))
            if push and (self.stuck or (self.at("thumb") >= lo and self.at("index") <= hi)):
                self.q = old
            elif push:
                self.thing, self.moved = [lo + push, hi + push], self.moved + push

    def _digits_on(self, side):
        lo, hi = self.thing
        return {f: "tube" for f, d in (("thumb", lo - self.at("thumb")), ("index", self.at("index") - hi)) if d <= 0.15}

    _both_sides = staticmethod(lambda shape, on: "tube" if {"thumb", "index"} <= set(on) else None)

    def gripped(self, side):
        return None


GOAL = {f"left_hand_{j}_joint": 1.0 for f in ("thumb", "index", "middle") for j in S.FINGERS[f]}


def pose(h, name):
    return np.array([1e-3 * h.moved, 0.0, 0.0]), np.eye(3)


def test_a_tube_loose_between_two_tips_is_taken():
    h = Hand(0.5, 0.5, (-8.0, 8.0))                          # 2 mm of air on both sides
    r = CO.go(h, "left", "nip", GOAL, {"thumb": "tube", "index": "tube"}, pose)
    assert r["both"] == "tube" and r["why"] == "both" and h.moved < 2.5


def test_the_opposite_at_its_end_the_one_that_touches_goes_on():
    h = Hand(1.0, 0.0, (4.0, 20.0))                          # the thumb at its end, 4 mm of air to the thing; the index touches it
    r = CO.go(h, "left", "nip", GOAL, {"index": "tube"}, pose)
    assert r["both"] == "tube" and 3.0 < -h.moved < 5.0


def test_a_thing_alone_with_one_digit_is_not_shoved_about():
    h = Hand(1.0, 0.0, (4.0, 20.0))
    r = CO.go(h, "left", "nip", GOAL, {"index": "tube"}, lambda s, n: (np.array([5e-3 * s.moved, 0.0, 0.0]), np.eye(3)))      # (it goes five times as far)
    assert r["why"] == "pushed" and r["both"] is None and r["pushed_mm"] <= 17.0


@pytest.mark.parametrize("two", ("2", "3"))
def test_the_closer_bound_of_2(two, monkeypatch):
    """3 mm and 5 deg with HOST2_CLOSE_ON=2; 1 stays at 12 mm and 12 deg."""
    far = lambda s, n: (np.array([5e-3 * s.moved, 0.0, 0.0]), np.eye(3))          # noqa: E731
    out = {}
    for sw in ("1", two):
        monkeypatch.setenv(CO.ENV, sw)
        out[sw] = CO.go(Hand(1.0, 0.0, (4.0, 20.0)), "left", "nip", GOAL, {"index": "tube"}, far)
        assert CO.on()
    assert out["1"]["pushed_mm"] > 12.0 and out[two]["why"] == "pushed" and 3.0 < out[two]["pushed_mm"] <= 6.0
    monkeypatch.setenv(CO.ENV, "1")
    assert CO.bounds() == (0.012, 12.0)


class Neighbour(Hand):
    """The thumb leans on a neighbour as the closing begins (it gives way to the side at once); the index stands on a pipette, which a stand holds.  third: where on its way (mm) the thumb brushes a third thing."""
    NAME, third = "tool_pipette_bench", None

    def _step(self, n=1):
        for _ in range(n):                                      # each digit is stopped by the pipette alone
            self.n += 1
            old = self.q.copy()
            self.q = self.q + np.clip(self.tgt - self.q, -0.02, 0.02)
            for f, over in (("thumb", self.at("thumb") > self.thing[0]), ("index", self.at("index") < self.thing[1])):
                for j in S.FINGERS[f] if over else ():
                    self.q[self.J[f"left_hand_{j}_joint"]] = old[self.J[f"left_hand_{j}_joint"]]

    def _digits_on(self, side):
        on = {f: self.NAME for f in super()._digits_on(side)}
        t = self.at("thumb")
        if "thumb" not in on and (t < -19.6 or self.third and self.third < t < self.third + 1.0):
            on["thumb"] = "tool_pipette200_bench" if t < -19.6 else "vial"
        return on

    def _both_sides(self, shape, on):
        return self.NAME if on.get("thumb") == on.get("index") == self.NAME else None


def leant(name=Neighbour.NAME, third=None):
    h = Neighbour(0.0, 0.5, (-4.0, 10.0))
    h.NAME, h.third = name, third
    return h, {"thumb": "tool_pipette200_bench", "index": name}


def test_the_thumb_that_leant_on_a_neighbour_comes_all_the_way_with_3(monkeypatch):
    """lab 4's bench, 1 ml pipette beside the 200 ul one: with 2 the thumb ended in the air, 150 slow steps from where it had leant."""
    out = {}
    for sw in ("2", "3"):
        monkeypatch.setenv(CO.ENV, sw)
        h, met = leant()
        out[sw] = CO.go(h, "left", "pinch", GOAL, met, pose), h.at("thumb")
    assert out["2"][0]["both"] is None and out["2"][0]["why"] == "end" and out["2"][0]["steps"] == CO.STEPS_MAX and out["2"][1] < -5.0
    assert out["3"][0]["both"] == Neighbour.NAME and out["3"][0]["why"] == "both" and out["3"][0]["steps"] > CO.STEPS_MAX


def test_3_is_2_for_everything_but_a_pipette(monkeypatch):
    out = {}
    for sw in ("2", "3"):
        monkeypatch.setenv(CO.ENV, sw)
        h, met = leant("spatula_1")
        out[sw] = CO.go(h, "left", "pinch", GOAL, met, pose), h.n, h.q.tolist()
    assert out["2"] == out["3"]
    assert CO.whole_way({"index": Neighbour.NAME}) and not CO.whole_way({"thumb": Neighbour.NAME, "index": "vial"}) and not CO.whole_way({"index": "tool_spoon_bench"})


def test_3_watches_all_that_is_touched_also_what_comes_on_the_way(monkeypatch):
    for sw, seen in (("2", {"tool_pipette200_bench"}), ("3", {"tool_pipette200_bench", Neighbour.NAME, "vial"})):
        asked = set()
        monkeypatch.setenv(CO.ENV, sw)
        h, met = leant(third=-12.0)
        CO.go(h, "left", "pinch", GOAL, met, lambda s, n: asked.add(n) or pose(s, n))
        assert asked == seen


def test_a_third_thing_that_is_pushed_ends_it(monkeypatch):
    monkeypatch.setenv(CO.ENV, "3")
    h, met = leant(third=-12.0)
    at = lambda s, n: (np.array([1e-3 * (max(0.0, s.at("thumb") + 12.0) * 5 if n == "vial" else 0.0), 0.0, 0.0]), np.eye(3))          # noqa: E731 - it goes as the thumb goes on, five times as far
    r = CO.go(h, "left", "pinch", GOAL, met, at)
    assert r["why"] == "pushed" and r["both"] is None and 3.0 < r["pushed_mm"] < 5.0 and h.at("thumb") < -11.0


def test_nothing_to_do_when_both_press_or_nothing_was_met():
    h = Hand(0.6, 0.6, (-8.0, 8.0))
    assert CO.go(h, "left", "nip", GOAL, {"thumb": "tube", "index": "tube"}, pose) is None and h.n == 0
    assert CO.go(Hand(1.0, 1.0, (30.0, 40.0)), "left", "nip", GOAL, {}, pose) is None


def test_the_lean_counts_and_a_turn_about_its_own_axis_does_not():
    a = np.radians(20.0)
    spin, lean = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]), np.array([[1.0, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    p = np.zeros(3)
    assert CO._shifted((p, np.eye(3)), (p, spin))[1] == pytest.approx(0.0, abs=1e-6) and CO._shifted((p, np.eye(3)), (p, lean))[1] == pytest.approx(20.0, abs=1e-3)


def test_the_switch(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import session as SM
    monkeypatch.delenv(CO.ENV, raising=False)
    assert not CO.on() and "waits and CO.on()" in inspect.getsource(SM.Session._run_fingers)


class Fixed(Hand):
    """The index stands on a rack (a fixed part: it has a force and no name) half way; the thumb meets a tube there, which rolls off it again at step 200 when `rolls`."""
    AT_TOUCH = True

    def __init__(self, rolls):
        super().__init__(0.0, 0.0, (90.0, 100.0))
        self.g0, self.g1 = S.shape_joint_q("left", "pinch", 0.0), S.shape_joint_q("left", "pinch", 1.0)
        self.q = np.array([self.g0.get(n, 0.0) for n in self.names])
        self.tgt, self.qd, self.shape, self.rolls = self.q.copy(), 0 * self.q, {"left": "open"}, rolls

    def share(self, f):
        r = [(self.q[self.J[n]] - self.g0[n]) / (self.g1[n] - self.g0[n]) for n in self.g1 if f"_{f}_" in n and abs(self.g1[n] - self.g0[n]) > 0.05]
        return float(np.mean(r)) if r else 0.0

    def tube(self):
        return self.n < 200 or not self.rolls

    def _step(self, n=1):
        for _ in range(n):
            self.n += 1
            old = self.q.copy()
            self.q = self.q + np.clip(self.tgt - self.q, -0.03, 0.03)
            for f, stop in (("index", 0.5), ("thumb", 0.6 if self.tube() else 9.0)):
                if self.share(f) > stop:
                    for n_ in self.names:
                        if f"_{f}_" in n_:
                            self.q[self.J[n_]] = old[self.J[n_]]
            self.qd = (self.q - old) / self.dt

    def finger_force(self, side):
        return {"thumb": 3.0 if self.share("thumb") > 0.55 and self.tube() else 0.0, "index": 9.0 if self.share("index") > 0.45 else 0.0, "middle": 0.0}

    def _digits_on(self, side):
        return {"thumb": "tube"} if self.finger_force(side)["thumb"] > 0 else {}

    holding = Hand.gripped

    def opening(self, side):
        return 0.02

    def press_angle(self, side):
        return {}

    def _outcome(self, control, status, steps, **k):
        return dict(control=control, status=status, steps=steps, **{a: b for a, b in k.items() if b is not None})


@pytest.mark.parametrize("rolls", (False, True))
def test_a_digit_that_stands_on_a_fixed_part_is_still_told(rolls, monkeypatch):
    """(its F4): the re-read after the closing knew only things."""
    from rua.bodies.unitree_g1d_dex3 import session as SM
    monkeypatch.setattr(CO, "_pose", lambda s, n: None)
    for v in ("0", "1"):
        monkeypatch.setenv(CO.ENV, v)
        h = Fixed(rolls)
        out = SM.Session._run_fingers(h, "hand", "left", h.g1, close_to_stop=True, shape="pinch")
        assert out["status"] == "stopped" and out["fingers_stopped"]["index"] and not out["fingers_stopped"]["middle"]
        assert out["fingers_stopped"]["thumb"] == (v == "0" or not rolls)            # a thumb the tube rolled off stands on nothing: only the switch's re-read knows
