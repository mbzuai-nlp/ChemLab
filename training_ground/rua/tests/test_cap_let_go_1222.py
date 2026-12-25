"""HOST2_CAP_LET_GO: a cap on the thread start is not taken for let go while the opened hand still presses on it; nothing counts in that time."""
import math

import numpy as np

from rua.host2 import session as SES
from rua.tests.test_cap_net_turn_1222 import Lab, rz


def run(strokes, monkeypatch, let_go=True, mouth=True, grams=15.0, least=0.0):
    """strokes: (degrees the hand turns, 'grip' / 'touch' / 'free').  -> the lab's count in degrees, and per stroke whether the lab takes the cap as held at its end."""
    S, held = {"a": 0.0, "how": "free", "n": 0}, []

    class Ad:
        physics_dt = 1.0 / 120.0
        hands = lambda self, bs: ["right"]
        grasp_w = lambda self, bs, h: np.zeros(3)
        grasp_pose_w = lambda self, bs, h: (np.zeros(3), rz(S["a"]), None)
        gripped = lambda self, bs, h: "cap" if S["how"] == "grip" else None

        def turn_angle(self, bs, h, k, R_last):
            D = rz(S["a"]) @ R_last.T
            return math.atan2(D[1, 0], D[0, 0])

        def part_forces_w(self, bs, h, name):
            f = np.array([3.0, 0.0, 0.0])
            return {"grip": {"thumb": f, "index": -f}, "touch": {"index": -0.1 * f, "thumb": 0.0 * f}, "free": {}}[S["how"]]

    monkeypatch.setattr(SES.CapHand, "HAND_MEMO", False)
    monkeypatch.setattr(SES.CapHand, "AT_CONTACT", True)
    monkeypatch.setattr(SES.CapHand, "LET_GO", let_go)
    monkeypatch.setattr(SES.CapHand, "LET_GO_MIN_G", least)
    lab = Lab(False)
    ch = lab.ch = SES.CapHand(Ad(), object(), "cap", 0.0, lambda: (np.zeros(3), np.eye(3)), lambda: (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
                              lambda: S["n"], 1.0 / 120.0)
    ch._engaged = lambda: lab.twist[0] < 0.0
    ch._at_mouth = lambda: mouth
    ch.mass_g = grams
    for deg, how in strokes:
        S["how"] = how
        for i in range(60):
            S["n"] += 1
            S["a"] += math.radians(deg) / 59 if i else 0.0
            ch.update()
            lab.step()
        held.append((ch.closed, ch.letting))
    return math.degrees(lab.twist[0]), held


def test_held_until_the_hand_is_off_and_nothing_counts_meanwhile(monkeypatch):
    c, held = run([(-60, "grip"), (-30, "touch"), (90, "touch"), (0, "free")], monkeypatch)
    assert held == [(True, False), (True, True), (True, True), (False, False)] and abs(c + 60) < 2.5


def test_the_next_grip_counts_on(monkeypatch):
    c, held = run([(-60, "grip"), (60, "touch"), (-60, "grip"), (60, "free"), (-60, "grip")], monkeypatch)
    assert abs(c + 180) < 4 and held[2] == (True, False)


def test_only_on_the_mouth_and_only_with_the_switch(monkeypatch):
    s = [(-60, "grip"), (60, "touch")]
    assert run(s, monkeypatch, mouth=False)[1][-1] == (False, False)
    assert run(s, monkeypatch, let_go=False)[1][-1] == (False, False)


def test_a_very_light_cap_is_let_go_at_once(monkeypatch):
    s = [(-60, "grip"), (60, "touch"), (-60, "grip")]
    let = lambda **k: [h[1] for h in run(s, monkeypatch, **k)[1]]                      # noqa: E731
    assert let(grams=0.24, least=1.0) == [False, False, False]                         # a 2 ml vial's cap: the lab's own way
    assert let(grams=15.0, least=1.0) == let(grams=0.24) == [False, True, False]       # a GL45 cap waits; 0 = every cap waits
    assert abs(run(s, monkeypatch, grams=0.24, least=1.0)[0] + 120) < 4


def test_a_mass_that_cannot_be_read_counts_as_heavy():
    assert SES._mass_g(object()) == math.inf
