"""Screwing a cap on: turning to and fro with the grip closed counts once; a new grip counts on; unscrewing is untouched."""
import math

import numpy as np

from rua.host2 import session as SES


class Lab:
    """The count of Matterix caps.ScrewCap.step for one cap (its lines for dyaw, on and off), fed by a CapHand."""

    def __init__(self, on):
        self.on, self.twist, self.ch = [on], [0.0], None
        self.last_yaw, self.last_held = 0.0, False

    def step(self):
        held = self.ch.closed
        x = self.ch.E @ np.array([1.0, 0.0, 0.0])
        yaw = math.atan2(x[1], x[0])
        d = (yaw - self.last_yaw + math.pi) % (2 * math.pi) - math.pi if held and self.last_held else 0.0
        self.last_yaw, self.last_held = yaw, held
        self.twist[0] = max(self.twist[0] + d, 0.0) if self.on[0] else min(self.twist[0] + min(d, 0.0), 0.0)


def rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def run(strokes, on=False, net=True, monkeypatch=None):
    """strokes: (degrees the hand turns, grip closed?) -> the lab's count in degrees."""
    S = {"a": 0.0, "shut": False, "n": 0}

    class Ad:
        physics_dt = 1.0 / 120.0

        def hands(self, bs):
            return ["right"]

        def grasp_w(self, bs, h):
            return np.zeros(3)

        def grasp_pose_w(self, bs, h):
            return np.zeros(3), rz(S["a"]), None

        def turn_angle(self, bs, h, k, R_last):
            D = rz(S["a"]) @ R_last.T
            return math.atan2(D[1, 0], D[0, 0])

        def gripped(self, bs, h):
            return "cap" if S["shut"] else None

    monkeypatch.setattr(SES.CapHand, "NET_TURN", net)
    monkeypatch.setattr(SES.CapHand, "TRUE_TURN", False)      # with it NET_TURN does nothing
    monkeypatch.setattr(SES.CapHand, "HAND_MEMO", False)
    lab = Lab(on)
    ch = lab.ch = SES.CapHand(Ad(), object(), "cap", 0.0, lambda: (np.zeros(3), np.eye(3)), lambda: (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
                              lambda: S["n"], 1.0 / 120.0)
    ch._engaged = lambda: not lab.on[0] and lab.twist[0] < 0.0
    for deg, shut in strokes:
        S["shut"] = shut
        for i in range(60):
            S["n"] += 1
            S["a"] += math.radians(deg) / 59 if i else 0.0           # the first step of a stroke only opens or closes the hand
            ch.update()
            lab.step()
    return math.degrees(lab.twist[0])


def test_to_and_fro_in_one_grip_counts_once(monkeypatch):
    s = [(-60, True), (60, True)] * 3
    assert abs(run(s, monkeypatch=monkeypatch) + 60) < 2.5
    assert abs(run(s, net=False, monkeypatch=monkeypatch) + 180) < 2.5            # what it was


def test_beyond_the_furthest_angle_it_counts_on(monkeypatch):
    assert abs(run([(-60, True), (40, True), (-90, True)], monkeypatch=monkeypatch) + 110) < 2.5


def test_a_new_grip_counts_on(monkeypatch):
    s = [(-60, True), (60, False)] * 3
    a = run(s, monkeypatch=monkeypatch)
    assert abs(a + 180) < 4 and abs(a - run(s, net=False, monkeypatch=monkeypatch)) < 1e-6


def test_unscrewing_is_untouched(monkeypatch):
    s = [(80, True), (-30, True), (60, True)]
    a = run(s, on=True, monkeypatch=monkeypatch)
    assert abs(a - 110) < 2.5 and a == run(s, on=True, net=False, monkeypatch=monkeypatch)
