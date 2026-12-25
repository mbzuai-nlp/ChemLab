"""HOST2_BESIDE_ROOM (rua/skills/_beside_room.py): of the holds beside the middle of a thing nearly as wide as the hand's opening the text names the one with the most air there and on
the straight way to it, and says how much.  At 0 the first hold that stands clear, as before (test_pick_beside_1223)."""
import re

import numpy as np

from rua.host2 import hand_words as HW
from rua.skills import _beside_room as BR
from rua.tests import test_pick_beside_1223 as PB

C, P = PB.C, PB.P


class Roomy(PB.Body):
    """air(hand, shape, open mm, yaw, grip point) in m"""

    def __init__(self, air, sure=lambda h, k: True):
        super().__init__(lambda *a: True, sure)
        self.air, self.asked = air, 0

    def hand_room(self, bs, h, k, open_m, R, grip, xyz, pics=None):
        assert pics is not None and np.allclose(grip, C.of_hand(P[k], h))
        self.asked += len(xyz)
        yaw = float(np.degrees(np.arctan2(*(np.asarray(R, float) @ [1.0, 0.0, 0.0])[[1, 0]])))
        return np.array([self.air(h, k, 1e3 * open_m, yaw, x) for x in np.asarray(xyz, float)])


def line(monkeypatch, air, on, sure=lambda h, k: True):
    monkeypatch.setenv("HOST2_BESIDE_ROOM", on)
    monkeypatch.setattr(PB, "Body", lambda room, sure_: Roomy(air, sure))
    return PB.line(monkeypatch, lambda *a: True, lambda h, k: True)


def test_the_hold_with_the_most_air_on_its_way_is_named(monkeypatch):
    # most air at yaw 65; the hold at yaw 75 is as clear itself but 2 mm inside something 60 mm before it
    def air(h, k, mm, yaw, x):
        if h != "right" or k != "power" or abs(mm - 105) > 0.5:
            return -0.01
        return 0.005 if abs(yaw - 65) < 1 else (-0.002 if x[1] < 0.34 else 0.006)

    s, ad = line(monkeypatch, air, "1")
    assert "right hand, yaw_deg 65, pitch_deg 0, roll_deg 90, power open 105 to 105 mm, grip point at [0.6" in s and "5 mm of air round the hand there, and as much all along the straight line to it from [" in s
    _h, _k, p, tried = next(t for t in ad.tried if t[0] == "right")
    assert tried == {"power": (105,)}
    g, f = (np.array([float(c) for c in m.split(",")]) for m in re.search(r"yaw_deg 65.*?grip point at \[(.*?)\]: 5 mm.*?from \[(.*?)\]", s).groups())
    assert np.abs(g - p).max() < 0.0011 and np.abs(f - g - [0.0, -BR.WAY_M, 0.0]).max() < 0.0011          # the point asked of move()'s check is the point named; the way begins on the hand's own side
    assert "left hand, yaw_deg -75" in s                                                          # that hand has no such hold: the old look answers for it


def test_the_left_hand_comes_from_the_left(monkeypatch):
    s, ad = line(monkeypatch, lambda h, k, mm, yaw, x: 0.004 if h == "left" and k == "power" else -0.01, "1")
    h, _k, p, _t = ad.tried[0]
    f = [float(c) for c in re.search(r"left hand, yaw_deg .*?from \[(.*?)\] with the hand open and turned so", s).group(1).split(",")]
    assert h == "left" and np.abs(np.array(f) - np.asarray(p) - [0.0, BR.WAY_M, 0.0]).max() < 0.0011


def test_too_little_air_or_a_hold_the_check_refuses_leaves_the_old_words(monkeypatch):
    old, _ad = line(monkeypatch, lambda *a: 0.01, "0")
    s, ad = line(monkeypatch, lambda *a: BR.ROOM_M - 1e-4, "1")
    assert s == old and "mm of air" not in s and ad.asked
    s, _ad = line(monkeypatch, lambda *a: 0.01, "1", sure=lambda h, k: False)
    assert s.endswith("Beside its middle, open a little more than its 91 mm: not either.")


def test_a_body_that_does_not_say_is_as_before(monkeypatch):
    old, _ad = line(monkeypatch, lambda *a: 0.01, "0")
    monkeypatch.setattr(Roomy, "hand_room", lambda self, *a, **k: None)
    s, _ad = line(monkeypatch, lambda *a: 0.01, "1")
    assert s == old


def test_the_ways_are_from_each_hands_own_side():
    assert HW.rot_ypr(65, 0, 90) is not None and BR.TURNS[0] == 75 and min(BR.TO_PALM_M) > 0
