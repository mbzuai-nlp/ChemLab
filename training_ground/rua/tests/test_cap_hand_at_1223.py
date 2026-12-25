"""HOST2_CAP_HAND_AT: the target line of a recap names the xyz of the hand that holds the loose cap at which the cap stands on the thread start."""
import math
import types

import pytest

from rua.skills import _facts as F
from rua.skills import _now as NW

Z = 0.9          # the action frame's origin in the world of the fake


def sess(xyz, quat=(0.0, 0.0, 0.0, 1.0)):
    ad = types.SimpleNamespace(observe=lambda _b: {"hands": {"right": {"quat_xyzw": list(quat), "xyz": list(xyz)}}})
    return types.SimpleNamespace(ad=ad, bs=None)


@pytest.fixture(autouse=True)
def frames(monkeypatch):
    monkeypatch.setattr(F, "at", lambda _s, p: [float(p[0]), float(p[1]), float(p[2]) - Z])
    monkeypatch.setattr(F, "model_xyz", lambda s, h: s.ad.observe(None)["hands"][h]["xyz"])


CFG = types.SimpleNamespace(thread_start_m=0.005)


def test_the_hand_goes_as_far_as_the_cap_has_to_go():
    c = {"p": [0.50, -0.10, Z + 0.945], "axis": [0.0, 0.0, 1.0]}
    at, ypr = NW.cap_hand_at(sess([0.497, -0.107, 0.976]), "right", c, [0, 0, 1], [0.503, -0.048, Z + 1.012], CFG)
    assert ypr is None and at == pytest.approx([0.500, -0.055, 0.976 + 1.012 - 0.945 + 0.005], abs=1e-3)


def test_a_leaning_cap_comes_with_the_turn_that_sets_it_upright():
    t = math.radians(30.0)
    p, up = [0.50, 0.0, 1.00], 0.030                                                   # the hand's point 30 mm up the cap's own axis, the cap leaned forward by 30 deg
    ax = [math.sin(t), 0.0, math.cos(t)]
    c = {"p": [p[0], p[1], Z + p[2]], "axis": ax}
    q = (0.0, math.sin(t / 2), 0.0, math.cos(t / 2))
    at, ypr = NW.cap_hand_at(sess([p[i] + up * ax[i] for i in range(3)], q), "right", c, [0, 0, 1], [0.60, 0.05, Z + 0.98], CFG)
    assert ypr == [0, 0, 0] and at == pytest.approx([0.60, 0.05, 0.98 + 0.005 + up], abs=2e-3)


def test_no_place_for_a_cap_lying_over_or_a_leaning_container():
    c = {"p": [0.5, 0.0, 1.0], "axis": [0.0, 0.0, -1.0]}
    assert NW.cap_hand_at(sess([0.5, 0, 1.0]), "right", c, [0, 0, 1], [0.5, 0, 1.0], CFG) is None
    t = math.radians(75.0)
    assert NW.cap_hand_at(sess([0.5, 0, 1.0]), "right", dict(c, axis=[math.sin(t), 0, math.cos(t)]), [0, 0, 1], [0.5, 0, 1.0], CFG) is None
    t = math.radians(30.0)
    assert NW.cap_hand_at(sess([0.5, 0, 1.0]), "right", dict(c, axis=[0, 0, 1.0]), [math.sin(t), 0, math.cos(t)], [0.5, 0, 1.0], CFG) is None


D = {"name": "v", "on": False, "turned": 0.0, "asked": 450.0, "closing": True, "at": [0.497, -0.107, 0.950], "hand": "right", "hands": [], "seat_mm": 84.0, "to_seat": [-0.003, 0.052, 0.067], "tilt": 0.0,
     "seated": False, "of": {"tilt": 0.0, "side_mm": 0.0, "up_mm": 0.0, "on": "at hood_pad:P1"}}


def test_the_line_with_and_without_it():
    old = NW._t_cap(dict(D))
    s = NW._t_cap(dict(D, hand_at=[0.494, -0.055, 1.032], hand_ypr=None))
    assert "; it stands on the thread start with the right hand at [0.494, -0.055, 1.032], turned as now; the container: stands upright" in s
    assert s.replace("; it stands on the thread start with the right hand at [0.494, -0.055, 1.032], turned as now", "") == old and "thread start" not in old
    assert "it stands on the thread start, upright, with the right hand at [0.494, -0.055, 1.032], ypr [0, 15, 0]" in NW._t_cap(dict(D, hand_at=[0.494, -0.055, 1.032], hand_ypr=[0, 15, 0]))
    assert "thread start" not in NW._t_cap(dict(D, hand_at=None, hand_ypr=None)) and "thread start with" not in NW._t_cap(dict(D, hand=None, hand_at=[0.494, -0.055, 1.032]))


def test_off_unless_asked_for():
    import os
    assert NW.CAP_HAND_AT == (os.environ.get("HOST2_CAP_HAND_AT", "0") == "1")
