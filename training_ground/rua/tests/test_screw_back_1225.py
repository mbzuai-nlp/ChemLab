"""HOST2_SCREW_UPRIGHT: the shift aside and the way down go no further ahead than the hand follows."""
import types

import numpy as np

from rua.host2 import screw_upright as SU


def arm(off, dz):
    a = types.SimpleNamespace(off=np.array(off, float), dz=dz)
    a.pose = lambda ang: (np.array([0.5, 0.0, 1.0]) + a.off + np.array([0.0, 0.0, a.dz]), np.eye(3))
    return a


def keep(off):
    k = SU.Keep([0.0, 0.0, -1.0], [0.5, 0.0, 0.9], 1 / 120, [0.0, 0.0, 1.0], lambda: [0.0, 0.0, 1.0])
    k.off = np.array(off, float)
    return k


def test_an_arm_that_cannot_follow_is_not_asked_for_more():
    k, a, d = keep([0.012, 0.0, 0.0]), arm([0.012, 0.0, 0.0], -0.010), types.SimpleNamespace(dz=-0.010, base=-0.001)
    a.off = k.as_far_as(a, d, np.array([0.501, 0.0, 0.999]), 0.0)                       # the hand has given 1 mm each way
    assert np.allclose(a.off, [0.001 + SU.BACK_M, 0.0, 0.0]) and abs(a.dz - (-0.001 - SU.BACK_M)) < 1e-9 and a.dz == d.dz
    left = a.pose(0.0)[0] - np.array([0.501, 0.0, 0.999])
    assert float(np.linalg.norm(left)) < 0.004                                          # a stroke arrives (spec.MOVE_POS_TOL_M)


def test_a_hand_that_follows_is_left_alone():
    k, a, d = keep([0.005, 0.003, 0.0]), arm([0.005, 0.003, 0.0], -0.004), types.SimpleNamespace(dz=-0.004, base=0.0)
    was = k.off.copy()
    a.off = k.as_far_as(a, d, np.array([0.504, 0.002, 0.997]), 0.0)
    assert np.allclose(a.off, was) and d.dz == -0.004


def test_without_a_way_down():
    k, a = keep([0.004, 0.0, 0.0]), arm([0.004, 0.0, 0.0], 0.0)
    assert np.allclose(k.as_far_as(a, None, np.array([0.5, 0.0, 1.0]), 0.0), [SU.BACK_M, 0.0, 0.0])


def test_with_5_only_a_vessel_in_the_other_hand(monkeypatch):
    """a bottle that stands free is left as with 0, a vial that a hand holds is turned as with 4."""
    grip = {"left": None}
    ses = types.SimpleNamespace(felt="bottle_1", gripped=lambda h: grip.get(h))
    monkeypatch.setenv(SU.ENV, "4")
    assert SU.free(ses, "bottle_1_cap") and SU.mine(ses, "bottle_1_cap", object())
    monkeypatch.setenv(SU.ENV, "5")
    assert not SU.free(ses, "bottle_1_cap") and not SU.mine(ses, "bottle_1_cap", object())
    grip["left"] = "bottle_1"
    assert SU.free(ses, "bottle_1_cap") and SU.mine(ses, "bottle_1_cap", object()) and all(SU.part(p) for p in ("closing", "stroke", "askew"))


def test_a_moment_without_force_in_the_other_hand_ends_nothing(monkeypatch):
    """the light vials' contacts jump to 0 N for some steps; the question is asked at the call's begin only."""
    monkeypatch.setenv(SU.ENV, "5")
    ses = types.SimpleNamespace(felt="vial_1", gripped=lambda h: None, dt=1 / 120, turn_centre=lambda side, held: [0.5, 0.0, 0.9])
    arc = types.SimpleNamespace(axis=np.array([0.0, 0.0, -1.0]), side="right")
    up = lambda s, name: [0.0, 0.0, 1.0]          # noqa: E731
    assert SU.keep(ses, arc, "vial_1_cap", up) is None                                  # at the begin nobody holds the vial
    assert isinstance(SU.keep(ses, arc, "vial_1_cap", up, [0.5, 0.0, 0.9]), SU.Keep)    # before a later closing of a turn that was this rule's


def test_a_two_ml_vial_in_the_other_hand_has_its_own_rule(monkeypatch):
    """HOST2_CAP_OTHER_HAND keeps such a vial in the other hand; this hand does not give way as well.  A 20 mL vial there stays this rule's"""
    from rua.host2 import light_bodies as LB
    monkeypatch.setenv(SU.ENV, "5")
    monkeypatch.setattr(LB, "small", lambda ses, n: "2ml" in str(n))
    ses = lambda v: types.SimpleNamespace(felt=None, gripped=lambda h: v if h == "left" else None, dt=0.005)          # noqa: E731
    for on, small in (("0", True), ("1", False)):
        monkeypatch.setenv("HOST2_CAP_OTHER_HAND", on)
        assert SU.free(ses("vial_2ml_1"), "vial_2ml_1_cap") is small and SU.mine(ses("vial_2ml_1"), "vial_2ml_1_cap", object()) is small
        assert SU.free(ses("hs_vial_20ml_1"), "hs_vial_20ml_1_cap") and SU.mine(ses("hs_vial_20ml_1"), "hs_vial_20ml_1_cap", object())
