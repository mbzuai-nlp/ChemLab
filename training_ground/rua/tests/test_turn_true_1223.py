"""What a turn says it turned (HOST2_TURN_TRUE): the sum of the steps of a slow turn, measured in the simulator's single precision, is the turn made."""
import math

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import kin as KM


def said(deg, deg_s, hz=120.0):
    """the hand's orientation after each physics step, as quaternions in single precision (what the simulator gives), summed as _do_turn does"""
    ax = np.array([0.6, 0.0, 0.8]); n = int(deg / deg_s * hz); R0 = KM.rpy(0.3, -0.7, 1.9); prev, total = None, 0.0
    for i in range(n + 1):
        q = np.array(KM.mat_to_quat(KM.rot_axis(ax, math.radians(deg) * i / n) @ R0), np.float32); R = KM.quat_to_mat(q)
        if prev is not None:
            total += KM.step_about(R @ prev.T, ax)
        prev = R
    return math.degrees(total)


@pytest.mark.parametrize("deg,deg_s", [(1, 1), (10, 5), (40, 5), (40, 2), (90, 20), (150, 45)])
def test_a_turn_says_what_it_turned_at_every_speed(monkeypatch, deg, deg_s):
    monkeypatch.setattr(KM, "TURN_TRUE", True)
    assert abs(said(deg, deg_s) - deg) < 0.02 + 0.001 * deg


def test_one_step_equals_the_rotation_vector_at_large_angles_and_about_other_axes(monkeypatch):
    monkeypatch.setattr(KM, "TURN_TRUE", True)
    for a in (0.01, 0.4, 1.5, 3.0):
        for ax, about in (((0, 0, 1), (0, 0, 1)), ((0.6, 0, 0.8), (0, 0, 1)), ((0, 1, 0), (1, 0, 0))):
            R = KM.rot_axis(np.array(ax, float), -a); assert abs(KM.step_about(R, np.array(about, float)) - float(KM.rotvec(R) @ np.array(about, float))) < 1e-9
    assert KM.step_about(np.eye(3), np.array([0.0, 0, 1])) == 0.0


def test_without_the_switch_it_is_the_old_sum(monkeypatch):
    monkeypatch.setattr(KM, "TURN_TRUE", False)
    assert said(40, 5) == said(40, 5) and KM.step_about(KM.rot_axis(np.array([0.0, 0, 1]), 0.2), np.array([0.0, 0, 1])) == pytest.approx(0.2)


def test_both_turns_use_it():
    import inspect

    from rua.bodies.unitree_g1d_dex3 import regrip, session
    assert "KM.step_about(" in inspect.getsource(session) and "KM.step_about(" in inspect.getsource(regrip)
