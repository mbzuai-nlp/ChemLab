"""Round 5, offline: the held push of a press (rua/bodies/_twohand/forcehold.py - Isaac Lab's operational-space controller in
its contact-force mode behind a small wrapper), and that both body sessions use it for the hold.  No simulator."""
import ast
import inspect
import math
import os

import numpy as np
import pytest

from rua.bodies._twohand import forcehold as F
from rua.bodies.unitree_g1d_dex3 import spec as SG
from rua.bodies.unitree_h2plus import spec as SH

BODIES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bodies")
KEY_AXIS = np.array([0.2137, 0.0, -0.9769]) / np.linalg.norm([0.2137, 0.0, -0.9769])      # the lab balance's door keys (round 4)


def _rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@pytest.mark.parametrize("axis", [[0, 0, 1], [0, 0, -1], [1, 0, 0], [0.2137, 0.0, -0.9769], [0.3, -0.5, 0.2]])
def test_the_task_frame_z_is_the_press_axis(axis):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    q = F.frame_quat_xyzw(axis)
    assert math.isclose(float(np.linalg.norm(q)), 1.0, abs_tol=1e-9)
    assert np.allclose(_rot(q)[:, 2], a, atol=1e-9)


def test_the_commanded_push_follows_the_borrowed_law_along_the_axis_only():
    """With a unit Jacobian the efforts ARE the commanded force: F_des + K (F_des - measured), along the axis and nowhere else."""
    h = F.ForceHold(KEY_AXIS, 5.0, 0.5, 0.5)
    J = np.eye(3)
    for measured, want in ((0.6, 7.2), (5.0, 5.0), (8.0, 3.5), (2.0, 6.5)):
        tau = h.efforts(J, measured * KEY_AXIS)
        assert np.allclose(tau, want * KEY_AXIS, atol=1e-4), (measured, tau)
        assert math.isclose(h.commanded_n, want, abs_tol=1e-9)
    side = np.cross(KEY_AXIS, [0.0, 1.0, 0.0])
    assert np.allclose(h.efforts(J, 5.0 * KEY_AXIS + 30.0 * side), 5.0 * KEY_AXIS, atol=1e-4)      # a sideways load is not fed back


def test_the_command_never_pulls_and_never_exceeds_one_plus_gain_times_the_force():
    h = F.ForceHold([0, 0, -1], 5.0, 0.5)
    J = np.eye(3)
    assert math.isclose(h.measured_cap_n, 15.0)
    for measured in (15.0, 36.0, 161.5):                    # round 4's first-touch and hold readings on the H2 Plus
        tau = h.efforts(J, [0, 0, -measured])
        assert np.allclose(tau, 0.0, atol=1e-5) and h.commanded_n == 0.0


def test_off_the_face_or_without_a_reading_the_command_is_the_force_alone():
    """A reading at or below touch_n (the tip rebounded), one of the wrong sign, and no reading (the hold's first step): F_des, not
    F_des (1 + K) - the tip is not driven back into the face."""
    h = F.ForceHold([0, 0, -1], 5.0, 0.5, 0.5)
    J = np.eye(3)
    for applied in ([0, 0, 0.0], [0, 0, -0.5], [0, 0, +4.0], None):
        assert np.allclose(h.efforts(J, applied), [0, 0, -5.0], atol=1e-4), applied
        assert h.commanded_n == 5.0
    assert np.allclose(h.efforts(J, [0, 0, -0.6]), [0, 0, -7.2], atol=1e-4)      # just touching: the full law


def test_zero_gain_is_the_feed_forward_alone():
    h = F.ForceHold([0, 0, -1], 3.0, 0.0)
    for measured in (0.0, 3.0, 50.0):
        assert np.allclose(h.efforts(np.eye(3), [0, 0, -measured]), [0, 0, -3.0], atol=1e-5)


def test_efforts_are_the_jacobian_transpose_of_the_push():
    """A hinge about y at the origin with the fingertip 0.25 m ahead along x: pushing down with 5 N takes 1.25 N m about +y
    (right-hand rule: +y turns x towards -z); a slide along z takes -5 N."""
    h = F.ForceHold([0, 0, -1], 5.0, 0.5)
    J = np.zeros((3, 2))
    J[:, 0] = np.cross([0, 1, 0], [0.25, 0, 0])             # hinge
    J[:, 1] = [0, 0, 1]                                     # slide
    tau = h.efforts(J, [0, 0, -5.0])
    assert np.allclose(tau, [1.25, -5.0], atol=1e-4)


def test_the_controller_is_isaac_labs_own():
    from isaaclab.controllers.operational_space import OperationalSpaceController

    h = F.ForceHold([0, 0, -1], 5.0, 0.5)
    assert type(h.osc) is OperationalSpaceController
    assert list(h.osc.cfg.target_types) == ["wrench_abs"] and list(h.osc.cfg.motion_control_axes_task) == [0] * 6
    assert list(h.osc.cfg.contact_wrench_control_axes_task) == [0, 0, 1, 0, 0, 0]


@pytest.mark.parametrize("body, fn", [("unitree_h2plus", "_c_press"), ("unitree_g1d_dex3", "_do_press")])
def test_both_sessions_hold_by_force_with_the_targets_at_the_measured_joints(body, fn):
    src = open(os.path.join(BODIES, body, "session.py")).read()
    tree = ast.parse(src)
    f = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn)
    text = ast.get_source_segment(src, f)
    assert "ForceHold(axis, a[\"force_n\"], S.PRESS_HOLD_GAIN, S.PRESS_TOUCH_N" in text
    assert ".efforts(" in text and "tau_ff" in text
    assert "from .._twohand.forcehold import ForceHold" in src


def test_the_gain_is_a_spec_constant_below_one():
    for S in (SG, SH):
        assert 0.0 < S.PRESS_HOLD_GAIN < 1.0                # below 1 the loop on a rigid face settles (error x -K per step)
    assert "PRESS_HOLD_GAIN" in inspect.getsource(SG) and "PRESS_HOLD_GAIN" in inspect.getsource(SH)


def test_the_integral_part_takes_out_a_constant_load():
    """A contact that reads the command plus a constant 2.4 N (the G1-D on a balance key): proportional only, the held push stays
    1.6 N over force_n; with the integral part it comes to force_n.  The desired force never leaves 0 .. 2 force_n, and a missing
    reading or one at or below touch_n leaves it where it is."""
    J = np.eye(3)
    for integral, want in ((0.0, 6.6), (0.1, 5.0)):
        h = F.ForceHold([0, 0, -1], 5.0, 0.5, 0.5, integral)
        push = 12.0
        for _ in range(200):
            h.efforts(J, [0, 0, -push])
            push = h.commanded_n + 2.4
        assert abs(push - want) < 0.05, (integral, push)
    h = F.ForceHold([0, 0, -1], 5.0, 0.5, 0.5, 0.1)
    for _ in range(500):
        h.efforts(J, [0, 0, -40.0])
    assert h.desired_n == 0.0 and h.commanded_n == 0.0                         # never pulls
    for _ in range(500):
        h.efforts(J, [0, 0, -0.6])
    assert h.desired_n == 10.0
    d = h.desired_n
    h.efforts(J, None)
    h.efforts(J, [0, 0, -0.2])
    assert h.desired_n == d and h.commanded_n == d
