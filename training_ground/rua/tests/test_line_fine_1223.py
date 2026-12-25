"""HOST2_LINE_FINE: the hand stays on the straight line of a move between its solved points too, and a short lift that is refused is asked once more with the arm kept (unitree_g1d_dex3/line_fine.py)."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import line_fine as LF
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.tests.test_come_in_1222 import robot

QUAT = (0.0, 0.0, 0.0, 1.0)


@pytest.fixture
def s(monkeypatch):
    """The right hand with a tube at a rack in front, its elbow far from where the solver of a goal wants it (as after a move that was led round something)."""
    r = robot(0.18, 6.0, 62.0, "right", (0.609, -0.01, 1.073), QUAT)
    r.torso = list(S.COLUMN_JOINTS) + [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
    r.on_fixed, r.speed_cap = (lambda x: False), None
    p0, R0 = r.hand_pose("right")
    q = r.qdict()
    alt = [r._ik_model([SM._Task("right", r.grasp_local, p0, R0, p0, R0)], list(r.arm["right"]), dict(q, **sd), settle=0) for sd in r._elbow_seeds({"right"})]
    good = [a[1] for a in alt if a[0]]
    far = max(good, key=lambda a: max(abs(a[n] - q[n]) for n in r.arm["right"]))
    r.q[[r.J[n] for n in r.arm["right"]]] = [far[n] for n in r.arm["right"]]
    r.tgt = r.q.copy()
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    r.looked = []
    monkeypatch.setattr(AW, "look", lambda ses, tasks, joints, q0, Q, speed, **k: r.looked.append(np.asarray(Q)) or r.says(np.asarray(Q)))
    monkeypatch.setattr(AW, "tell", lambda out, w: dict(out, way=w))
    r.says = lambda Q: None
    return r


def lift(s, up, side=0.0):
    p0, R0 = s.hand_pose("right")
    q0, t = s.qdict(), SM._Task("right", s.grasp_local, p0, R0, p0 + np.array([side, 0.0, up]), R0)
    joints = [n for n in s.torso if n != S.WAIST_PITCH_JOINT] + list(s.arm["right"])
    out = s._go("move", [t], joints, 2400, watch=("right",), what="x")
    js, Q = s.ran
    off = 0.0
    for a, b in zip(Q[:-1], Q[1:]):
        for u in (0.25, 0.5, 0.75):
            p = s._model_pose(dict(q0, **{n: float(v) for n, v in zip(js, a + u * (b - a))}), "right", s.grasp_local)[0] - p0
            off = max(off, abs(p[0] - side * p[2] / up) if up else 0.0, abs(p[1]))
    return out, np.asarray(Q), off, max(abs(Q[-1] - Q[0])[len(joints) - 7:])


def test_a_short_lift_with_a_swing_of_the_elbow_stays_on_its_line(s, monkeypatch):
    keep = s.q.copy()
    monkeypatch.setenv("HOST2_LINE_FINE", "0")
    _o, Q0, off0, swing = lift(s, 0.018)
    s.q, s.tgt = keep.copy(), keep.copy()
    monkeypatch.setenv("HOST2_LINE_FINE", "1")
    _o, Q1, off1, _sw = lift(s, 0.018)
    assert swing > math.radians(10) and len(Q0) == 2 and off0 > 0.002                     # one piece, and off its line by more than a tube has room in its hole
    assert len(Q1) > 4 and off1 < 0.25 * off0
    assert np.allclose(Q0[-1], Q1[-1], atol=0.03)                                         # it ends in the same arm pose


def test_off_it_is_the_code_before(s, monkeypatch):
    monkeypatch.delenv("HOST2_LINE_FINE", raising=False)
    monkeypatch.setattr(LF, "finer", lambda *a: pytest.fail("asked"))
    monkeypatch.setattr(LF, "kept", lambda *a: pytest.fail("asked"))
    s.says = lambda Q: types.SimpleNamespace(Q=None, info={}, goals=None)
    lift(s, 0.018)
    assert len(s.looked) == 1


def _swings(s, Q):
    return float(max(abs(Q[-1] - Q[0])[-7:])) > math.radians(5)


def test_refused_with_the_elbow_moving_free_with_the_arm_kept(s, monkeypatch):
    monkeypatch.setenv("HOST2_LINE_FINE", "1")
    s.says = lambda Q: types.SimpleNamespace(Q=None, info={}, goals=None) if _swings(s, Q) else None
    out, Q, off, swing = lift(s, 0.018)
    assert out["way"] is None and swing < math.radians(5) and off < 0.0005 and out["path"] == "straight"


@pytest.mark.parametrize("case", ["still refused", "a long move", "nothing in the hand"])
def test_what_is_refused_goes_as_before(s, monkeypatch, case):
    monkeypatch.setenv("HOST2_LINE_FINE", "1")
    no = types.SimpleNamespace(Q=None, info={}, goals=None)
    s.says = lambda Q: no if case == "still refused" or _swings(s, Q) else None
    if case == "nothing in the hand":
        s.gripped = lambda x: None
    out, *_ = lift(s, 0.15 if case == "a long move" else 0.018)
    assert out["way"] is no


def test_no_solution_at_a_finer_point_leaves_the_path(s):
    p0, R0 = s.hand_pose("right")
    t, q0 = SM._Task("right", s.grasp_local, p0, R0, p0 + np.array([0, 0, 0.018]), R0), s.qdict()
    joints, Q = list(s.arm["right"]), np.zeros((2, 7))
    ses = types.SimpleNamespace(_plan=lambda *a, **k: (Q[:1], 0.4))
    assert LF.finer(ses, [t], joints, q0, Q, {n: 0.5 for n in joints}) is Q
