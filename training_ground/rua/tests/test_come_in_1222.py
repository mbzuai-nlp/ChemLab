"""(rua/bodies/unitree_g1d_dex3/comein.py, HOST2_COME_IN): the arms and the torso come in before the base moves."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import comein as CI
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S

K = KM.Kin()


def robot(h, lean, turn, side, xyz, quat):
    """The robot model alone (no simulator): column, lean, turn and one hand that holds something at (xyz, quat), as a base move of the training found it."""
    s = object.__new__(SM.Session)
    s.K, s.names = K, [n for n, j in K.joints.items() if j["type"] != "fixed"]
    s.J = {n: i for i, n in enumerate(s.names)}
    s.lo, s.hi = (np.array([K.joints[n][k] for n in s.names]) for k in ("lo", "hi"))
    free = s.lo >= s.hi
    s.lo[free], s.hi[free] = -1e3, 1e3
    s.arm = {x: [f"{x}_{j}" for j in S.ARM_JOINT_SUFFIXES] for x in SM.SIDES}
    s.palm, s.M = {x: f"{x}_hand_palm_link" for x in SM.SIDES}, {x: np.array(S.PALM_IN_HAND[x]) for x in SM.SIDES}
    s.grasp_local, s.dt, s.speed_cap, s.RAc, s.pAc, s.log = np.array([S.GRASP_X_M, 0, 0]), 1 / 120, None, np.eye(3), np.zeros(3), print
    s.q = np.zeros(len(s.names))
    for x in SM.SIDES:
        s.q[[s.J[n] for n in s.arm[x]]] = S.TUCKED_ARM_RAD[x]
    s.q[[s.J[n] for n in S.COLUMN_JOINTS]] = h / 2
    s.q[s.J[S.WAIST_PITCH_JOINT]], s.q[s.J[S.WAIST_YAW_JOINT]] = math.radians(lean), math.radians(turn)
    q0 = s.qdict()
    pa, Ra, _T, _F = s._model_pose(q0, side, s.grasp_local)
    t = SM._Task(side, s.grasp_local, pa, Ra, np.array(xyz, float), KM.quat_to_mat(quat) @ s.M[side])
    ok, qg, _p, _r = s._ik_model([t], list(s.arm[side]), q0, seeds=s._seeds({side}) + s._elbow_seeds({side}))
    assert ok
    s.q[[s.J[n] for n in s.arm[side]]] = [qg[n] for n in s.arm[side]]
    s.tgt = s.q.copy()
    s.hand_pose = lambda x, local=None: s._model_pose(s.qdict(), x, s.grasp_local)[:2]
    s.gripped = lambda x: "thing" if x == side else None
    s.on_fixed = lambda x: False
    s._outcome = lambda c, st, n, **k: dict(control=c, status=st, steps=n, **k)
    s.arms_out = lambda: max((s._clear_model(s.qdict(), x), x) for x in SM.SIDES)

    def servo(control, tasks, joints, n, path=None, **_k):
        s.ran = (joints, path)
        s.q[[s.J[j] for j in joints]] = path[-1]
        s.tgt = s.q.copy()
        return dict(control=control, status="reached", steps=n)
    s._servo = servo
    return s


# base moves of the training of 22 Dec that were refused "no carry pose for the hand with the orientation it has now": time, column, lean, turn, hand, place, turn of the hand
SEEN = [("20:58:19", 0.10, 34.14, 35.34, "right", (0.7123, -0.1435, 0.9488), (0.71717, 0.00364, -0.01406, 0.69674)),
        ("22:22:09", 0.39, 43.99, 53.0, "right", (0.8223, 0.149, 1.3228), (-0.00069, -0.06371, 0.15371, 0.98606)),
        ("21:21:54", 0.29, 38.27, -64.01, "left", (0.8179, 0.2092, 1.2733), (-0.11083, 6e-05, -0.00031, 0.99384)),
        ("20:20:15", 0.03, 26.75, 105.7, "right", (0.6731, 0.1859, 1.0834), (-0.01879, 0.13316, 0.17666, 0.97504)),
        ("22:23:17", 0.18, 26.0, 84.69, "right", (0.6735, 0.2773, 1.1159), (0.00312, 0.13397, 0.0014, 0.99098)),
        ("20:12:00", 0.07, 25.37, -51.05, "left", (0.7874, 0.1729, 1.0094), (-0.70701, -0.00318, 0.00306, 0.70719))]


@pytest.mark.parametrize("case", SEEN, ids=[c[0] for c in SEEN])
def test_the_torso_and_a_full_hand_come_in_together(case, monkeypatch):
    monkeypatch.setattr(AW, "look", lambda *a, **k: None)
    s = robot(*case[1:])
    side, up0 = case[4], s.hand_pose(case[4])[1].T @ np.array([0.0, 0.0, 1.0])
    assert not s.arms_clear()
    o = CI.come_in(s, [side])
    assert o["status"] == "reached" and s.arms_clear() and not CI.leans(s, 1.5)
    joints, Q = s.ran
    q, most = dict(zip(s.names, s.q)), 0.0
    for r in np.concatenate([Q, 0.5 * (Q[1:] + Q[:-1])]):   # what the hand holds leans no more than it did, all the way
        q.update(zip(joints, r))
        most = max(most, math.degrees(math.acos(min(1.0, float((s._model_pose(q, side, s.grasp_local)[1] @ up0)[2])))))
    assert most <= CI.TILT_MORE_DEG + 0.5
    lo, hi = np.array([K.joints[n]["lo"] for n in joints]), np.array([K.joints[n]["hi"] for n in joints])
    assert np.all(Q >= lo - 1e-6) and np.all(Q <= hi + 1e-6) and np.abs(np.diff(Q, axis=0)).max() < 1.0


def test_a_turn_of_the_hand_is_about_the_vertical_only():
    for t in CI.TURNS_DEG:
        assert np.allclose(CI.rz(t) @ [0, 0, 1], [0, 0, 1])
    f = {"left": [(t, None, None, {}) for t in (0, 20, -45, 90)]}
    assert [p["left"][0] for p in CI._picks(f, ["left"], 100.0)] == [0, 90, 20, -45]            # as it points now, then along with the torso, then the smallest


def test_not_free_is_not_driven(monkeypatch):
    monkeypatch.setattr(AW, "look", lambda *a, **k: types.SimpleNamespace(Q=None, goals=None, info={"in_the_way": ["a shelf"]}))
    s = robot(*SEEN[0][1:])
    s.only_free, q = True, s.q.copy()
    o = CI.come_in(s, ["right"])
    assert o["status"] == "refused" and o["reason"] == "IN_THE_WAY" and "a shelf" in o["message"] and np.array_equal(q, s.q)


def test_how_far_back():
    d = np.arange(0.0, 0.61, 0.015)
    near = np.clip(d - 0.2, 0.0, 0.1)                       # clear 0.26 m further back
    free = np.ones(len(d), bool)
    assert CI.how_far(d, free, near) == pytest.approx(0.27, abs=0.011)
    assert CI.how_far(d, d < 0.2, near) == pytest.approx(0.195 - CI.BACK_SPARE_M, abs=1e-6)        # something behind: as far as it is free
    assert CI.how_far(d, d < 0.05, near) == 0.0             # no use
    assert CI.how_far(d, free, near + 0.1) == 0.0           # there is room here


def _shut_in(fixed=False, back=0.3):
    """A robot whose arm has a free way in only after it went back."""
    s = types.SimpleNamespace(at=0.0, asked=[], floor=None, only_free=False, clear=False)
    s.arms_clear, s.qdict = (lambda: s.clear), (lambda *a: {S.WAIST_PITCH_JOINT: 0.0, S.WAIST_YAW_JOINT: 0.0})
    s.gripped, s.on_fixed, s._clear_model = (lambda x: None), (lambda x: fixed), (lambda q, x: 0.5 if x == "right" and not s.clear else 0.0)

    def tuck(a):
        s.asked.append((a["hand"], s.only_free, s.at))
        if s.at > 0.0:
            s.clear = True
            return dict(status="reached", steps=10)
        return dict(status="refused", reason="IN_THE_WAY", message="right arm: no free way in", steps=0) if s.only_free else dict(status="stopped", reason="contact", message="met it", steps=5)
    s._do_tuck = tuck
    return s


def test_shut_in_the_robot_goes_back_first(monkeypatch):
    s = _shut_in()

    def back(ses, floor=None):
        ses.at = 0.3
        return {"back_m": 0.3, "steps": 100, "status": "reached"}
    monkeypatch.setattr(CI, "step_back", back)
    f = CI.fold(s, 1.5)
    assert f["done"] and f["steps"] == 110 and "0.30 m straight back" in f["message"] and s.asked == [("right", True, 0.0), ("right", False, 0.3)] and s.only_free is False


def test_no_step_back_with_a_fixed_thing_in_the_hand_and_the_refusal_says_what_is_behind(monkeypatch):
    assert CI.step_back(_shut_in(fixed=True)) is None
    s = _shut_in()
    monkeypatch.setattr(CI, "step_back", lambda ses, floor=None: {"back_m": 0.0, "behind": ("right elbow", "a cupboard")})
    f = CI.fold(s, 1.5)
    assert not f["done"] and "no way straight back: right elbow would meet a cupboard" in f["message"] and "met it" in f["message"]


def test_a_step_back_that_ended_at_once_is_said_and_no_crash(monkeypatch):
    """run2 slot 5 verb 268 and slot 20 verb 249: KeyError 'behind' in the middle of a walk, the room opened anew."""
    s = _shut_in()
    monkeypatch.setattr(CI, "step_back", lambda ses, floor=None: {"back_m": 0.0, "steps": 7, "status": "stopped", "reason": "contact", "message": "the left arm met a bench"})
    f = CI.fold(s, 1.5)
    assert not f["done"] and "the way straight back ended at once (stopped: the left arm met a bench)" in f["message"] and f["steps"] >= 7


def test_the_switch(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import manual as M

    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    monkeypatch.setenv(CI.ENV, "0")
    monkeypatch.setattr(CI, "fold", lambda *a: pytest.fail("asked with the switch at 0"))
    s = types.SimpleNamespace(folded=1, arms_clear=lambda: True, qdict=lambda *a: {S.WAIST_PITCH_JOINT: 0.0, S.WAIST_YAW_JOINT: 0.0})
    assert AW.fold(s) is None and M.numbers_short()["arms_in"] == M.ARMS_IN[True]
    monkeypatch.setenv(CI.ENV, "1")
    monkeypatch.setattr(CI, "fold", lambda ses, tol, floor: ("new", tol))
    assert AW.fold(s) == ("new", AW.UPRIGHT_DEG) and "straight back" in M.numbers_short()["arms_in"]
