"""12-23 an earlier check after an earlier check: HOST2_TURN_SMALL (rua/bodies/unitree_g1d_dex3/turn_small.py): the joints of a small turn are planned from where they are told to be, so a hanging hand does not go
further by its hang with every call.  The robot's model with a hang of a tenth of a degree put into elbow and wrist; no simulator."""
import math

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies.unitree_g1d_dex3 import kin as KM  # noqa: E402
from rua.tests.test_doors6_1223 import ses  # noqa: E402,F401
from rua.tests.test_turn_room_1223 import H, stand  # noqa: E402

HANG = {"right_elbow_joint": 0.25, "right_wrist_pitch_joint": 0.10}         # deg: where the load holds the joints, against where they are told to be


def after(ses, monkeypatch, deg, calls=1, fixed=False):  # noqa: F811
    """(what the hand turned, how far beside its arc its point ended in mm, the hang about the turn's axis) after so many turns, each over before the measured hand is fed back"""
    s, _p, _R = stand(ses, [], monkeypatch)
    s.on_fixed = lambda h: fixed
    hang = np.array([math.radians(HANG.get(n, 0.0)) for n in s.names])
    assert np.count_nonzero(hang) == 2
    s.q = s.tgt + hang
    s.hand_pose = lambda side, local=None: s._model_pose(s.qdict(s.q), side, s.grasp_local if local is None else local)[:2]
    s.grip_centre, s._timing = lambda h: s.hand_pose(h)[0], lambda *a, **k: 1

    def servo(_c, _tasks, joints, _n, path=None, **_k):
        s.tgt[[s.J[n] for n in joints]] = path[-1]
        s.q = s.tgt + hang
        return {"status": "reached"}
    s._servo = servo
    p0, R0 = s.hand_pose(H)
    told = s._model_pose(s.qdict(s.tgt), H, s.grasp_local)[1]
    c = p0 + np.array([0.0, 0.0, 0.05])
    for _ in range(calls):
        s._do_turn({"control": "turn", "hand": H, "axis": [0, 1.0, 0], "center": c.tolist(), "angle_deg": deg, "speed_deg_s": 3.0, "max_steps": 400})
    p1, R1 = s.hand_pose(H)
    T = KM.rot_axis(np.array([0, 1.0, 0]), math.radians(deg * calls))
    return math.degrees(float(KM.rotvec(R1 @ R0.T)[1])), 1000 * float(np.linalg.norm(p1 - (c + T @ (p0 - c)))), math.degrees(float(KM.rotvec(R0 @ told.T)[1]))


@pytest.mark.parametrize("deg", [0.1, -0.1, 0.5, 1.5])
def test_a_small_turn_goes_as_far_as_asked(ses, monkeypatch, deg):  # noqa: F811
    monkeypatch.setenv("HOST2_TURN_SMALL", "0")
    old, _, hang = after(ses, monkeypatch, deg)
    assert abs(hang) > 0.1 and abs(old - deg - hang) < 0.01                       # the hang once more, whatever was asked
    monkeypatch.setenv("HOST2_TURN_SMALL", "1")
    new, off, _ = after(ses, monkeypatch, deg)
    assert abs(new - deg) < 0.02 and off < 0.3, (new, off)


def test_ten_of_them_sum_up(ses, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HOST2_TURN_SMALL", "0")
    old, _, hang = after(ses, monkeypatch, 0.1, calls=10)
    assert abs(old - 1.0 - 10 * hang) < 0.05 and abs(10 * hang) > 1.0
    monkeypatch.setenv("HOST2_TURN_SMALL", "1")
    assert abs(after(ses, monkeypatch, 0.1, calls=10)[0] - 1.0) < 0.05


def test_larger_turns_and_fixed_things_are_as_before(ses, monkeypatch):  # noqa: F811
    for deg, fixed in ((2.0, False), (10.0, False), (0.5, True)):
        got = []
        for v in (None, "0", "1"):
            monkeypatch.delenv("HOST2_TURN_SMALL", raising=False) if v is None else monkeypatch.setenv("HOST2_TURN_SMALL", v)
            got.append(after(ses, monkeypatch, deg, fixed=fixed))
        assert got[0] == got[1] == got[2]
