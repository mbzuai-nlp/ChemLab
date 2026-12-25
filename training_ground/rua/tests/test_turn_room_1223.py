"""HOST2_ARM_ROOM (rua/bodies/unitree_g1d_dex3/turn_room.py): of an arm's ways round with the hand the one on which elbow, forearm, head and trunk have room.
The robot's model and a made-up room with the measures of the nitrogen bottle's valve head of lab 5; no simulator."""
import math

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies.unitree_g1d_dex3 import closing as CL  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import kin as KM  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import session as SM  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import turn_room as TR  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.tests.test_around_1222 import finder, rod  # noqa: E402
from rua.tests.test_doors6_1223 import ses  # noqa: E402,F401

W, UP, H = np.array([0.566, 0.0, 1.611]), np.array([0, 0, 1.0]), "right"
HEAD = [rod("wheel", -1, (*W[:2], 1.617), 0.03, 0.012), *[rod(f"gauge {n}", -1, (0.471, y, 1.614), 0.015, 0.05) for n, y in (("left", 0.04), ("right", -0.04))],
        rod("regulator", -1, (0.471, 0.0, 1.559), 0.025, 0.062)]


def stand(ses, rows, monkeypatch):  # noqa: F811
    """A session with the right hand round the wheel, fingers forward, palm down, and a room of rows."""
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    s = object.__new__(SM.Session)
    s.__dict__.update(ses.__dict__)
    o = HW.orientation({"fingers": "forward", "palm": "down"}, [0, 0, 0, 1.0])
    p, R = np.array(HW.shift(list(W), o, CL.of_hand(CL.grip_from_point("pinch"), H), -1.0)), np.array(HW.rot(o)) @ np.array(S.PALM_IN_HAND[H])
    ok, q, _p, _r = s._ik_model([SM._Task(H, s.grasp_local, p, R, p, R)], s.torso + s.arm[H], s.qdict(s.tgt), seeds=s._seeds({H}))
    assert ok
    q = {**q, **S.shape_joint_q(H, "pinch", S.aperture_to_t("pinch", 0.062))}
    s.tgt = np.array([q[n] for n in s.names])
    s.q, s.root_R, s.root_p, s._finder, s.logged = s.tgt.copy(), np.eye(3), s.pAc - [0, 0, S.FLOOR_BELOW_ORIGIN_M], finder(rows), []
    s.log, s.gripped, s.on_fixed = s.logged.append, lambda h: None, lambda h: h == H
    s.hand_pose, s.grip_centre = lambda side, local=None: (p, R), lambda h: W.copy()
    return s, p, R


def plan(s, p, R, deg):
    ang = math.radians(deg)

    def ref(_t, f):
        T = KM.rot_axis(UP, f * ang)
        return W + T @ (p - W), T @ R
    task, m = SM._Task(H, s.grasp_local, p, R, *ref(None, 1.0)), int(abs(deg) / S.PLAN_STEP_DEG)
    js = s.torso + s.arm[H]
    Q, share = s._plan([task], js, s.qdict(s.tgt), ref, m=m)
    return task, ref, m, (Q, share, js, [task])


def test_a_way_that_meets_the_gauges_gives_place_to_one_that_goes_further(ses, monkeypatch):  # noqa: F811
    s, p, R = stand(ses, HEAD, monkeypatch)
    task, ref, m, now = plan(s, p, R, -90.0)
    room = TR.Room(s, H, now[2], s.qdict(s.tgt))
    assert now[1] == 1.0 and room.share(now[0]) < 0.6, "today's way meets the head of the valve"
    Q, share, js, tasks = TR.clearer(s, H, task, ref, m, now, -90.0)
    assert not s.logged and tasks[0] is task and share >= 1.0 and len(Q) == len(now[0]) and room.share(Q) > room.share(now[0]) + 0.05
    for i in (0, len(Q) // 2, len(Q) - 1):                    # the hand is where the turn's arc has it, on every way
        q = dict(s.qdict(s.tgt), **{n: float(v) for n, v in zip(js, Q[i])})
        T, _ = s.K.fk(q, [s.palm[H]])
        want, WR = ref(task, i / (len(Q) - 1))
        assert np.linalg.norm(s.pAc + T[s.palm[H]][1] + T[s.palm[H]][0] @ s.grasp_local - want) < 0.004 and np.abs(T[s.palm[H]][0] - WR).max() < 0.05
    assert np.abs(Q[0] - now[0][0]).max() < 1e-9, "it begins where the arm is"


def test_a_way_with_room_stays_as_it_is(ses, monkeypatch):  # noqa: F811
    s, p, R = stand(ses, HEAD[:1], monkeypatch)
    task, ref, m, now = plan(s, p, R, -90.0)
    assert TR.clearer(s, H, task, ref, m, now, -90.0) is now and not s.logged


def test_a_failure_of_the_look_leaves_the_turn_as_planned(ses, monkeypatch):  # noqa: F811
    s, p, R = stand(ses, HEAD, monkeypatch)
    task, ref, m, now = plan(s, p, R, -90.0)
    monkeypatch.setattr(TR, "Room", lambda *a: 1 / 0)
    assert TR.clearer(s, H, task, ref, m, now, -90.0) is now and "ZeroDivisionError" in s.logged[0]


def test_it_is_asked_only_with_the_switch_and_not_for_a_doors_bar(ses, monkeypatch):  # noqa: F811
    s, p, R = stand(ses, HEAD[:1], monkeypatch)
    asked = []
    monkeypatch.setattr(TR, "clearer", lambda ses_, side, task, ref, m, now, deg: asked.append(deg) or now)
    s._timing, s._servo = lambda *a, **k: 1, lambda c, tasks, js, n, **k: {"status": "reached"}
    a = {"control": "turn", "hand": H, "axis": [0, 0, 1.0], "center": W.tolist(), "angle_deg": -30.0, "speed_deg_s": 30.0, "max_steps": 400}
    for v in (None, "0"):
        monkeypatch.delenv("HOST2_ARM_ROOM", raising=False) if v is None else monkeypatch.setenv("HOST2_ARM_ROOM", v)
        s._do_turn(dict(a))
    assert not asked
    monkeypatch.setenv("HOST2_ARM_ROOM", "1")
    s._do_turn(dict(a))
    assert asked == [-30.0]
    s.grip_centre = lambda h: W + [0.3, 0, 0]                 # a hand on a bar 30 cm from the line it swings about
    s._do_turn(dict(a))
    assert asked == [-30.0]
