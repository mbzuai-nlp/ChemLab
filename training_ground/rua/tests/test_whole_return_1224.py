"""a whole turn with regrip, grip after grip, on the body's own joint model: does the open hand stay on its way when it goes up, swings back and comes down again, and does the
arm stay as good in the sixth stroke as in the first?

What it is for.  HOST2_TURN_LETS_GO=3 passed a check of the way up alone (110 places) and failed in the simulator in the sixth swing back (15 mL tube, 12-24 16:30: the hand 30 mm off its arc): the raised
arc was solved from the lower one's joints, and the lower one, after each letting go, from the raised one's; a little more elbow with every stroke, until the hand could not follow.  Only strokes one after the
other, with a cap that stands a little elsewhere each time, show that.
The joints are where they are told to be, nothing is met: what this passes can still fail in the room; what it stops cannot work there."""
import math

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG, session as SM, spec as S
from rua.host2 import lets_go as LG
from rua.tests.test_doors6_1223 import ses as _model       # noqa: F401 - the body's joint model without a simulator

pytestmark = pytest.mark.skipif(not hasattr(RG, "_above"), reason="the raised swing is not in this tree")
CAP = "vial_cap"
JOINT_RAD, OFF_MM = 0.30, 6.0         # what a joint may go while the hand turns 4 deg: a sound arc stays under 0.3 rad; the hand beside its way (the model's own remainder: under 4 mm)
PLACES = [("left", 0.40, 0.0, 1.10, 15), ("right", 0.40, -0.24, 1.02, 25), ("right", 0.40, 0.0, 1.02, 15), ("left", 0.40, 0.24, 1.02, 25)]      # the four that went worst with the fault


def _body(ses, side, x, y, z, pitch, moves):
    """The model with a hand closed on a cap at [x, y, z]; every letting go moves the cap by the next of `moves`.  -> (session, what each motion did)"""
    s = object.__new__(SM.Session)
    s.__dict__.update(ses.__dict__)
    s.tgt = np.array(ses.tgt, float)
    p, R = np.array([x, y, z]), RG.KM.rot_axis([0, 1.0, 0], math.radians(pitch)) @ np.array(S.PALM_IN_HAND[side])
    ok, q, _p, _r = s._ik_model([SM._Task(side, s.grasp_local, p, R, p, R)], s.torso + s.arm[side], s.qdict(s.tgt), seeds=s._seeds({side}))
    assert ok
    s.tgt = np.array([q[n] for n in s.names])
    st, did = {"on": True, "cap": p - np.array([0, 0, 0.005])}, []
    shut = {n: s.tgt[s.J[n]] for f in S.FINGERS.values() for n in (f"{side}_hand_{j}_joint" for j in f)}
    s.shape, s.obj_names, s.cap_on_thread = {side: "tip"}, [CAP], None
    s.__dict__["q"] = s.tgt.copy()
    s.hand_pose = lambda h, local=None: s._model_pose(s.qdict(s.tgt), h, s.grasp_local)[:2]
    s.gripped = s.holding = lambda h: CAP if h == side and st["on"] else None
    s.on_fixed, s.finger_force, s.opening, s._step = lambda h: None, lambda h: {}, lambda h: 0.020, lambda n=1: None
    s.turn_centre = lambda h, held=None: st["cap"].copy()
    s.ext_force = lambda *a, **k: np.zeros(3)

    def fingers(_what, _side, goal, **_k):
        if all(abs(goal[n] - shut[n]) < 1e-9 for n in goal):
            st["on"] = True
        elif st["on"] and any(abs(goal[n] - s.q[s.J[n]]) > 1e-6 for n in goal):
            st["on"], st["cap"] = False, st["cap"] + np.r_[next(moves), 0.0]
        for n in goal:
            s.tgt[s.J[n]] = goal[n]
        return {"steps": 1, "status": "reached"}

    def servo(_control, _tasks, joints, _max, path, ref_fn, on_tick=None, **_k):
        ids, P, off, out = [s.J[n] for n in joints], np.asarray(path, float), 0.0, ("reached", None, "")
        for i in range(1, len(P)):
            for u in (0.25, 0.5, 0.75, 1.0):
                s.tgt[ids] = P[i - 1] + u * (P[i] - P[i - 1])
                f = (i - 1 + u) / (len(P) - 1)
                off = max(off, 1e3 * float(np.linalg.norm(s.hand_pose(side)[0] - ref_fn(None, f)[0])))
                got = on_tick(i, f) if on_tick else None
                if got:
                    out = got
                    break
            if out[0] != "reached":
                break
        rot = [ref_fn(None, i / (len(P) - 1))[1] for i in range(len(P))]                  # how far a joint goes while the hand turns 4 deg (the arc's own places; ON_ARC puts more between them)
        th = np.r_[0.0, np.cumsum([math.degrees(float(np.linalg.norm(RG.KM.rotvec(b @ a.T)))) for a, b in zip(rot[:-1], rot[1:])])]
        joint = max((float(np.max(np.abs(P[j] - P[i]))) for i in range(len(P)) for j in range(i + 1, len(P)) if th[j] - th[i] <= 4.05), default=0.0) if th[-1] > 8.0 else 0.0
        did.append({"grip": st["on"], "joint": joint, "off": off, "said": out[2]})
        return {"status": out[0], "reason": out[1], "message": out[2], "steps": 1}

    s._run_fingers, s._servo = fingers, servo
    s._outcome = lambda control, status, steps, reason=None, message="", **more: dict(more, status=status, reason=reason, message=message)
    s._refuse = lambda control, code, message, **more: dict(more, status="refused", reason=code, message=message)
    return s, did


@pytest.mark.parametrize("place", PLACES, ids=lambda p: "{}_{:g}_{:g}_{:g}_{}".format(*p))
def test_the_arm_is_as_good_in_the_last_stroke_as_in_the_first(_model, monkeypatch, place):       # noqa: F811
    for k, v in {LG.ENV: "3", "HOST2_TURN_ON_ARC": "1", "HOST2_TURN_TO_FREE": "0", "HOST2_REGRIP_TRUNK": "0", "HOST2_TURN_FOLLOWS": "0", "HOST2_TURN_KEEPS": "0", "HOST2_LAST_DEGREES": "1", "HOST2_GRIP_AGAIN": "0"}.items():
        monkeypatch.setenv(k, v)
    rng = np.random.default_rng(7)
    s, did = _body(_model, *place, moves=iter(rng.normal(0.0, 0.0015, (99, 2))))
    r = RG.turn(s, {"hand": place[0], "axis": [0, 0, 1.0], "angle_deg": 540.0, "speed_deg_s": 60.0, "center": list(s.turn_centre(place[0]))}, SM._Task)
    assert r["status"] == "reached" and r["grips"] >= 5, (r["status"], r["message"], did[-1:])
    bad = [(i, d) for i, d in enumerate(did) if d["joint"] > JOINT_RAD or d["off"] > OFF_MM]
    assert not bad, f"{len(bad)} of {len(did)} motions; the first: {bad[0]}"
