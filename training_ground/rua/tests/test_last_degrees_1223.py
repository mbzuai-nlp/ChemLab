"""HOST2_LAST_DEGREES=1: the last degrees of a cap can be turned with regrip (exam 12-23, calcination k 299: 359 of 360 deg, turn(6) and turn(1) refused "allow only 10 deg")."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import regrip as RG, spec as S

SIDE = "left"


def _ses(monkeypatch, lo_deg, hi_deg, lag_deg=0.0):
    """A hand on a cap whose arm can turn it from lo to hi deg of where it is; what is asked + 4 deg each way is reckoned, as _Arc.best does"""
    did = []
    names = [f"{SIDE}_hand_{x}_joint" for f in S.FINGERS.values() for x in f]
    ses = types.SimpleNamespace(tgt=np.zeros(len(names)), q=np.zeros(len(names)), lo=np.full(len(names), -2.0), hi=np.full(len(names), 2.0), J={n: i for i, n in enumerate(names)}, shape={SIDE: "pinch"},
                                grasp_local=np.zeros(3), finger_force=lambda s: {}, gripped=lambda s: "jar_cap", on_fixed=lambda s: False, hand_pose=lambda s: (np.zeros(3), np.eye(3)),
                                turn_centre=lambda s, h: np.zeros(3), _run_fingers=lambda *a, **k: did.append("fingers") or {"steps": 1})
    ses._refuse = lambda c, why, msg, **k: dict(status="refused", reason=why, message=msg, **k)
    ses._outcome = lambda c, st, n, reason=None, message="", **k: dict(status=st, reason=reason, message=message, **k)

    class Arc:
        def __init__(self, *a):
            self.joints = []

        def best(self, sign, need, far=None):
            most = math.degrees(min(far or need, 2 * math.pi)) + S.PLAN_STEP_DEG
            a, b = max(lo_deg, -most), min(hi_deg, most)
            return np.radians([a, b]), np.zeros((2, 0)), None

    def stretch(ses, arc, A, Q, a, b, speed, watch_turn=None):
        assert min(A) - 1e-6 <= b <= max(A) + 1e-6
        h = b - a - math.copysign(math.radians(lag_deg), b - a)
        did.append(round(math.degrees(b - a), 1))
        return {"status": "reached", "steps": 1}, a + h, h

    monkeypatch.setattr(RG, "_Arc", Arc)
    monkeypatch.setattr(RG, "_stretch", stretch)
    return ses, did


def _turn(ses, deg):
    return RG.turn(ses, {"hand": SIDE, "axis": [0, 0, 1], "angle_deg": float(deg), "speed_deg_s": 30.0}, lambda *a: types.SimpleNamespace(p0=a[2], R0=a[3]))


@pytest.mark.parametrize("deg", [1, 6])
def test_the_exam_s_last_degrees(monkeypatch, deg):
    room = (-60.0, 60.0) if deg == 1 else (-60.0, 0.0)              # 1: room both ways, reckoned to 5 deg each; 6: the hand stood at the end of its arc ("+0 .. +8"), reckoned to 10 deg back
    monkeypatch.setenv("HOST2_LAST_DEGREES", "0")
    r = _turn(_ses(monkeypatch, *room)[0], deg)
    assert r["status"] == "refused" and r["reachable_deg"] == 10.0 and "allow only 10 deg" in r["message"]            # the exam's own words
    monkeypatch.setenv("HOST2_LAST_DEGREES", "1")
    ses, did = _ses(monkeypatch, *room, lag_deg=0.1)
    r = _turn(ses, deg)
    assert r["status"] == "reached" and abs(r["turned_deg"] - deg) <= 0.25 * deg and r["turned_deg"] > 0 and r["grips"] == (1 if deg == 1 else 2), (r, did)


def test_the_other_way_and_what_the_joints_do_not_allow(monkeypatch):
    monkeypatch.setenv("HOST2_LAST_DEGREES", "1")
    assert _turn(_ses(monkeypatch, -60.0, 60.0)[0], -5)["turned_deg"] == -5.0
    r = _turn(_ses(monkeypatch, -1.0, 2.0)[0], 6)
    assert r["status"] == "refused" and r["reachable_deg"] == 3.0
    r = _turn(_ses(monkeypatch, -4.0, 6.0)[0], 90)                      # a long turn from a place with 10 deg stays refused
    assert r["status"] == "refused" and r["reachable_deg"] == 10.0
    assert _turn(_ses(monkeypatch, -4.0, 6.0)[0], 6)["status"] == "reached"


@pytest.mark.parametrize("v", ["0", "1"])
def test_long_turns_stay_as_they_were(monkeypatch, v):
    monkeypatch.setenv("HOST2_LAST_DEGREES", v)
    ses, did = _ses(monkeypatch, -20.0, 25.0)
    r = _turn(ses, 100)
    assert r["status"] == "reached" and abs(r["turned_deg"] - 100) <= 3.0 and did == [25.0, "fingers", -45.0, "fingers", 45.0, "fingers", -33.0, "fingers", 30.0] and r["grips"] == 3, (r, did)
    assert RG.least(math.radians(200)) == (math.radians(15.0), math.radians(3.0))


def test_h2_plus_a_degree(monkeypatch):
    H = pytest.importorskip("rua.tests.test_h2plus_1222")
    from rua.bodies.unitree_h2plus import regrip as R2
    a = {"hand": H.H, "axis": [0, 0, 1], "angle_deg": 1.0, "speed_deg_s": 60.0}
    monkeypatch.setenv("HOST2_LAST_DEGREES", "0")
    assert R2.turn(H._gripping(), dict(a), 0.0)["turned_deg"] == 0.0
    monkeypatch.setenv("HOST2_LAST_DEGREES", "1")
    assert R2.turn(H._gripping(), dict(a), 0.0)["turned_deg"] >= 0.75
