"""HOST2_REGRIP_TRUNK (rua/bodies/unitree_g1d_dex3/regrip_trunk.py): the arc of a turn with regrip with column, lean and waist where the arm alone has next to none.  The robot's model only."""
import math

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.bodies.unitree_g1d_dex3 import regrip_trunk as RT
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.tests.test_doors6_1223 import ses  # noqa: F401

H, UP = "right", np.array([0, 0, 1.0])
# slot 53 of run4, "Open the valve of cyl_n2_rb": the hand on the wheel after move and hand, the trunk as the state line gives it, the arm that belongs to it; the record: "allow only 8 deg"
TRUNK, ARM = (0.21, 0.21, math.radians(29.2), math.radians(58.7)), np.radians([153, -58.3, 147, 45, 91, 58, 69])


@pytest.fixture
def at_wheel(ses):  # noqa: F811
    s = object.__new__(SM.Session)
    s.__dict__.update(ses.__dict__)
    s.tgt = ses.tgt.copy()
    for n, v in zip([*s.torso, *s.arm[H]], [*TRUNK, *ARM]):
        s.tgt[s.J[n]] = np.clip(v, s.lo[s.J[n]], s.hi[s.J[n]])
    s.q, s.on_fixed = s.tgt.copy(), lambda h: h == H
    p, R, _T, _F = s._model_pose(s.qdict(s.tgt), H, s.grasp_local)
    return s, SM._Task(H, s.grasp_local, p, R, p.copy(), R.copy()), p


def test_the_trunk_gives_the_arc_the_arm_alone_has_not(at_wheel):
    s, task, c = at_wheel
    need = math.radians(90.0)
    arc = RG._Arc(s, H, task, UP, c)
    got = arc.best(-1.0, need)
    assert max(got[0]) - min(got[0]) < math.radians(45.0) and arc.watch == (H,) and len(got[1][0]) == 7
    arc2, (A, Q, path) = RT.longer(s, H, task, UP, c, (arc, got), -1.0, need)
    assert min(A) <= -need + 1e-6 and arc2.watch == ("left", "right") and len(arc2.joints) == Q.shape[1] == 11
    for a, x in zip(A, Q):                                    # every point of the arc: the hand where the arc has it, no joint past its end, no jump
        p, R, _T, _F = s._model_pose(dict(s.qdict(s.tgt), **{n: float(v) for n, v in zip(arc2.joints, x)}), H, s.grasp_local)
        want, WR = arc2.pose(a)
        assert np.linalg.norm(p - want) < 0.002 and np.abs(R - WR).max() < 0.02
        assert all(s.lo[s.J[n]] - 1e-9 <= v <= s.hi[s.J[n]] + 1e-9 for n, v in zip(arc2.joints, x))
    assert np.abs(np.diff(Q, axis=0)).max() <= SM.S.REGRIP_JUMP_RAD + 1e-9
    for n, b in RT.GOES_DEG.items():                                                             # nobody looks at the room on this way: lean and waist stay near where they stood
        i = arc2.joints.index(n)
        assert np.degrees(np.abs(Q[:, i] - s.tgt[s.J[n]])).max() <= b + 1e-6 and b in (25.0, 45.0)


def test_not_when_the_other_hand_holds_something_or_the_arm_has_enough(at_wheel):
    s, task, c = at_wheel
    arc = RG._Arc(s, H, task, UP, c)
    now = (arc, arc.best(-1.0, math.radians(90.0)))
    s.gripped = lambda h: "beaker" if h == "left" else None
    assert RT.longer(s, H, task, UP, c, now, -1.0, math.radians(90.0)) is now
    s.gripped = lambda h: None
    assert RT.longer(s, H, task, UP, c, now, -1.0, float(max(now[1][0]) - min(now[1][0]))) is now, "all that is asked is there"
    long = (arc, (np.radians([-70.0, 0.0]), now[1][1][:2], None))
    assert RT.longer(s, H, task, UP, c, long, -1.0, math.radians(300.0)) is long


def test_the_turn_asks_it_only_with_the_switch(at_wheel, monkeypatch):
    s, task, c = at_wheel
    said = []
    s._refuse = lambda c_, reason, msg, **k: said.append(msg) or {"status": "refused", "reason": reason}
    s.hand_pose, s.turn_centre, s.finger_force = lambda side: (task.p0, task.R0), lambda side, held=None: c, lambda side: {"thumb": 5.0, "index": 5.0, "middle": 0.0}
    monkeypatch.setattr(RG, "has", lambda ses_, side: RG.FIXED)
    monkeypatch.setattr(RG._Arc, "best", lambda self, sign, need, far=None: (np.radians([-8.0, 0.0]), np.zeros((2, len(self.joints))), None))
    asked = []
    monkeypatch.setattr(RT, "longer", lambda ses_, side, t, ax, c_, now, sign, need, far=None: asked.append((sign, round(math.degrees(need)), far)) or now)
    a = {"control": "turn", "hand": H, "axis": [0, 0, 1.0], "angle_deg": -90.0, "speed_deg_s": 30.0, "max_steps": 400, "regrip": True}
    for v, n in ((None, 0), ("0", 0), ("1", 1)):
        monkeypatch.delenv("HOST2_REGRIP_TRUNK", raising=False) if v is None else monkeypatch.setenv("HOST2_REGRIP_TRUNK", v)
        assert RG.turn(s, dict(a), SM._Task)["status"] == "refused" and len(asked) == n
    assert asked == [(-1.0, 90, None)] and all("allow only 8 deg" in m for m in said) and KM is not None


def test_the_outcome_says_what_the_body_did(at_wheel):          # 12-24 an earlier check
    from rua.host2 import step_session as SS
    s, task, c = at_wheel
    need = math.radians(90.0)
    arc = RG._Arc(s, H, task, UP, c)
    got = arc.best(-1.0, need)
    arc2, (A, Q, _path) = RT.longer(s, H, task, UP, c, (arc, got), -1.0, need)
    reach = [math.degrees(min(A)), math.degrees(max(A))]
    assert RT.went(s, arc, got[0], got[1], [math.degrees(min(got[0])), math.degrees(max(got[0]))]) == {}, "the arm alone"
    w = RT.went(s, arc2, A, Q, reach)["trunk_went"]
    for n, k in ((SM.S.WAIST_PITCH_JOINT, "lean_deg"), (SM.S.WAIST_YAW_JOINT, "turn_deg")):
        q = np.degrees(Q[:, arc2.joints.index(n)])
        assert w[k] == [round(q.min()), round(q.max())]
    out = {"control": "turn", "status": "reached", "turned_deg": -90.0, "grips": 1, "arc_deg": [-90.0, 0.0], "trunk_went": w}
    line = SS.say({"control": "turn", "hand": H, "axis": [0, 0, 1], "angle_deg": -90.0, "regrip": True}, out)
    assert "carries the other hand along: lean" in line and f"turn {w['turn_deg'][0]:.0f} to {w['turn_deg'][1]:.0f} deg" in line
    out.pop("trunk_went")
    assert SS._trunk_went(out) == ""
