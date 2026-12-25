"""HOST2_POUR_THERE (rua/skills/pour/more.py there, rua/host2/bodies.py would_stand): the ways the arm can lean a vessel over the mouth are told before the hand is there.
run4, rounds 11 to 16: in 34 of 55 pours begun far the first turn stood in the first answer, with the way there; 6 done.  No simulator."""
import math
import types

import numpy as np
import pytest

pytest.importorskip("warp")
from rua.bodies.unitree_g1d_dex3 import closing as CL  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402
from rua.host2 import bodies as BD  # noqa: E402
from rua.host2 import hand_words as HW  # noqa: E402
from rua.skills._clear_turn import _rz  # noqa: E402
from rua.skills.pour import more as PM  # noqa: E402
from rua.tests.test_doors6_1223 import ses  # noqa: E402,F401
from rua.tests.test_pour_more_1223 import NS, TUBE, line, pc, pytestmark, reading, turned, world  # noqa: E402,F401
from rua.tests.test_around_1222 import rod  # noqa: E402
from rua.tests.test_turn_room_1223 import stand  # noqa: E402

G, PH = np.array([0.1, 0.2, 1.3]), np.array([0.1, 0.2, 1.4])


class Ad:
    """A body whose hand fits over the mouth as it is turned, or only turned by `good` deg about the upright."""
    def __init__(self, good=0): self.good, self.asked = good, 0
    def stands_clear(self, bs, hand, p, R, skip=()): return np.allclose(R, _rz(self.good), atol=1e-6)      # noqa: E704
    def would(self, bs, hand, p, R): return {"free": True, "why": None} if np.allclose(R, _rz(self.good), atol=1e-6) else {"free": False, "why": "IK_UNREACHABLE", "mm": 23.0}      # noqa: E704
    def observe(self, bs): return {"hands": {"right": {"xyz": G.tolist(), "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}      # noqa: E704

    def would_stand(self, bs, hand, p, R):
        self.asked += 1
        self.at = (np.array(p), np.array(R))
        return NS(there=True)


@pytest.mark.parametrize("good,tilt", [(0, 0.0), (0, 40.0), (-60, 40.0)])
def test_the_ways_from_over_the_mouth_are_told_at_the_start(pc, monkeypatch, good, tilt):  # noqa: F811
    for k in ("FACTS", "ROOM", "FITS"):
        monkeypatch.setenv(f"HOST2_POUR_{k}", "1")
    monkeypatch.setenv("HOST2_POUR_CLEAR", "0")
    s = world(pc, monkeypatch, TUBE, (0.10, 0.25, 1.05), turned((1, 0, 0), tilt))
    s.bs.hand_pose, s.ad = lambda h: (PH, np.eye(3)), Ad(good)
    asked = []

    def reach(bs, hand, about, centre, deg):
        asked.append((getattr(bs, "there", False), np.array(about, float), np.array(centre, float)))
        return min(deg, 30.0)
    monkeypatch.setattr(PM.importlib, "import_module", lambda n, _was=PM.importlib.import_module: types.SimpleNamespace(reach=reach) if str(n).endswith(".tilt_room") else _was(n))
    old = line(s, reading(10.0, 10.0))
    assert "arm leans it" not in old and not asked and s.ad.asked == 0          # far from the mouth nothing was told
    monkeypatch.setenv("HOST2_POUR_THERE", "1")
    d, t = PM.now(s, reading(10.0, 10.0), "right"), line(s, reading(10.0, 10.0))
    assert t.startswith(old) and t[len(old):].startswith("; once there, turned about the lip's lowest point the right arm leans it "), t[len(old):]
    assert ("forward to 30 deg" in t) is (tilt == 0.0) and ("further that way to 70 deg" in t) is (tilt > 0.0)
    assert s.ad.asked == 1 and all(a[0] for a in asked)                         # asked of the arm as it would stand there, and once
    # the turn's line goes through the lip where it will be: over the mouth's middle at the told height
    over = np.array([*d["mouth"][:2], d["mouth"][2] + 1e-3 * d["at_mm"]])
    c = asked[0][2]
    assert np.linalg.norm(c - over) < (0.012 if tilt else 0.013), (c, over)     # (upright: the point of the lip on that side, a radius beside)
    assert np.allclose(s.ad.at[1], _rz(good), atol=1e-6)
    if tilt:                                                                    # it leans on the way it will lean there: turned with the hand
        assert np.allclose(asked[0][1], _rz(good) @ np.array(d["lean"]["about"]), atol=1e-6)


def test_it_is_silent_where_the_body_does_not_say_or_the_lip_is_there(pc, monkeypatch):  # noqa: F811
    for k in ("FACTS", "ROOM", "THERE"):
        monkeypatch.setenv(f"HOST2_POUR_{k}", "1")
    monkeypatch.setenv("HOST2_POUR_CLEAR", "0")
    monkeypatch.setattr(PM, "room", lambda *_a, **_k: [("forward", 30.0, False)])
    s = world(pc, monkeypatch, TUBE, (0.10, 0.25, 1.05), turned((1, 0, 0), 40))
    s.bs.hand_pose, s.ad = lambda h: (PH, np.eye(3)), Ad()
    s.ad.would_stand = lambda *_a: None                                          # move() does not go there
    assert "arm leans it" not in line(s, reading(10.0, 10.0))
    s.ad = None
    assert "arm leans it" not in line(s, reading(10.0, 10.0))
    s = world(pc, monkeypatch, TUBE, (0.50, 0.0, 1.10), turned((1, 0, 0), 40))
    s.bs.hand_pose, s.ad = lambda h: (PH, np.eye(3)), Ad()
    t = line(s, reading(10.0, 10.0))
    assert "arm leans it forward to 30 deg" in t and "once there" not in t and s.ad.asked == 0      # beside the mouth: as before


def test_the_arm_as_it_would_stand_there(ses, monkeypatch):  # noqa: F811
    """The robot's own model: the joints of the stand-in put the hand where it was asked, and the real session has not moved."""
    s, p, R = stand(ses, [rod("far away", -1, (3.0, 3.0, 1.0), 0.01, 0.01)], monkeypatch)
    s.on_fixed = lambda h: False
    s.M = {h: np.array(S.PALM_IN_HAND[h], float) for h in ("left", "right")}
    s.speed_cap, s.push_level, s.go_straight, s.opening = None, {}, False, lambda _h: 0.06
    s._outcome = lambda _c, status, _n, **k: {"status": status, **k}
    ad = object.__new__(BD.G1D)
    was = s.tgt.copy()
    goal, R1 = p + np.array([-0.06, -0.10, -0.20]), _rz(20) @ R
    q = ad.would_stand(s, "right", goal, R1)
    assert q is not None, ad._asked_move(s, "right", goal, R1)
    assert np.array_equal(s.tgt, was) and not np.array_equal(q.tgt, was)
    at, Rt = q.hand_pose("right")
    assert np.linalg.norm(at - goal) < 0.003 and math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(Rt.T @ R1) - 1) / 2)))) < 1.0
    assert ad.would_stand(s, "right", goal + [3.0, 0, 0], R1) is None             # out of reach: not told
    assert getattr(s, "only_ask", False) is False and HW and CL and S
