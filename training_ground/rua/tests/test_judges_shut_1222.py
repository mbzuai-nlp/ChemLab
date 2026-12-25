"""12-22: a valve asked closed is judged by where its wheel ends (5 deg), a hinged part asked shut by 0.02 rad, a part asked open must have been moved
toward open in this step; the goal text, the live line and the reward follow the judge's own numbers."""
import math
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest


@pytest.fixture
def lab(monkeypatch):
    """The two build modules the judges read, with the build's numbers (gestures.py 0.06 rad / 6 mm, cyl_valve_head.py 0.8 of a quarter turn)."""
    G = types.ModuleType("matterix_tasks.chemlab_embodied.gestures")
    G.SLIDE_TOL_M, G.SWING_TOL_RAD = 0.006, 0.06
    C = types.ModuleType("matterix_tasks.chemlab_embodied.cyl_valve_head")
    C.TURN_MIN_FRAC, C.JOINTS = 0.8, {"handwheel": "handwheel_joint", "knob": "regulator_knob_joint"}
    C.joint_value = lambda inner, cid, part: inner.q
    P, E = types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    E.gestures, E.cyl_valve_head, P.chemlab_embodied = G, C, E
    for m in (P, E, G, C):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    return C


def inner(q):
    i = NS(q=q, _finger_width=lambda: 0.05)
    i.attach_gestures = lambda: NS(runner=NS(joint_value=lambda iid, j: i.q))
    return i


def valve(start, end, sense=-1, part="handwheel"):
    from rua.skills.valve import judge as J
    return J.check(inner(math.radians(end)), {"cylinder": "c", "part": part, "sense": sense, "joint0": math.radians(start)})


@pytest.mark.parametrize("start, end, code", [(90, 0, "OK"), (90, 5, "OK"), (90, 5.4, "NOT_SHUT"), (90, 14, "NOT_SHUT"), (121, 43, "NOT_SHUT"), (197, 100, "NOT_SHUT"), (197, 1, "OK"), (40, 2, "OK"),
                                              (40, 40, "NOT_SHUT"), (90, 100, "WRONG_WAY"), (3, 3, "OK"), (3, 20, "WRONG_WAY")])
def test_a_valve_is_closed_where_its_wheel_ends(lab, start, end, code):
    r = valve(start, end)
    assert r["code"] == code and r["success"] is (code == "OK") and (r["progress"] == 1.0) is (code == "OK"), r
    if code == "NOT_SHUT":
        assert f"{end:.0f} deg from its closed stop" in r["message"]


def test_opening_and_the_regulator_are_as_they_were(lab):
    for part, sense in (("handwheel", 1), ("knob", 1), ("knob", -1)):
        s = 300.0
        assert valve(s, s + 73 * sense, sense, part)["code"] == "OK" and valve(s, s + 71 * sense, sense, part)["code"] == "TURN_SHORT" and valve(s, s - 6 * sense, sense, part)["code"] == "WRONG_WAY"
        r = valve(s, s + 36 * sense, sense, part)
        assert r["progress"] == 0.5 and r["need_deg"] == 72.0 and "shut_deg" not in r and "message" not in r


def door(v, v0, goal, kind="swing", seen=None, **g):
    from rua.skills.door import judge as J
    c = {"gesture": {"joint": "j", "kind": kind, "target": goal, **g}, "instrument": "i", "door_v0": v0}
    if seen is not None:
        c["door_seen"] = seen
    return J.check(inner(v), c)


@pytest.mark.parametrize("v, v0, goal, kind, code", [
    (0.019, 1.57, 0.0, "swing", "OK"), (0.035, 1.57, 0.0, "swing", "DOOR_SHORT"), (0.047, 1.57, 0.0, "swing", "DOOR_SHORT"), (-0.019, -1.57, 0.0, "swing", "OK"), (-0.043, -1.57, 0.0, "swing", "DOOR_SHORT"),
    (0.005, 0.45, 0.0, "slide", "OK"), (0.0065, 0.45, 0.0, "slide", "DOOR_SHORT"),
    (1.52, 0.0, 1.57, "swing", "OK"), (1.50, 0.0, 1.57, "swing", "DOOR_SHORT"), (1.64, 0.0, 1.57, "swing", "DOOR_OVER"), (1.58, 1.87, 1.5708, "swing", "NOT_OPENED"), (1.55, 1.55, 1.57, "swing", "NOT_OPENED"),
    (1.60, 1.53, 1.57, "swing", "OK"), (-1.58, -1.87, -1.5708, "swing", "NOT_OPENED"), (-1.55, -0.2, -1.57, "swing", "OK"), (0.455, 0.0, 0.457, "slide", "OK"), (0.457, 0.457, 0.457, "slide", "NOT_OPENED")])
def test_a_door_is_shut_within_one_degree_and_opened_only_by_opening_it(lab, v, v0, goal, kind, code):
    r = door(v, v0, goal, kind)
    assert r["code"] == code and r["success"] is (code == "OK") and (r["progress"] == 1.0 or code != "OK"), r


def test_a_door_that_began_open_can_be_shut_a_little_and_opened(lab):
    seen = {}
    assert [door(v, 1.87, 1.5708, seen=seen)["code"] for v in (1.87, 1.58, 1.30, 1.56)] == ["DOOR_OVER", "NOT_OPENED", "DOOR_SHORT", "OK"]
    assert door(0.01, 1.57, 0.0, tol=0.0523599)["tol"] == 0.02 and door(0.01, 1.57, 0.0, tol=0.01)["tol"] == 0.01 and door(1.5, 0.0, 1.57, tol=0.1)["tol"] == 0.1


def test_the_reward_pays_its_last_part_at_the_judges_end_only(lab, monkeypatch):
    from rua.skills import _reward as RW
    from rua.skills.door import reward as DR
    from rua.skills.valve import reward as VR

    monkeypatch.setattr(RW, "link_box", lambda i, art, joint, ctx: (ctx["mem"].setdefault("turn_link", "wheel") and np.array([0.5, 0.0, 1.0]), np.eye(3), np.array([0.03, 0.03, 0.01])))
    monkeypatch.setattr(VR, "axis_of", lambda *a: None)
    i, mem = NS(env=NS(scene={"valvehead_c": NS(cfg=NS(prim_path="/World/envs/env_.*/Valve_c"))})), {}
    p = [VR.phi(i, dict(hands=[], touches=list, mem=mem, readout=valve(120, e)))["phi"] for e in (120, 90, 48, 20, 6, 5, 0)]
    assert p[0] < 0.05 and all(a < b for a, b in zip(p[:5], p[1:5])) and 0.80 < p[4] <= RW.GOAL_MET and p[5] == p[6] == 1.0, p      # 72 deg of turning (48) is not the end any more
    monkeypatch.setattr(DR, "part_of", lambda *a: NS())
    monkeypatch.setattr(DR, "hands_part", lambda *a: (0.2, {"push": 0.0, "at_it": 0.0}))
    f = lambda r: DR.phi(None, dict(hands=[], touches=list, mem={}, readout=r))["phi"]
    p = [f(door(v, 1.57, 0.0)) for v in (1.57, 0.8, 0.045, 0.021, 0.02, 0.0)]
    assert all(a < b for a, b in zip(p[:4], p[1:4])) and p[3] <= RW.GOAL_MET and p[4] == p[5] == 1.0, p
    assert f(door(1.58, 1.87, 1.5708)) == f(door(1.87, 1.87, 1.5708)) == 0.2                                                        # moving an open door back is no gain


def test_the_texts_say_the_judges_numbers(lab):
    from rua.skills import _facts as F
    from rua.skills import _now as N
    from rua.skills.door import PACK as DP
    from rua.skills.door import judge as DJ
    from rua.skills.valve import PACK as VP
    from rua.skills.valve import judge as VJ
    from rua.skills.valve import state as VS

    assert F._tol("revolute", DJ.SHUT_TOL_RAD) == "1.1 deg" and F._tol("revolute", 0.06) == "3 deg" and F._tol("prismatic", 0.006) == "6 mm"
    assert f"within {DJ.SHUT_TOL_RAD} rad" in DP.success and set(DP.codes) == {"DOOR_SHORT", "DOOR_OVER", "NOT_OPENED"}
    assert f"within {math.degrees(VJ.SHUT_RAD):.0f} deg of its closed stop" in VP.success and "NOT_SHUT" in VP.codes and VS.closed_max_rad() == VJ.READ_RAD >= VJ.SHUT_RAD
    s = N._t_joint({"name": "door of fridge_4c", "slides": False, "value": 0.035, "asked": 0.0, "tol": 0.02})
    assert s == "door of fridge_4c: now at 2 deg (asked 0 deg, tolerance 1.1 deg)" or s.endswith("(asked 0 deg, tolerance 1.1 deg)")
    sess = NS(reward_mem={}, inner=None)
    line = lambda r: N._t_turn(N._turn(sess, r, None))
    assert line(valve(121, 43)) == "handwheel of c: stands at 43 deg (0 = shut; asked: shut, 5 deg or less, clockwise seen from above), turned 78 deg clockwise in this step"
    assert "stands at 100 deg" in line(valve(90, 100)) and line(valve(90, 100)).endswith("turned 10 deg counter-clockwise in this step, the wrong way")
    assert line(valve(0, 30, 1)) == "handwheel of c: turned 30 of 72 deg counter-clockwise (seen from above) in this step"
