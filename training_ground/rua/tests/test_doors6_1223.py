"""HOST2_TURN_LED (a turn planned toward the joints of its far end), HOST2_BASE_KEEP (the base moves, a hand stays), HOST2_DOOR_STANDS6 (rows of the stand table behind a switch).
On the robots' models only; the hand tries are in the rows of these switches."""
import importlib
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import basekeep as BK
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import led as LED
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S

SIDES = ("left", "right")


@pytest.fixture(scope="module")
def ses():
    s = object.__new__(SM.Session)
    s.K = KM.Kin()
    names = [n for n, j in s.K.joints.items() if j["type"] != "fixed"]
    s.names, s.J = names, {n: i for i, n in enumerate(names)}
    s.lo, s.hi = (np.array([s.K.joints[n][k] for n in names]) for k in ("lo", "hi"))
    s.arm = {a: [f"{a}_{x}" for x in S.ARM_JOINT_SUFFIXES] for a in SIDES}
    s.torso = list(S.COLUMN_JOINTS) + [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
    s.palm = {a: f"{a}_hand_palm_link" for a in SIDES}
    s.grasp_local, s.dt = np.array([S.GRASP_X_M, 0, 0]), S.DT
    s.RA = s.RAc = np.eye(3)
    s.oA, s.pAc, s.floor_z = np.zeros(3), np.array([0, 0, S.FLOOR_BELOW_ORIGIN_M + S.BASE_HOVER_M]), 0.0
    s.tgt = np.zeros(len(names))
    for a in SIDES:
        for n, v in zip(s.arm[a], S.TUCKED_ARM_RAD[a]):
            s.tgt[s.J[n]] = v
    s.gripped = lambda h: None
    return s


def bar(ses, hand="right", waist=-0.8, hinge=(0.87, 0.36), grip=(0.805, -0.145, 1.0)):
    """The hand on the bar of the shut leaf (fingers left, palm forward), the waist standing somewhere: (its task for the swing of 89.5 deg, ref, joints)."""
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    from rua.host2 import hand_words as HW
    o = HW.orientation({"fingers": "left", "palm": "forward"}, [0, 0, 0, 1.0])
    R = np.array(HW.rot(o)) @ np.array(S.PALM_IN_HAND[hand])
    p, c, k, ang = np.array(HW.shift(list(grip), o, CL.of_hand(CL.grip_from_point("pinch"), hand), -1.0)), np.array([*hinge, 0.0]), np.array([0, 0, 1.0]), -math.radians(89.5)

    def ref(_t, f):
        T = KM.rot_axis(k, f * ang)
        return c + T @ (p - c), T @ R
    q0 = dict(ses.qdict(ses.tgt), **ses._seeds({hand})[0])
    q0[ses.torso[-1]] = waist
    ok, q, _p, _r = ses._ik_model([SM._Task(hand, ses.grasp_local, p, R, p, R)], ses.torso + ses.arm[hand], q0, seeds=ses._seeds({hand}))
    assert ok
    return SM._Task(hand, ses.grasp_local, p, R, *ref(None, 1.0)), ref, q


def off(ses, q, hand, p, R):
    T, _ = ses.K.fk(q, [ses.palm[hand]])
    R1, p1 = T[ses.palm[hand]]
    return float(np.linalg.norm(ses.pAc + p1 + R1 @ ses.grasp_local - p)), math.degrees(float(np.linalg.norm(KM.rotvec(R @ R1.T))))


def test_a_led_plan_carries_the_bar_the_whole_way_where_the_plain_one_ends(ses):
    task, ref, q = bar(ses)
    js, m = ses.torso + ses.arm["right"], 41
    short = ses._plan([task], js, q, ref, m=m)[1]
    Q, share, part = LED.path(ses, [task], js, q, ref, m, have=short, make=lambda t, p, R: SM._Task(t.side, t.local, t.p0, t.R0, p, R))
    assert short < 0.8 and share == 1.0 and part is None and len(Q) == m + 1
    assert np.allclose(Q[0], [q[n] for n in js])                                # from the joints as they are ..
    for i in (0, 10, 25, m):                                                    # .. on the same arc of the hand ..
        d, a = off(ses, dict(q, **dict(zip(js, Q[i]))), "right", *ref(None, i / m))
        assert d < 0.002 and a < 1.0
    lo, hi = (np.array([getattr(ses, k)[ses.J[n]] for n in js]) for k in ("lo", "hi"))
    assert (Q >= lo - 1e-9).all() and (Q <= hi + 1e-9).all() and np.abs(np.diff(Q, axis=0)).max() < 0.6      # .. inside the joints' ends, without a jump
    assert LED.meets(ses, "right", js, q, Q) == (len(Q), None)                  # .. and clear of the idle left arm, head, trunk and chassis


def test_the_plan_of_now_stays_when_nothing_goes_further(ses):
    task, ref, q = bar(ses)
    ses.tgt, keep = np.array([q[n] for n in ses.names]), ses.tgt
    try:
        whole = (np.zeros((5, 7)), 1.0, list(ses.arm["right"]), [task])
        assert LED.longer(ses, "right", task, ref, 41, whole) == (*whole, None)            # a small turn that has its whole way: not looked at again
        Q, share, js, _t, _part = LED.longer(ses, "right", task, ref, 41, (np.array([[q[n] for n in ses.arm["right"]]]), 0.0, list(ses.arm["right"]), [task]), swing=True)
        assert share == 1.0 and js == ses.torso + ses.arm["right"] and len(Q) == 42
    finally:
        ses.tgt = keep


def test_the_switch_of_the_led_plan(monkeypatch):
    monkeypatch.delenv("HOST2_TURN_LED", raising=False)
    assert not LED.on()
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    assert LED.on()


def test_the_way_of_the_base_is_the_drives_own():
    on_spot = BK.way((0, 0), 0.0, (0, 0), math.radians(45))
    assert [p[3] for p in on_spot[1:]] == [2] * 15 and abs(on_spot[-1][2] - math.radians(45)) < 1e-9 and {p[:2] for p in on_spot} == {(0.0, 0.0)}
    back = BK.way((0, 0), 0.0, (-0.2, 0), 0.0)                                # straight back: no turn first
    assert {p[3] for p in back[1:]} == {1} and all(abs(p[2]) < 1e-9 for p in back)
    aside = BK.way((0, 0), 0.0, (0.0, 0.1), 0.0)                              # to the side: turned, driven, turned back
    assert [k for i, k in enumerate(p[3] for p in aside) if i == 0 or aside[i - 1][3] != k] == [0, 1, 2]
    assert len(BK.way((0, 0), 0.0, (0, 0), 0.0)) == 1


def test_a_kept_hand_stays_in_the_room_while_the_robot_turns(ses):
    _task, _ref, q = bar(ses, "left", 0.0, grip=(0.6, 0.2, 1.0))
    ses.tgt, keep = np.array([q[n] for n in ses.names]), ses.tgt
    T, _ = ses.K.fk(q, [ses.palm["left"]])
    R0, p0 = T[ses.palm["left"]]
    ses.hand_pose = lambda side, local=None: (ses.pAc + p0 + R0 @ ses.grasp_local, R0)
    try:
        pts = BK.way((0, 0), 0.0, (0, 0), math.radians(30))
        js = ses.torso + ses.arm["left"]
        _t, world, Q = BK.plan(ses, ["left"], pts, js)
        assert len(Q) == len(pts)
        for i in (0, 5, len(pts) - 1):
            W = SM._rz(pts[i][2])
            d, a = off(ses, dict(q, **dict(zip(js, Q[i]))), "left", W.T @ (world["left"][0] - [0, 0, ses.floor_z]), W.T @ world["left"][1])
            assert d < 0.001 and a < 0.5
    finally:
        ses.tgt = keep
        del ses.hand_pose


def test_a_way_that_would_only_turn_the_robot_off_is_refused_and_nothing_moves(ses, monkeypatch):
    s = NS(carried=True, root_p=np.zeros(3), yaw=0.0, torso=["w"], arm={"left": ["a"], "right": ["b"]}, on_fixed=lambda h: h == "left", gripped=lambda h: None, push_level={}, _refuse=lambda c, r, m, **k: {"status": "refused", "reason": r, "message": m})
    monkeypatch.setattr(LED, "own_free", lambda s_, kept, js, Q: (len(Q), None))
    monkeypatch.setattr(BK, "plan", lambda s_, kept, pts, js, led=None, along=(), ends=None: ([], {}, [0] * 12))
    a = {"keep_hands": "left"}
    o = BK.run(s, a, (0.0, 0.1), 0.0)
    assert o["status"] == "refused" and "first turns by 90 deg" in o["message"] and "allow 33 deg of that" in o["message"]
    monkeypatch.setattr(BK, "plan", lambda s_, kept, pts, js, led=None, along=(), ends=None: ([], {}, [0]))
    o = BK.run(s, a, (0.0, 0.0), 1.0)
    assert o["status"] == "refused" and "next to nothing" in o["message"]
    s.on_fixed = lambda h: True                                               # both hands on fixed things, one asked to stay: the other would tear at its own
    o = BK.run(s, a, (0.0, 0.0), 1.0)
    assert o["status"] == "refused" and o["reason"] == "ARMS_NOT_CLEAR" and "right hand grips something fixed" in o["message"]


def test_what_the_other_hand_holds_goes_along_with_the_robot_and_does_not_lean(ses):
    """column and waist help the kept hand; the other hand's thing stays where it is before the robot."""
    _task, _ref, q = bar(ses, "left", 0.0, grip=(0.6, 0.2, 1.0))
    ses.tgt, keep = np.array([q[n] for n in ses.names]), ses.tgt
    T, _ = ses.K.fk(q, [ses.palm[a] for a in SIDES])
    at = {a: (ses.pAc + T[ses.palm[a]][1] + T[ses.palm[a]][0] @ ses.grasp_local, T[ses.palm[a]][0]) for a in SIDES}
    ses.hand_pose = lambda side, local=None: at[side]
    try:
        pts = BK.way((0, 0), 0.0, (0, 0), math.radians(30))
        js = ses.torso + ses.arm["left"] + ses.arm["right"]
        tasks, world, Q = BK.plan(ses, ["left"], pts, js, along=["right"])
        assert set(world) == {"left"} and [t.side for t in tasks] == ["left", "right"] and len(Q) > 6
        d, a = off(ses, dict(q, **dict(zip(js, Q[-1]))), "right", *at["right"])
        assert d < 0.002 and a < 1.0
    finally:
        ses.tgt = keep
        del ses.hand_pose


def test_a_turn_whose_led_way_is_longer_but_not_whole_is_made_as_far_as_it_goes(ses, monkeypatch):
    """the plain way is whole but meets the other arm; the led one goes further, not the whole way: not refused."""
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    task, ref, q = bar(ses)
    s, asked, driven = object.__new__(SM.Session), [], []
    s.__dict__.update(ses.__dict__)
    s.tgt, s.q = np.array([q[n] for n in ses.names]), np.array([q[n] for n in ses.names])
    s.hand_pose, s.on_fixed, s.grip_centre = (lambda side, local=None: (task.p0, task.R0)), (lambda h: True), (lambda h: task.p0)
    s._plan = lambda tasks, js, q0, rf, q_goal=None, m=None: (np.zeros((m + 1, len(js))), 1.0)
    s._timing = lambda *a, **k: 1
    s._servo = lambda c, tasks, js, n, **k: driven.append(len(k["path"])) or {"status": "reached"}

    def longer(ses_, side, t, rf, m, now, swing=False, leaf=None):
        asked.append(m)
        return (*now, None) if m <= 15 else (np.zeros((16, 14)), 15 / m, ses.torso + ses.arm[side], [t], "head")
    monkeypatch.setattr(LED, "longer", longer)
    a = {"control": "turn", "hand": "right", "axis": [0, 0, -1.0], "center": [0.87, 0.36, 0.0], "angle_deg": 89.5, "speed_deg_s": 30.0, "max_steps": 400}
    o = s._do_turn(a)
    assert o["status"] == "stopped" and o["reason"] == "in_the_way" and o["own_part"] == "head" and o["commanded_deg"] == 89.5 and "of 89.5 deg" in o["message"] and "robot's own head" in o["message"] and driven == [16] and len(asked) == 1


def test_keep_hands_is_a_field_of_base_only_with_the_switch(monkeypatch):
    from rua.bodies._twohand import contract as C
    a = {"control": "base", "station": "s", "u_m": 0.0, "keep_hands": "left"}
    try:
        monkeypatch.setenv("HOST2_BASE_KEEP", "0")
        importlib.reload(C)
        with pytest.raises(Exception, match="keep_hands"):
            C.validate_action(dict(a), S.SPEC)
        monkeypatch.setenv("HOST2_BASE_KEEP", "1")
        importlib.reload(C)
        assert C.validate_action(dict(a), S.SPEC)["keep_hands"] == "left" and "keep_hands" not in C.validate_action(dict(a, keep_hands=False), S.SPEC)
        with pytest.raises(Exception, match="keep_hands"):
            C.validate_action(dict(a, keep_hands="both"), S.SPEC)
        from rua.host2 import step_session as SS
        monkeypatch.setattr(SS, "TC", C)
        assert SS.short_signature("base") == "base([u_m, v_m, yaw_deg, station, keep_hands])"
    finally:
        monkeypatch.delenv("HOST2_BASE_KEEP")
        importlib.reload(C)


def test_rows_behind_a_switch_stand_in_place_of_the_others(monkeypatch):
    from rua.host2.labtask import stand_clear as ST
    monkeypatch.delenv("HOST2_DOOR_STANDS6", raising=False)
    monkeypatch.delenv("HOST2_DOOR_STANDS5", raising=False)
    old = ST.proven("unitree_g1d_dex3")
    monkeypatch.setenv("HOST2_DOOR_STANDS6", "1")
    monkeypatch.delenv("HOST2_TURN_LED", raising=False)
    assert ST.proven("unitree_g1d_dex3") == old                                 # (with the plain plan these places are worse: 44 / 55 deg by hand)
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    new = ST.proven("unitree_g1d_dex3")
    d = json.loads(open(ST.__file__.replace("host2/labtask/stand_clear.py", "bodies/unitree_g1d_dex3/door_stands.json")).read())
    mine = d["by_switch"]["HOST2_DOOR_STANDS6"]["open"]
    assert set(old) == set(d["open"]) and {k: v for k, v in new.items() if k not in mine} == {k: v for k, v in old.items() if k not in mine}
    assert all(new[k] == tuple(v["hinge"]) != old.get(k) for k, v in mine.items())


# ---- the H2 Plus' twin (its own model; the joints go where they are told, nothing is touched)
def h2(bar=("left",)):
    from rua.bodies.unitree_h2plus import session as HS
    from rua.bodies.unitree_h2plus import spec as HP
    from rua.bodies.unitree_h2plus.model import kin

    s = object.__new__(HS.Session)
    s.M = kin.Model()
    s.const = kin.body_constants(s.M)
    s.ankle_x = float(s.const["foot_frame"]["left"][0])
    s.chains = {a: HS.Chain(s.M, a) for a in SIDES}
    s.rnames = list(s.M.limits)
    s.names = s.rnames + list(HS.HOLD_JOINTS)
    s.idx = {n: i for i, n in enumerate(s.names)}
    s.lim = np.array([s.M.limits.get(n, (-1e9, 1e9)) for n in s.names])
    s.hold_ids = [s.idx[n] for n in HS.HOLD_JOINTS]
    s.waist = list(HP.WAIST_JOINTS)
    s.arm = {a: [f"{a}_{j}_joint" for j in HP.ARM_JOINTS] for a in SIDES}
    s.base, s.lift, s.n_sub, s.hit = [1.0, 2.0, 0.3], 0.0, HP.SUBSTEPS, None
    s.h_cmd, s.hip_cmd, s.back_cmd = float(s.const["pelvis_height_standing"]), 0.0, 0.0
    s.holding, s.gripped, s.push_level, s.objects = dict.fromkeys(SIDES), dict.fromkeys(SIDES), {}, {"beaker_1": (None, "/World/beaker_1")}
    s.stations, s.station = {"b": {"origin_xy": (0, 0), "direction_xy": (0, 1), "facing_yaw": 0.0}}, "b"
    s.q_cmd = np.zeros(len(s.names))
    for a, y in (("left", 0.2), ("right", -0.2)):                              # both hands before the body, at bench height
        t = HS.Task(a, HP.GRASP_POINT[a], lambda _s, y=y: (np.array([0.32, y, 1.0]), None))
        for _ in range(200):
            for n, d in zip(s.arm[a], s._ik(s.q_cmd, [t], s._refs([t], 1.0), s.arm[a])):
                s.q_cmd[s.idx[n]] += d
        assert np.linalg.norm(s._hand_model(a, s.q_cmd, t.pt)[0] - [0.32, y, 1.0]) < 0.003
    s.ticks, s.worst = 0, 0.0
    s._hand_meas = lambda a, pt=None: s._hand_model(a, s.q_cmd, np.asarray(HP.GRASP_POINT[a]) if pt is None else pt)[:2]
    s._watch0 = lambda *a, **k: {}
    s.wc = NS(_own=lambda p: p.startswith("/Robot"))                           # thumb and index on a door's bar, which is no loose thing: `gripped` does not know it
    s._world_pairs = lambda: [{"link": f"{a}_hand_{f}_1_link", "other": "/World/cupboard/door", "force_n": 5.0} for a in bar for f in ("thumb", "index")]
    s._body_b = lambda n: (np.eye(3), np.zeros(3))

    def tick(roots=None, watch=None):
        s.ticks += 1
        s.seen(s)
    s._tick = tick
    s._outcome = lambda c, st, why, k, t0, m, **x: dict(x, control=c, status=st, reason=why, steps=k, message=m)
    return s


def test_the_other_body_too_moves_with_its_hand_where_it_was():
    from rua.bodies.unitree_h2plus import basekeep as HK
    s = h2()

    def room():
        b = s.base
        return np.array([b[0], b[1], 0.0]) + HK._rz(b[2]) @ s._hand_meas("left")[0], HK._rz(b[2]) @ s._hand_meas("left")[1]
    p0, R0 = room()
    s.seen = lambda s_: setattr(s_, "worst", max(s_.worst, float(np.linalg.norm(room()[0] - p0))))
    f = HK._rz(0.3)[:, 0]
    goal = np.array([1.0, 2.0]) - 0.05 * f[:2]
    o = HK.run(s, {"keep_hands": "left", "station": "b"}, goal, 0.3 + math.radians(15), 0.0)
    assert o["status"] == "reached" and o["hands_moved_mm"]["left"] < 2.0 and s.worst < 0.004 and s.ticks > 50 and s.lift == 0.0
    assert np.allclose(s.base, [*goal, 0.3 + math.radians(15)]) and s.push_level == {"left": HK.HELD_N}
    p1, R1 = room()
    assert float(np.linalg.norm(p1 - p0)) < 0.002 and math.degrees(float(np.linalg.norm(KM.rotvec(R1 @ R0.T)))) < 1.0
    far = HK.run(h2_seen(), {"keep_hands": "left", "station": "b"}, np.array([1.0, 2.0]) - 1.0 * f[:2], 0.3, 0.0)      # a metre back: as far as the arm goes along
    assert far["status"] == "stopped" and far["reason"] == "end_of_reach" and 0.02 < far["kept_to"]["drive_m"] < 0.8 and far["hands_moved_mm"]["left"] < 3.0


def test_the_other_bodys_other_hand_keeps_its_thing_upright_before_the_robot():
    from rua.bodies.unitree_h2plus import basekeep as HK
    s = h2_seen()
    s.holding["right"] = s.gripped["right"] = "beaker_1"
    s.omass = {"beaker_1": 0.1}
    p0, R0 = s._hand_meas("right")
    f = HK._rz(0.3)[:, 0]
    o = HK.run(s, {"keep_hands": "left", "station": "b"}, np.array([1.0, 2.0]) - 1.0 * f[:2], 0.3, 0.0)
    p1, R1 = s._hand_meas("right")
    assert o["kept_with"] == "arm and waist" and set(o["hands_moved_mm"]) == {"left"} and o["hands_moved_mm"]["left"] < 3.0 and "right" not in s.push_level
    assert float(np.linalg.norm(p1 - p0)) < 0.003 and math.degrees(float(np.linalg.norm(KM.rotvec(R1 @ R0.T)))) < 1.5


def test_the_other_body_knows_a_fixed_thing_between_its_fingers():
    """12-23 a F9."""
    from rua.bodies.unitree_h2plus import basekeep as HK
    from rua.bodies.unitree_h2plus import session as HS
    s = h2_seen(bar=("right",))
    assert HK.on_fixed(s, "right") and not HK.on_fixed(s, "left")
    with pytest.raises(HS.Refused) as e:
        HK.run(s, {"keep_hands": "left", "station": "b"}, np.array([1.0, 2.0]), 0.5, 0.0)
    assert "right hand grips something fixed" in str(e.value.__dict__)
    for other in ("/World/beaker_1", "/World/beaker_1/x", "/Robot/right_palm"):                # a loose thing, or its own hand
        s._world_pairs = lambda: [{"link": f"right_hand_{f}_1_link", "other": other, "force_n": 5.0} for f in ("thumb", "index")]
        assert not HK.on_fixed(s, "right")
    s._world_pairs = lambda: [{"link": "right_hand_index_1_link", "other": "/World/cupboard/door", "force_n": 5.0}]
    assert not HK.on_fixed(s, "right")


def h2_seen(**k):
    s = h2(**k)
    s.seen = lambda s_: None
    return s


def test_the_base_text_of_both_bodies_says_it_only_with_the_switch(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import manual as MG
    from rua.bodies.unitree_h2plus import manual as MH
    for M in (MG, MH):
        monkeypatch.setenv("HOST2_BASE_KEEP", "0")
        assert "keep_hands" not in M.short("door")["controls"]["base"]
        monkeypatch.setenv("HOST2_BASE_KEEP", "1")
        assert "stays where it is in the room" in M.short("door")["controls"]["base"]


def test_the_hinge_line_is_said_where_it_is_now():
    from rua.skills.door import facts as DF
    assert "; its hinge line goes through [0.949, -0.069, 1.000]" in DF.now_text({"goes": [0, 1, 0], "hinge": [0.949, -0.069, 1.0]}) and "hinge" not in DF.now_text({"goes": [0, 1, 0]})


def test_the_led_plan_is_asked_once_for_the_best_place_while_leaf_and_base_stand(monkeypatch):
    """up to 5 s a turn of the model for one [target] line.  The hands moving about do not ask again."""
    from rua.skills.door import far as FAR
    from rua.tests import test_doors5_1223 as T5
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    asked = []

    def follows(bs, h, p, R, c, k, a, led=True, fingers=None):
        asked.append((h, led))
        assert fingers == ("open", None)                                        # the open hand is asked for as it is on the leaf, not as its fingers are now
        return 40.0 if led else 30.0
    P, s = T5.room(monkeypatch, follows=follows)
    t = FAR.now_words(s, P, -math.radians(30.0), T5.GOAL, 1.0)
    assert "to 70 deg" in t and [a for a in asked if a[1]] == [("left", True), ("right", True)] and len(asked) == 2 * len(FAR.IN_M) + 2
    monkeypatch.setattr(FAR, "_pose", lambda sess: [50.0])                      # a hand went elsewhere
    n = len(asked)
    assert "to 70 deg" in FAR.now_words(s, P, -math.radians(30.0), T5.GOAL, 1.0) and len(asked) == n
    FAR.now_words(s, P, -math.radians(33.0), T5.GOAL, 1.0)                      # the leaf has turned
    assert len(asked) == 2 * n


def test_the_room_at_a_goal_is_told_of_the_place_asked_for(monkeypatch):
    """HOST2_ROOM_AT_GOAL: a hand in the shape a press leaves it in is sent by its own point; the answer looked 72 mm beside the goal."""
    from types import MethodType

    from rua.bodies.unitree_g1d_dex3 import closing as CL
    from rua.host2 import hand_words as HW
    from rua.host2 import session as HS
    from rua.skills import _facts as AF
    goal, seen = [0.58, -0.14, 1.1], {}
    P = {s: list(CL.grip_from_point(s)) for s in ("pinch", "power")}
    q = HW.orientation({"fingers": "forward", "palm": "left"}, [0, 0, 0, 1.0])
    for shape in ("point", "pinch"):
        v = {"shape": shape, "xyz": [0.4, -0.2, 0.9], "quat_xyzw": q}
        xyz = HW.shift(goal, q, HW.offset(P, "right", v), -1.0)                  # as the driver sends the model's goal

        def openings(bs, hand, poses, tried=None):
            seen.update(poses)
            return {s: [0.075] for s in poses}
        me = NS(ad=NS(observe=lambda bs: {"hands": {"right": v}}, openings=openings, open_words=lambda s, o: s), bs=None, step={"verb_class": "door"}, _thing_wide=lambda: 0.0)
        me._opens_here = MethodType(HS.TwoHandSession._opens_here, me)
        monkeypatch.setattr(AF, "closing", lambda s: CL)
        monkeypatch.setattr(AF, "shape_points", lambda s: P)
        for on in ("0", "1"):
            monkeypatch.setenv("HOST2_ROOM_AT_GOAL", on)
            assert me._opens_here("right", {"xyz": xyz, "quat_xyzw": q})["clear_open"] == {"pinch": [0.075], "power": [0.075]}
            at = HW.shift(seen["pinch"][0], q, CL.of_hand(P["pinch"], "right"))  # where the pinching hand's grip point was put
            off = float(np.linalg.norm(np.array(at) - goal))
            assert (off < 0.001) if on == "1" or shape == "pinch" else (0.06 < off < 0.08)


def test_a_way_ends_before_a_kept_arm_meets_the_robots_own_trunk(ses, monkeypatch):
    """a kept right hand, the way there turns 56 deg to the right and drives on: its thumb met the trunk.  The two proven ways at a cabinet's bar (60 deg to the left) stay whole."""
    for side, grip, goal, yaw, meets in (("right", (0.40, -0.10, 1.0), (0.30, -0.20), 25, True), ("right", (0.66, 0.12, 1.0), (0.0, 0.0), 60, False), ("left", (0.66, 0.12, 1.0), (0.0, 0.0), 60, False)):
        _task, _ref, q = bar(ses, side, 0.0, grip=grip)
        ses.tgt, keep = np.array([q[n] for n in ses.names]), ses.tgt
        T, _ = ses.K.fk(q, [ses.palm[side]])
        R0, p0 = T[ses.palm[side]]
        ses.hand_pose = lambda s, local=None, p=ses.pAc + p0 + R0 @ ses.grasp_local, R=R0: (p, R)
        try:
            pts = BK.way((0, 0), 0.0, goal, math.radians(yaw))
            js = ses.torso + ses.arm[side]
            Q = BK.plan(ses, [side], pts, js)[2]
            n, part = LED.own_free(ses, [side], js, Q)
            print(side, meets, len(pts), len(Q), n, part)
            assert (part is not None and n < len(Q)) if meets else (part is None and n == len(Q))
        finally:
            ses.tgt = keep
            del ses.hand_pose


def test_an_angle_told_by_a_refusal_is_then_made(ses):
    """12-23 (standards cabinet, right hand): told 87 of 90 deg, asked for 87: refused with 85.  The plan the number comes from serves the next turn from the same place, once."""
    from rua.bodies.unitree_g1d_dex3 import led as LED
    ax, c, A = np.array([0.0, 0.0, -1.0]), np.array([0.85, 0.37, 1.0]), math.radians(90)
    keep, at = ses.tgt, [np.array([0.8, -0.1, 1.0])]
    ses.tgt = np.zeros(len(ses.names))
    ses.hand_pose = lambda s, local=None: (at[0], np.eye(3))
    Q = np.arange(36.0)[:, None] * [1.0, -2.0]                                     # 35 steps of 36: 87.5 deg
    put = lambda: LED.remember(ses, "right", ax, c, A, (Q, 35 / 36, ["a", "b"], ["t"]))          # noqa: E731
    try:
        put()
        R, share, js, two = LED.recall(ses, "right", "new", ax, c, math.radians(87))
        assert share == 1.0 and js == ["a", "b"] and two == ["new"]
        assert np.allclose(R[0], 0) and np.allclose(R[-1], [87 / 2.5, -2 * 87 / 2.5]) and np.allclose(np.diff(R, axis=0), np.diff(R, axis=0)[0])
        assert LED.recall(ses, "right", "new", ax, c, math.radians(87)) is None    # it serves once
        for side, axis, cc, deg in (("left", ax, c, 87), ("right", -ax, c, 87), ("right", ax, c + [0, 0.01, 0], 87), ("right", ax, c, 89), ("right", ax, c, -20)):
            put()
            assert LED.recall(ses, side, "new", axis, cc, math.radians(deg)) is None
        put()
        at[0] = at[0] + [0.01, 0, 0]
        assert LED.recall(ses, "right", "new", ax, c, math.radians(87)) is None    # the hand is elsewhere
    finally:
        ses.tgt = keep
        del ses.hand_pose


def test_a_way_never_goes_on_into_the_robot_itself(ses, monkeypatch):
    """12-23, standards cabinet, right hand: the way that got furthest was made whole, on into the head (132 N).  Now it ends before, and the outcome says what it would meet."""
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    task, ref, q = bar(ses)
    ses.tgt, keep = np.array([q[n] for n in ses.names]), ses.tgt
    js, Q = ses.torso + ses.arm["right"], np.zeros((42, 11))
    try:
        monkeypatch.setattr(LED, "meets", lambda s_, side, j, q0, Q_, two=False, leaf=None, per=0.0: (min(12, len(Q_)), "head" if len(Q_) > 12 else None))
        R, share, _js, _t, part = LED.longer(ses, "right", task, ref, 41, (Q, 1.0, js, [task]), swing=True)
        assert part == "head" and len(R) == 12 and abs(share - 11 / 41) < 1e-6
        s = object.__new__(SM.Session)
        s.__dict__.update(ses.__dict__)
        s.hand_pose, s.on_fixed, s.grip_centre = (lambda side, local=None: (task.p0, task.R0)), (lambda h: True), (lambda h: task.p0)
        s._plan = lambda tasks, j, q0, rf, q_goal=None, m=None: (np.zeros((20, len(j))), 19 / m)
        s._refuse = lambda c, r, m, **k: {"status": "refused", "reason": r, "message": m, **k}
        monkeypatch.setattr(LED, "path", lambda *a, **k: (None, 0.0, None))
        o = s._do_turn({"control": "turn", "hand": "right", "axis": [0, 0, -1.0], "center": [0.87, 0.36, 0.0], "angle_deg": 89.5, "speed_deg_s": 30.0, "max_steps": 400})
        assert o["status"] == "refused" and o["own_part"] == "head" and 20 < abs(o["reachable_deg"]) < 28 and "the right hand would meet the robot's own head after" in o["message"]
    finally:
        ses.tgt = keep


def test_the_line_says_that_the_robot_itself_was_the_end(monkeypatch):
    from rua.host2 import step_session as SS
    a = {"control": "turn", "hand": "right", "axis": [0, 0, -1.0], "center": [0.87, 0.36, 1.0], "angle_deg": 89.5}
    o = {"control": "turn", "status": "stopped", "reason": "in_the_way", "turned_deg": 24.0, "part_deg": 24, "message": ""}
    assert "allow 24 deg of it from that pose" in SS.say(a, dict(o, reason="joint_limit"))
    t = SS.say(a, dict(o, own_part="head"))
    assert "of the 89.5 deg asked: on from there the right hand would meet the robot's own head" in t and "allow" not in t


def test_the_start_text_and_the_turn_ask_the_same_plan(ses, monkeypatch):
    """The start said "90 deg in the right hand" where the turn ended at 56: one function for both now; the number of the text ends too where the hand would meet the robot itself."""
    from rua.bodies.unitree_g1d_dex3 import follow as FO
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    task, ref, q = bar(ses)
    seen = []
    monkeypatch.setattr(FO, "_SAID", {})
    monkeypatch.setattr(ses, "M", {"right": np.array(S.PALM_IN_HAND["right"])}, raising=False)
    monkeypatch.setattr(LED, "longer", lambda s_, side, t, rf, m, now, swing=False, q0=None, leaf=None: seen.append((swing, q0 is not None, m)) or (now[0], 0.5, now[2], now[3], "head"))
    R = task.R0 @ np.array(S.PALM_IN_HAND["right"]).T
    d = FO.follow_deg(ses, "right", task.p0, R, [0.87, 0.36, 0.0], [0, 0, -1.0], 89.5, fingers=("pinch", 0.012))
    assert abs(d - 44.75) < 1e-6 and seen and seen[0][:2] == (True, True)
    near, elsewhere = task.p0 + np.array([0.004, -0.004, 0.004]), task.p0 + np.array([0.0, 0.01, 0.0])
    assert len(seen) == 1 and FO.follow_deg(ses, "right", near, R, [0.87, 0.36, 0.0], [0, 0, -1.0], 89.5, fingers=("pinch", 0.012)) == d and len(seen) == 1       # the same place: worked out once
    FO.follow_deg(ses, "right", elsewhere, R, [0.87, 0.36, 0.0], [0, 0, -1.0], 89.5, fingers=("pinch", 0.012))
    assert len(seen) == 2


def test_a_hold_is_asked_for_with_the_hand_closed_on_the_bar(monkeypatch):
    """HOST2_TURN_LED: the start's number is the turn's: the same plan, the fingers as they are round the bar (they may meet the robot's head); without the switch the call and the words stay."""
    from rua.skills.door import far as FAR
    from rua.tests import test_doors5_1223 as T5
    seen, got = [("left", "left", "forward", [0.6, 0, 1], [0.0, 0.0, 0.0, 1.0], "pinch", 0.05)], []
    P, s = T5.room(monkeypatch, follows=lambda *a, **k: got.append(k) or 65.0)
    monkeypatch.delenv("HOST2_TURN_LED", raising=False)
    (t,) = FAR.held_lines(s, P, 0.0, T5.GOAL, seen, 0.016)
    assert got == [{}] and "nothing in the way counted" in t
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    (t,) = FAR.held_lines(s, P, 0.0, T5.GOAL, seen, 0.016)
    assert got[1]["fingers"] == ("pinch", 0.016) and len(got[1]["leaf"]) == len(P.boxes(0.0)) and "the room not counted" in t and "nothing in the way" not in t and "65 deg in the left hand" in t


def test_a_plain_way_of_the_base_into_the_trunk_does_not_keep_the_other_plans_from_being_asked(monkeypatch):
    """the arm's own plan was whole, the hand met the trunk at its 5th point, and column and waist were not asked."""
    asked = []

    def plan(s_, kept, pts, js, led=None, along=(), ends=None):
        asked.append((len(js), led))
        if led is not None:
            ends.append("head")
        return [], {}, [len(js)] * (len(pts) if led is None else 9)
    monkeypatch.setattr(BK, "plan", plan)
    monkeypatch.setattr(LED, "own_free", lambda s_, kept, js, Q: (5, "torso") if len(Q) > 9 else (len(Q), None))
    s = NS(carried=True, root_p=np.zeros(3), yaw=0.0, torso=["w"], arm={"left": ["a"], "right": ["b"]}, on_fixed=lambda h: h == "left", gripped=lambda h: None, push_level={},
           _refuse=lambda c, r, m, **k: {"status": "refused", "reason": r, "message": m})
    o = BK.run(s, {"keep_hands": "left"}, (0.0, 0.1), 0.0)
    assert asked == [(1, None), (2, None), (2, 5)] and "robot's own head after 24 deg of that" in o["message"]
