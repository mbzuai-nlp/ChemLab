"""what stopped the 27B between "the door moves" and "the door is open": a push that left its line, a turn by the arm alone, a bar in the fingers that read "holding
nothing".  The body's own code on the robot model (no simulator), and the driver's words."""
import math
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import regrip as RG
from rua.bodies.unitree_g1d_dex3 import session as SM
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2 import hand_words as HW
from rua.host2 import step_session as SST

K = KM.Kin()
LIM = AW.body_of(K, KM.ROOT)["limits"]
FWD = {"left": [0.0, 0.0, -90.0], "right": [0.0, 0.0, 90.0]}


def body():
    """A Session with the robot model only: arms tucked, nothing held; _servo takes the hand to the end of the path it is given."""
    s = object.__new__(SM.Session)
    s.K, s.names = K, list(K.joints)
    s.J = {n: i for i, n in enumerate(s.names)}
    s.lo, s.hi = (np.array([LIM[n][k] if n in LIM else (-3.0, 3.0)[k] for n in s.names]) for k in (0, 1))
    s.arm = {k: [f"{k}_{x}" for x in S.ARM_JOINT_SUFFIXES] for k in ("left", "right")}
    s.torso = list(S.COLUMN_JOINTS) + [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
    s.palm = {k: f"{k}_hand_palm_link" for k in ("left", "right")}
    s.M = {k: np.array(S.PALM_IN_HAND[k]) for k in ("left", "right")}
    s.grasp_local, s.dt = np.array([S.GRASP_X_M, 0.0, 0.0]), 1 / 120
    s.RAc, s.pAc = np.eye(3), np.array([0.0, 0.0, S.FLOOR_BELOW_ORIGIN_M])
    q = np.zeros(len(s.names))
    for k in ("left", "right"):
        q[[s.J[n] for n in s.arm[k]]] = S.TUCKED_ARM_RAD[k]
    s.q, s.tgt = q, q.copy()
    s.push_level, s.go_straight, s.speed_cap, s.on = {}, False, None, {"thumb": 0.0, "index": 0.0, "middle": 0.0}
    s.gripped = lambda side: None
    s.finger_force = lambda side: s.on
    s.hand_pose = lambda side, local=None: s._model_pose(s.qdict(s.tgt), side, s.grasp_local if local is None else local)[:2]
    s.grip_centre = lambda side: s.hand_pose(side)[0]
    s._outcome = lambda c, st, n, reason=None, message="", **x: dict(control=c, status=st, steps=n, reason=reason, message=message, **x)
    s.log = lambda *a: None

    def servo(control, tasks, joints, max_steps, *, path=None, **kw):
        s.went = dict(path=np.array(path), joints=list(joints), tasks=tasks, **kw)
        s.tgt[[s.J[n] for n in joints]] = path[-1]
        s.q = s.tgt.copy()
        return dict(control=control, status="reached", steps=1, reason=None, message="")
    s._servo = servo
    return s


def go(s, side, xyz, **kw):
    y, p, r = kw.pop("ypr", FWD[side])
    return s._do_move(dict({"hand": side, "xyz": xyz, "yaw_deg": y, "pitch_deg": p, "roll_deg": r, "use": "whole", "max_steps": 4000}, **kw))


def off_line(s, side, p0, p1):
    """The furthest the hand of the planned path is from the line p0 -> p1 (m), and how far along it the path ends."""
    q, P = s.qdict(s.tgt), []
    for x in s.went["path"]:
        q.update(zip(s.went["joints"], map(float, x)))
        P.append(s._model_pose(q, side, s.grasp_local)[0])
    d = np.asarray(p1, float) - p0
    u = d / np.linalg.norm(d)
    e = np.array(P) - p0
    return float(np.linalg.norm(e - np.outer(e @ u, u), axis=1).max()), float(e[-1] @ u)


def test_a_push_beyond_the_reach_goes_along_its_line_as_far_as_the_arm_follows():
    s = body()
    assert go(s, "left", [0.45, 0.15, 1.0])["status"] == "reached"
    p0, goal = s.hand_pose("left")[0], [0.45, 1.20, 1.0]
    s.push_level = {"left": 30.0}
    o = go(s, "left", goal)
    off, far = off_line(s, "left", p0, goal)
    assert (o["status"], o["reason"]) == ("stopped", "end_of_reach") and off < 0.002
    assert 0.1 < far < 1.0 and abs(o["line_m"][0] - far) < 0.03 and abs(o["line_m"][1] - 1.05) < 0.01
    s2 = body()                                                       # without a push: refused, as before (the driver's move_part goes on from there)
    go(s2, "left", [0.45, 0.15, 1.0])
    assert go(s2, "left", goal)["reason"] == "IK_UNREACHABLE"


@pytest.mark.parametrize("how", [{"push": 20.0}, {"straight": True}])
def test_a_push_never_swings_off_its_line(how):
    """Whatever the goal: the planned path stays on the line (12-22: 47 of 884 recorded pushes swung to the goal in joint space, and a door's bar was out of the hand)."""
    n = part = 0
    for goal in ([0.60, 0.40, 1.1], [0.30, 0.55, 1.0], [0.70, -0.25, 1.2], [0.35, -0.35, 0.9], [0.55, 0.1, 1.45], [0.2, 0.6, 1.2]):
        s = body()
        go(s, "left", [0.45, 0.10, 1.05])
        p0 = s.hand_pose("left")[0]
        s.push_level, s.go_straight, s.went = ({"left": how["push"]} if "push" in how else {}), bool(how.get("straight")), None
        o = go(s, "left", goal)
        if s.went is None:
            assert o["status"] == "refused"
            continue
        off, far = off_line(s, "left", p0, goal)
        n += 1
        part += o["status"] == "stopped"
        assert off < 0.002 and far > 0.005
    assert n >= 4


def test_a_turn_about_a_hinge_uses_column_and_waist_when_the_arm_does_not_get_round():
    s, bar, across = body(), [0.60, 0.02, 1.0], [-90.0, 0.0, 90.0]       # fingers right, the palm to the leaf: the hand round an upright bar
    assert go(s, "left", bar, ypr=across)["status"] == "reached"
    far = {}
    for torso in (list(s.torso), []):
        x = body()
        go(x, "left", bar, ypr=across)
        x.torso = torso
        far[bool(torso)] = x._do_turn({"hand": "left", "axis": [0.0, 0.0, -1.0], "angle_deg": 170.0, "center": [0.67, 0.52, 1.0], "speed_deg_s": 20.0, "max_steps": 4000})["reachable_deg"]
    assert far[True] > far[False] + 10.0                               # degrees of the leaf that one grip opens
    a = {"hand": "left", "axis": [0.0, 0.0, -1.0], "angle_deg": far[False] + 8.0, "center": [0.67, 0.52, 1.0], "speed_deg_s": 20.0, "max_steps": 4000}
    o = s._do_turn(dict(a))
    assert o["status"] == "reached" and abs(o["axis_off_m"] - 0.505) < 0.01
    tors = [n for n in s.went["joints"] if n in s.torso]
    alone = body()
    go(alone, "left", bar, ypr=across)
    alone.torso = []                                                  # the arm alone: not that far
    r = alone._do_turn(dict(a))
    assert r["status"] == "refused" and 0 <= r["reachable_deg"] < a["angle_deg"] and len(tors) == 4
    big = s._do_turn(dict(a, angle_deg=170.0))                        # more than the body allows: refused, and the reachable part is said
    assert big["reason"] == "IK_UNREACHABLE" and big["reachable_deg"] < 170 and "column and waist" in big["message"]


def test_the_arm_alone_turns_what_it_can_alone():
    s = body()
    go(s, "left", [0.45, 0.15, 1.05])
    o = s._do_turn({"hand": "left", "axis": [0.0, 0.0, 1.0], "angle_deg": 10.0, "speed_deg_s": 20.0, "max_steps": 4000})
    assert o["status"] == "reached" and s.went["joints"] == s.arm["left"]


def test_a_fixed_bar_in_the_fingers_moves_at_a_held_things_speed_and_regrip_knows_a_knob():
    s = body()
    assert not s.on_fixed("left") and s._held_speed(("left",))[0] == S.FREE_V_MS and RG.has(s, "left") is None
    s.on = {"thumb": 9.0, "index": 0.0, "middle": 12.0}
    assert s.on_fixed("left") and s._held_speed(("left",))[0] == S.HELD_V_MS and RG.has(s, "left") == RG.FIXED
    s.on = {"thumb": 0.0, "index": 8.0, "middle": 12.0}               # fingers behind a bar, no thumb: nothing is gripped
    assert not s.on_fixed("left") and RG.has(s, "left") is None
    s.on, s.gripped = {"thumb": 9.0, "index": 0.0, "middle": 12.0}, lambda side: "vial_1"
    assert not s.on_fixed("left") and RG.has(s, "left") == "vial_1"


def test_regrip_on_a_doors_bar_is_one_grips_turn(monkeypatch):
    s = body()
    go(s, "left", [0.55, 0.05, 1.0])
    s.on = {"thumb": 9.0, "index": 9.0, "middle": 0.0}
    monkeypatch.setattr(RG, "turn", lambda ses, a, t: {"status": "strokes"})
    a = {"hand": "left", "axis": [0.0, 0.0, -1.0], "angle_deg": 20.0, "center": [0.62, 0.55, 1.0], "speed_deg_s": 20.0, "max_steps": 4000, "regrip": True}
    assert s._do_turn(dict(a))["status"] == "reached"                 # the bar comes along with the hand: letting go of it gains nothing
    assert s._do_turn(dict(a, center=s.hand_pose("left")[0].tolist()))["status"] == "strokes"      # a knob stays where it is


# ---- the words
def test_the_state_says_what_is_between_the_fingers():
    v = {"xyz": [0.5, 0.1, 1.0], "quat_xyzw": [0, 0, 0, 1], "opening_m": 0.012, "holding": None, "gripped": None, "between": "its door's grip", "shape": "pinch"}
    st = {"hands": {"left": v, "right": dict(v, between=None)}}
    assert SST.compact_state(st)["hands"]["left"]["between"] == "its door's grip"
    line = SST.state_line(st)
    assert "its door's grip is between its thumb and its fingers" in line and line.count("holding nothing") == 1
    assert SST.in_hand(dict(v, holding="vial_1")) == "holding vial_1"


def test_a_call_says_that_the_bar_left_the_fingers():
    was = {"hands": {"left": {"xyz": [0.5, 0.1, 1.0], "between": "its door's grip"}, "right": {"xyz": [0.4, -0.2, 1.0]}}}
    now = {"hands": {"left": {"xyz": [0.4, 0.1, 1.0]}, "right": {"xyz": [0.4, -0.2, 1.0]}}}
    ses = types.SimpleNamespace(state_now=now, points={}, start={})
    act = {"control": "move", "hand": "left", "xyz": [0.4, 0.1, 1.0]}
    out = SST.StepSession._seen_out(ses, {"control": "move", "status": "reached"}, act, was)
    assert "its door's grip is no longer between the left hand's thumb and its fingers" in SST.say(act, out)
    assert "no longer" not in SST.say(act, SST.StepSession._seen_out(ses, {"control": "move", "status": "reached"}, act, now))
    opened = SST.StepSession._seen_out(ses, {"control": "hand", "status": "reached"}, {"control": "hand", "hand": "left", "shape": "open"}, was)
    assert "slipped" not in opened                                    # it was let go on purpose


def test_a_turn_says_through_which_point_and_a_push_how_much_of_its_line():
    t = {"control": "turn", "hand": "left", "axis": [0, 0, -1], "angle_deg": 80}
    o = {"control": "turn", "status": "reached", "turned_deg": 40.0, "part_deg": 41.0, "axis_off_m": 0.508}
    s = SST.say(dict(t, center=[0.7, 0.5, 0.1]), dict(o))
    assert "through [0.700, 0.500, 0.100], 508 mm from its grip point" in s and "column and waist allow 41 deg" in s and "regrip" not in s
    assert "through its own grip point" in SST.say(t, dict(o, axis_off_m=0.0)) and "regrip was False" in SST.say(t, dict(o, axis_off_m=0.0))
    assert "through its own" not in SST.say(t, dict(o, axis_off_m=0.0, cap_count_deg=30.0, cap_needed_deg=450.0))        # a gripped cap turns about its own middle
    m = SST.say({"control": "move", "hand": "left", "xyz": [0.4, 0.9, 1.0]}, {"control": "move", "status": "stopped", "reason": "end_of_reach", "line_m": [0.21, 0.36],
                                                                             "hands": {"left": {"xyz": [0.4, 0.5, 1.0]}}})
    assert "can follow that straight line for 0.21 of its 0.36 m" in m and "400 mm from the goal" in m


class Leaf:
    """A leaf hinged at [1, 0, 0] about -z: its point p goes along t = axis x (p - hinge)."""
    slide, axis, point = False, np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])

    def toward(self, p, sign):
        t = np.cross(self.axis, np.asarray(p, float) - self.point) * sign
        return t / np.linalg.norm(t)


@pytest.mark.parametrize("push,told", [([30.0, 5.0, 0.0], True), ([3.0, 30.0, 0.0], False), ([3.0, -30.0, 0.0], False), ([2.0, 1.0, 0.0], False)])
def test_a_push_along_the_leaf_says_which_way_it_goes_instead(monkeypatch, push, told):
    """The thumb hooked on a bar pressed 88 N toward the hinge: that turns nothing.  Said only when the push is more than 45 deg off the part's way."""
    from rua.skills import _facts as AF
    from rua.skills import _reward as RW
    from rua.skills.door import facts as DF
    from rua.skills.door import swing as SW
    monkeypatch.setattr(RW, "part_links", lambda *a: ("Door", ("leaf",)))
    monkeypatch.setattr(RW, "_lookups", lambda sess: None)
    monkeypatch.setattr(SW, "on_part", lambda prim, root, links: prim == "leaf")
    monkeypatch.setattr(AF, "way", lambda sess, d: [round(float(c), 2) + 0.0 for c in np.asarray(d, float) / np.linalg.norm(d)])
    c = [{"hand": "right", "prim": "leaf", "at": [0.4, 0.0, 1.0], "f": [-x for x in push]}, {"hand": "left", "prim": "leaf", "at": [0.4, 0.0, 1.0], "f": [500.0, 0.0, 0.0]},
         {"hand": "right", "prim": "bench", "at": [0.4, 0.0, 1.0], "f": [500.0, 0.0, 0.0]}]
    monkeypatch.setattr(RW, "touches_of", lambda sess: lambda: c)
    sess = types.SimpleNamespace(inner=None, reward_mem={}, step={"instrument": "f", "gesture": {"joint": "j"}})
    q = DF.pushed(sess, (Leaf(), "f", "door", 0.5, 0.0), "right")     # asked: back to 0, the value has to go down
    assert bool(q) is told and (not told or (q["n"], q["along"], q["goes"]) == (30, [0.99, 0.16, 0.0], [0.0, -1.0, 0.0]))
    s = SST.say({"control": "move", "hand": "right", "xyz": [0.6, 0.0, 1.0]}, {"control": "move", "status": "stopped", "reason": "contact", "contact_with": "f", "push_off": q or None})
    assert ("presses on it along [+0.99, +0.16, +0.00], and there it can only go along [+0.00, -1.00, +0.00] or back" in s) is told


@pytest.mark.parametrize("thumb,finger,on,said", [
    ([0.0, 6.0, 0.0], [0.0, -5.0, 0.0], ("its door, edge, 53 mm from the grip's middle", "its door's grip"), "its door's grip with the leaf's edge"),       # clamped: bar at the fingers, edge at the thumb
    ([0.0, 6.0, 0.0], [0.0, -5.0, 0.0], ("its door's grip", "its door, outer side, 40 mm from the grip's middle (a push on it there moves it)"), "its door's grip with the leaf's outer side"),
    ([0.0, 6.0, 0.0], [0.0, -5.0, 0.0], ("its door's grip", "its door's grip"), "its door's grip"),
    ([0.0, 6.0, 0.0], [5.0, 0.0, 0.0], ("its door, edge, 53 mm from the grip's middle", "its door's grip"), None),                                         # across each other: two touches, no hold
    ([0.0, 6.0, 0.0], [0.0, 5.0, 0.0], ("its door, edge, 53 mm from the grip's middle", "its door's grip"), None),                                         # both pushed the same way
    ([0.0, 6.0, 0.0], [0.0, -5.0, 0.0], ("its door, edge, 53 mm from the grip's middle", "its door, edge, 20 mm from the grip's middle"), None)])
def test_a_bar_and_the_leafs_edge_between_thumb_and_fingers(monkeypatch, thumb, finger, on, said):
    """12-22 21:28, the training's talks after its restart: fingers behind the bar and the thumb on the edge beside it still read "holding nothing"."""
    from rua.skills import _reward as RW
    from rua.skills.door import facts as DF
    from rua.skills.door import swing as SW
    monkeypatch.setattr(RW, "part_links", lambda *a: ("Door", ("leaf",)))
    monkeypatch.setattr(RW, "_lookups", lambda sess: None)
    monkeypatch.setattr(SW, "on_part", lambda prim, root, links: prim == "leaf")
    monkeypatch.setattr(DF, "moving", lambda sess: (Leaf(), "cab", "door", 0.1, 1.5))
    monkeypatch.setattr(DF, "met", lambda sess, p, m=None: on[int(p[0])])
    c = [{"hand": "left", "prim": "leaf", "link": "left_hand_thumb_2_link", "n": 6.0, "at": [0, 0, 1.0], "f": thumb}, {"hand": "left", "prim": "leaf", "link": "left_hand_index_1_link", "n": 5.0, "at": [1, 0, 1.0], "f": finger},
         {"hand": "right", "prim": "leaf", "link": "right_hand_thumb_2_link", "n": 6.0, "at": [0, 0, 1.0], "f": thumb}]
    monkeypatch.setattr(RW, "touches_of", lambda sess: lambda: c)
    sess = types.SimpleNamespace(inner=None, reward_mem={}, step={"instrument": "cab", "gesture": {"joint": "j"}, "verb_class": "door"})
    assert DF.between(sess) == ({"left": said} if said else {})
    assert DF.on_hands(sess)["right"] == {"one_side": ["thumb", "its door's grip"]} if on[0] == "its door's grip" else "right" not in DF.on_hands(sess)
    r = DF.after_call(sess, 0.1, {"control": "hand", "hand": "left", "status": "stopped", "fingers_stopped": {"thumb": True, "index": True, "middle": True}})
    assert r.get("between") == said
    line = SST.say({"control": "hand", "hand": "left", "shape": "power", "value": -1}, {"control": "hand", "hand": "left", "status": "stopped", "reason": "contact", "measured_opening_m": 0.057,
                                                                                    "fingers_stopped": {"thumb": True, "index": True, "middle": True}, "holding": None, **r})
    assert (f"{said} is between its thumb and its fingers" in line) is bool(said) and ("holding nothing" in line) is (not said)


@pytest.mark.parametrize("after,words", [
    ({"one_side": ["fingers", "its door's grip"]}, ("its door's grip: the left hand's fingers still press on it, its thumb no longer", "its fingers on its door's grip, its thumb not")),
    ({"one_side": ["thumb", "its door's grip"]}, ("its door's grip: the left hand's thumb still presses on it, its fingers no longer", "its thumb on its door's grip, its fingers not")),
    ({}, ("its door's grip is no longer between the left hand's thumb and its fingers", "holding nothing"))])
def test_a_bar_that_one_side_still_presses_on_did_not_slip_out(after, words):
    """12-22 21:50: 4 of 16 pulls ended with the bar still in the hand and one side of it pressing; the text read as if it had left."""
    was = {"hands": {"left": {"xyz": [0.6, 0.1, 1.0], "between": "its door's grip", "shape": "pinch"}, "right": {"xyz": [0.4, -0.2, 1.0]}}}
    now = {"hands": {"left": dict({"xyz": [0.5, 0.1, 1.0], "quat_xyzw": [0, 0, 0, 1], "opening_m": 0.02, "holding": None, "gripped": None, "shape": "pinch"}, **after), "right": {"xyz": [0.4, -0.2, 1.0]}}}
    act = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 1.0]}
    me = types.SimpleNamespace(state_now=now, points={}, start={})
    out = SST.StepSession._seen_out(me, dict(act, status="reached"), act, was)
    assert words[0] in SST.say(act, out) and words[1] in SST.in_hand(SST.compact_state(now)["hands"]["left"])


def test_a_hinged_door_says_where_its_grip_runs():
    """The straight line from shut to open leaves the arc: 40 deg off at the start, r (1 - cos(a / 2)) inside it in the middle."""
    from rua.skills import _facts as AF
    P, r = np.array([1.0, 0.0, 1.0]), 0.5
    at = lambda v: P + r * np.array([-math.sin(v), math.cos(v), 0.0])
    sess = types.SimpleNamespace()
    AF_at = AF.at
    try:
        AF.at = lambda s, p: str([round(float(c), 3) + 0.0 for c in p])
        t = AF.arc_text(sess, {"type": "revolute", "at": at}, 0.0, math.radians(90.0), r)
        assert "at 45 deg it is at [0.646, 0.354, 1.0]" in t and "passes 146 mm inside this arc" in t and t.count(" it is at ") == 3
        assert AF.arc_text(sess, {"type": "revolute", "at": at}, 0.0, math.radians(20.0), r) == "" and AF.arc_text(sess, {"type": "prismatic", "at": at}, 0.0, 0.4, None) == ""
    finally:
        AF.at = AF_at


class _Host:
    """The few things rua/skills/door/along.py asks of the host: frames (the action frame is the lab turned by 90 deg here), the hands, the turn's own limits."""
    def __init__(self, hand, held="its door's grip"):
        self.p, self.held, self.did, self.bs, self.ad = np.asarray(hand, float), held, [], None, self
        self.step = {"verb_class": "door"}

    def _o0(self):
        return np.array([0.0, 10.0, 0.0])

    def to_action(self, bs, p):
        q = np.asarray(p, float) - self._o0()
        return np.array([-q[1], q[0], q[2]])

    def observe(self, bs):
        return {"hands": {"left": {"xyz": list(self.p)}, "right": {"xyz": [0.0, 0.0, 1.0]}}}

    def validate_action(self, a):
        return dict(a, speed_deg_s=20.0)

    def do(self, a, reach=None):
        self.did.append(a)
        if a["control"] == "turn":
            if reach is not None and abs(a["angle_deg"]) > reach:
                return {"control": "turn", "status": "refused", "reason": "IK_UNREACHABLE", "reachable_deg": math.copysign(reach, a["angle_deg"])}
            c, w = np.array(a["center"]), math.radians(a["angle_deg"]) * a["axis"][2]
            d = self.p - c
            self.p = c + np.array([math.cos(w) * d[0] - math.sin(w) * d[1], math.sin(w) * d[0] + math.cos(w) * d[1], d[2]])
            return {"control": "turn", "status": "reached", "reason": None, "turned_deg": a["angle_deg"], "axis_off_m": 0.5}
        return {"control": a["control"], "status": "reached", "reason": None}


@pytest.fixture
def arc(monkeypatch):
    from rua.skills.door import along
    from rua.skills.door import facts as DF
    monkeypatch.setenv("HOST2_PULL_ARC", "1")
    monkeypatch.setattr(DF, "moving", lambda sess: (Leaf(), "cab", "door", 0.0, 1.5))
    monkeypatch.setattr(DF, "between", lambda sess: {"left": sess.held} if sess.held else {})
    return along


def test_a_hand_on_a_doors_bar_goes_round_the_hinge(arc):
    """The hinge at [1, 0] of the lab about -z is [0, 1] about -z of this action frame; the bar 0.5 m from it."""
    h = _Host([0.5, 1.0, 1.1])
    a = {"control": "move", "hand": "left", "xyz": [0.06, 0.7, 1.1], "push_n": 20.0}       # the bar's place at 90 deg, but short of the arc
    out = arc.run(h, a, arc.turn_for(h, a), h.do)
    t = h.did[-1]
    assert t["control"] == "turn" and t["center"] == [0.0, 1.0, 1.1] and t["axis"] == [0.0, 0.0, -1.0] and t["push_n"] == 20.0 and abs(t["angle_deg"] - 78.7) < 0.1
    assert out["control"] == "move" and (out["status"], out["reason"]) == ("stopped", "held_part") and out["went_as"]["angle_deg"] == t["angle_deg"]
    s = SST.say(a, dict(out, hands={"left": {"xyz": list(h.p)}}))
    assert s.startswith("move(left -> [0.060, 0.700, 1.100]") and "goes round a hinge" in s and "turned 79 deg" in s and "194 mm from the goal" in s and "holding nothing" not in s


def test_it_goes_as_far_as_the_joints_allow(arc):
    h = _Host([0.5, 1.0, 1.1])
    a = {"control": "move", "hand": "left", "xyz": [0.0, 0.5, 1.1]}
    out = arc.run(h, a, arc.turn_for(h, a), lambda x: h.do(x, reach=30.0))
    assert [x["angle_deg"] for x in h.did] == [90.0, 29.1] and h.did[-1]["push_n"] == arc.PUSH_N and out["went_as"]["of_deg"] == 90.0
    assert "the joints allow 29.1 deg of the 90 deg" in SST.say(a, out)


def test_an_arm_without_room_on_the_arc_goes_straight_and_says_so(arc):
    h = _Host([0.5, 1.0, 1.1])
    a = {"control": "move", "hand": "left", "xyz": [0.0, 0.5, 1.1]}
    out = arc.run(h, a, arc.turn_for(h, a), lambda x: h.do(x, reach=2.0))
    assert h.did[-1] == a and out["arc_only_deg"] == 2.0 and "went_as" not in out
    t = SST.say(a, out)
    assert t.startswith("move(left -> [0.000, 0.500, 1.100]") and t.endswith("of that arc the left arm's joints allow 2 deg from there, so it was moved straight")


def test_without_the_switch_the_second_refusal_ends_in_the_straight_line(arc, monkeypatch):
    monkeypatch.setenv("HOST2_ARC_RETRY", "0")
    h, allowed = _Host([0.5, 1.0, 1.1]), [25.8, 19.6]
    a = {"control": "move", "hand": "left", "xyz": [0.0, 0.5, 1.1]}
    out = arc.run(h, a, arc.turn_for(h, a), lambda x: h.do(x, reach=allowed.pop(0) if allowed else None))
    assert [x.get("angle_deg") for x in h.did] == [90.0, 25.0, None] and h.did[-1] == a and "went_as" not in out and "arc_only_deg" not in out


def test_a_shorter_turn_that_is_refused_too_is_asked_again(arc, monkeypatch):
    """12-22 23:58, the fridge: 25.8 of 81.2 deg, then 19.6 of 25.0 when planned anew."""
    monkeypatch.setenv("HOST2_ARC_RETRY", "1")
    h, allowed = _Host([0.5, 1.0, 1.1]), [25.8, 19.6, 19.6]
    a = {"control": "move", "hand": "left", "xyz": [0.0, 0.5, 1.1]}
    out = arc.run(h, a, arc.turn_for(h, a), lambda x: h.do(x, reach=allowed.pop(0)))
    assert [x["angle_deg"] for x in h.did] == [90.0, 25.0, 17.6] and out["went_as"]["angle_deg"] == 17.6 and out["reason"] == "held_part"


def test_a_leaf_held_at_its_edge_goes_round_as_a_bar_does(arc):
    h = _Host([0.5, 1.0, 1.1], "the leaf of its door")
    a = {"control": "move", "hand": "left", "xyz": [0.0, 0.5, 1.1]}
    out = arc.run(h, a, arc.turn_for(h, a), h.do)
    assert h.did[-1]["control"] == "turn" and out["went_as"]["angle_deg"] == 90.0


@pytest.mark.parametrize("held,goal,why", [
    (None, [0.1, 0.5, 1.1], "the bar is not in the hand"), ("its door's grip", [0.5, 0.99, 1.1], "too short a way"), ("its door's grip", [0.5, 1.0, 1.5], "straight up: it wants to go elsewhere")])
def test_any_other_move_is_the_move_that_was_asked(arc, held, goal, why):
    h = _Host([0.5, 1.0, 1.1], held)
    a = {"control": "move", "hand": "left", "xyz": goal}
    assert arc.turn_for(h, a) is None and arc.run(h, a, None, h.do) == {"control": "move", "status": "reached", "reason": None} and h.did == [a], why


def test_the_switch_leaves_moves_as_they_were(arc, monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import manual as MAN
    h = _Host([0.5, 1.0, 1.1])
    a = {"control": "move", "hand": "left", "xyz": [0.1, 0.5, 1.1]}
    assert "held_part" in MAN.short("door")["controls"]["move"] and "held_part" not in MAN.short("pick")["controls"]["move"]
    monkeypatch.setenv("HOST2_PULL_ARC", "0")
    assert arc.turn_for(h, a) is None and "held_part" not in MAN.short("door")["controls"]["move"]


def test_a_hook_with_a_value_is_a_hook():
    from rua.bodies._twohand import contract
    a, notes = {"control": "hand", "hand": "left", "shape": "hook", "value": 1.0}, []
    with pytest.raises(contract.ContractError) as e:
        contract.validate_action(a, S.SPEC)
    assert HW.fit(a, e.value, notes) and "value" not in a and "no opening to set" in notes[0]
    assert contract.validate_action(a, S.SPEC)["shape"] == "hook"


def test_the_manual_says_so():
    from rua.bodies.unitree_g1d_dex3 import manual as MAN
    assert "column and waist where the arm alone does not get round" in MAN.CONTROLS_SHORT["turn"] and "a knob or a wheel" in MAN.CONTROLS_SHORT["turn"]
    assert "keeps to the straight line" in MAN.WAYS_SHORT[True] and math.pi


def test_a_knob_says_how_a_hand_gets_round_it(monkeypatch):
    """12-22: 67 of the 85 hand poses the 27B tried at a regulator's knob touch the regulator at every opening; the line names the poses that do not."""
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF
    monkeypatch.setattr(AF, "closing", lambda s: types.SimpleNamespace(of_hand=lambda p, h: [0.0, 0.0, 0.0], grip_from_point=lambda k: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(AF, "shape_points", lambda s: {"pinch": [0.0, 0.0, 0.0], "power": [0.0, 0.0, 0.0]})
    asked = []

    def openings(bs, h, poses):
        fwd = np.asarray(poses["pinch"][1], float)[:, 0]                       # the hand frame's x: along the fingers
        asked.append((h, [round(float(c)) for c in fwd]))
        return {"pinch": [0.075, 0.126] if abs(fwd[1]) > 0.9 else [], "power": []}
    sess = types.SimpleNamespace(bs=None, _o0=lambda: [0.0, 0.0, 0.0], ad=types.SimpleNamespace(hands=lambda bs: ("left", "right"), openings=openings, to_action=lambda bs, p: p))
    L = DF.fits_at(sess, np.array([0.4, 0.0, 1.5]), "the knob's middle", (("forward", "left"), ("forward", "down"), ("left", "forward"), ("right", "forward")))
    assert len(L) == 1 and len(asked) == 8
    a, b = L[0].split("Turned so it does touch something, however far open: ")
    assert a.startswith("With its grip point at the knob's middle a hand touches nothing else there when it is turned so: ") and "fingers left or right, palm forward (left or right hand): pinch open 75 to 126 mm" in a
    assert "fingers forward, palm left" in b and "fingers forward, palm down" in b and "palm forward" not in b


def test_the_knob_and_the_wheel_ask_for_that_line():
    import inspect

    from rua.skills.regulator import facts as RF
    from rua.skills.valve import facts as VF
    assert "fits_at, sess, p, \"the knob's middle\"" in inspect.getsource(RF.short_facts) and "_fits, sess, args[0]" in inspect.getsource(VF.short_facts)
    none = types.SimpleNamespace(inner=types.SimpleNamespace(scene=types.SimpleNamespace(cylinders={})))
    assert VF._fits(none, "cyl_x") == []


def test_a_leaf_without_a_grip_says_once_which_hand_has_room_at_its_edge():
    """12-22 22:30: the popped oven door (lab 1): pinched at its edge with the fingers 55 mm open it went 38 -> 82 -> 88 deg in two plain moves; the 27B came with the hand wide open."""
    from rua.skills.door import facts as DF
    d = {"goes": [-0.98, 0.18, 0.0], "edge": [0.51, -0.095, 1.098], "gap_mm": 53.0, "side": "inner", "there": [], "hands": [],
         "fits": ["With its grip point at that free edge a hand touches nothing else there when it is turned so: fingers forward, palm left (right hand): pinch open 55 mm (value -0.13)."]}
    t = DF.now_text(d)
    assert "now: no hand; with its grip point at that free edge a hand touches nothing else there" in t and "(value -0.13)" in t and ".;" not in t
    assert "grip point at that free edge" not in DF.now_text({k: v for k, v in d.items() if k != "fits"})
    assert set(DF.EDGE) <= set(DF.FITS) and DF.EDGE_MM > DF.OPEN_MM



def test_boxes_of_a_part_stand_right_about_the_joints_own_line():
    """12-23: the gas cabinet's joint line is 60 mm from the described one; boxes turned about the described line + off_line = boxes turned about the joint's."""
    from rua.skills import _facts as AF

    def turn(p, c, k, x):
        r = p - c
        return c + r * math.cos(x) + np.cross(k, r) * math.sin(x) + k * float(k @ r) * (1 - math.cos(x))
    k, described, d = np.array([0.0, 0.0, -1.0]), np.array([0.575, 6.678, 0.1]), np.array([0.06, 0.0, 0.0])
    p = np.array([0.605, 6.988, 1.05])
    for x in (0.0, 0.5, 0.9, 1.571):
        assert np.allclose(turn(p, described, k, x) + AF.off_line(d, k, x), turn(p, described + d, k, x))
    assert abs(1e3 * float(np.linalg.norm(AF.off_line(d, k, math.radians(52.1)))) - 52.7) < 0.1


def test_the_joints_own_line_is_asked_for_only_with_the_switch(monkeypatch):
    from rua.skills import _facts as AF
    monkeypatch.setenv("HOST2_TRUE_HINGE", "0")
    assert not AF.hinge_off(None, "gas_cabinet_flammable", "door_left_joint").any()
    monkeypatch.setenv("HOST2_TRUE_HINGE", "1")
    assert not AF.hinge_off(None, "gas_cabinet_flammable", "door_left_joint").any()      # no scene: as described


def test_the_waiting_room_is_narrower_only_when_asked():
    """12-23 01:17: the glassware cabinet's leaf, reckoned where it really stands, ends 6 mm inside the 3 cm past the fingertips; the only other place was out of the arm's reach."""
    from rua.skills.door import swing as SW

    leaf = (np.array([0.45, 0.33 - 0.275, 1.0]), np.eye(3), np.array([0.01, 0.275, 0.8]))
    part = SW.Part("hinge", np.array([0.45, 0.33, 1.0]), np.array([0.0, 0.0, -1.0]), [leaf], v0=0.0, shut=0.0, friction=6.0)
    rel = lambda p, to, b: np.asarray(p, float) + np.array([b, -to, 0.0])
    a = (part, np.pi / 2, 0.0, rel, lambda n: n, [(0.22, 0.25, 1.15), (0.22, -0.25, 1.15)], lambda p: np.hypot(p[:, 0], p[:, 1]) < 0.95,
         [round(0.05 * i, 2) for i in range(-16, 17)], [round(0.05 * i, 2) for i in range(15)])
    old, near = SW.pushing_side(*a), SW.pushing_side(*a, wait=SW.WAIT_TRUE_M)
    assert old and old == SW.pushing_side(*a, wait=SW.WAIT_M) and set(old) <= set(near)
    assert SW.WAIT_TRUE_M[1:] == SW.WAIT_M[1:] and SW.WAIT_TRUE_M[0][1] == 0.32
