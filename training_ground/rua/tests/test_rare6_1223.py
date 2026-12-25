"""the parts that need no simulator: HOST2_REG_SET (the helper leaves a regulator's knob where its verb wants it), HOST2_TUBE_HELD (a tube end only pressed on is not "holding"),
HOST2_RARE_FACTS (what is told of a swirl, a connect, a disconnect), HOST2_TUBE_STAND, and the held starts of these three classes.  0 / not named = as before."""
import math
import sys
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C, manual as M, nearstart as BODY, spec as S
from rua.host2 import step_session as SS
from rua.host2.labtask import assist as A, heldstart as HS, nearstart as NS2, stand_clear as ST2, stands as SD
from rua.rl_lab import nearstart as NR
from rua.skills import _now as NW, _rare as RA
from rua.tests.test_bodies3_1222 import _judge
from rua.tests.test_held_pair_1223 import ses, TURN
from rua.tests import needs

NS = types.SimpleNamespace
SPECS = [{"verb_class": "regulator", "args": ["cyl_a", "10bar"]}, {"verb_class": "valve", "args": ["cyl_a", "open"]}]


# ------------------------------------------------------------------------------------------------ the regulator's knob
def test_the_helper_sets_the_knob_only_with_its_switch(monkeypatch):
    monkeypatch.delenv("HOST2_REG_SET", raising=False)
    n = A.net(SPECS)
    assert "regs" not in n and n["commit_only"] == 1
    monkeypatch.setenv("HOST2_REG_SET", "1")
    n = A.net(SPECS)
    assert n["regs"] == {"cyl_a": True} and n["commit_only"] == 0 and n["valves"] == {"cyl_a": True}
    n = A.net(SPECS + [{"verb_class": "regulator", "item": "cyl_a", "target": "0bar"}])          # the last one counts; a row without args names item and target
    assert n["regs"] == {"cyl_a": False}
    assert A.net([{"verb_class": "regulator", "args": []}])["commit_only"] == 1                       # names no cylinder: as before


@pytest.mark.parametrize("was,up,now", [(0.0, True, 90.0), (15.0, True, 90.0), (300.0, True, 300.0), (90.0, False, 0.0), (0.2, False, 0.2)])
def test_up_is_a_quarter_turn_at_least_and_0_bar_is_backed_off(monkeypatch, was, up, now):
    from rua.skills.regulator import state as RS

    q = {"v": math.radians(was)}
    CVH = NS(JOINTS={"knob": "regulator_knob_joint"}, TURN_MIN_FRAC=0.8, art_name=lambda c: "valvehead_" + c, joint_value=lambda inner, c, part: q["v"] if c == "cyl_a" and part == "knob" else None)
    monkeypatch.setattr(RS, "_cvh", lambda: CVH)
    art = NS(find_joints=lambda names: ([1], names), write_joint_velocity_to_sim_index=lambda velocity, joint_ids, env_ids: None,
             write_joint_position_to_sim_index=lambda position, joint_ids, env_ids: q.update(v=float(position[0, 0])))
    inner = NS(env=NS(scene={"valvehead_cyl_a": art}, device="cpu"))
    r = RS.set_start(inner, "cyl_a", up)
    assert r["value_deg"] == pytest.approx(now, abs=0.05) and r["up"] is up
    assert RS.set_start(inner, "cyl_b", up).get("missing")
    need = 0.8 * 90.0                                                                                 # what the judge wants of the next "0 bar"
    assert not up or r["value_deg"] >= need


# ------------------------------------------------------------------------------------------------ in the hand, or only pressed on
def test_a_tube_end_is_told_held_only_when_the_judge_has_it(monkeypatch):
    j, _pas, bs = _judge(monkeypatch)
    assert j.pressed("right", "stub_a", 0.012) == {"thing": "stub_a", "open_mm": 12, "from_mm": 1.7, "to_mm": 4.7}
    assert j.pressed("right", "stub_a", 0.0031) is None and j.pressed("right", "beaker", 0.012) is None and j.pressed("right", None, 0.012) is None
    j.in_hand["right"] = "stub_a"
    assert j.pressed("right", "stub_a", 0.012) is None                                                # held already: the opening may flicker
    said = SS.in_hand({"holding": None, "gripped": "stub_a", "pressed": {"thing": "stub_a", "open_mm": 12, "from_mm": 1.7, "to_mm": 4.7}})
    assert "not held" in said and "12 mm" in said and SS.in_hand({"holding": "stub_a"}) == "holding stub_a"


# ------------------------------------------------------------------------------------------------ what is told
def test_the_text_is_as_before_without_the_switch(monkeypatch):
    monkeypatch.delenv("HOST2_RARE_FACTS", raising=False)
    assert RA.now_connect(NS(plug=NS(in_hand={})), None, "i:in") == {} and RA.now_disconnect(NS(plug=NS(in_hand={})), "stub_a", {"held": True}) == {}
    assert M.points("connect")["nip"] == M.points("pick")["nip"] == C.grip_from_point("nip")
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    assert M.points("connect")["nip"] == M.points("disconnect")["nip"] == list(C.SHUT_AT["nip"]) and M.points("pick")["nip"] == C.grip_from_point("nip")


def test_least_openings_are_the_measured_tables_ends():
    e = C.ends_at()
    assert e == {k: round(1e3 * S.SHAPES[k]["aperture"][-1][1], 1) for k in ("power", "pinch", "tip", "nip")} and e["nip"] < 3.2 < e["tip"]


def test_the_hands_place_with_the_nut_on_the_port(monkeypatch):
    """A tube end that stands in a hand (upright) and has to lie along -x: the named place and turn put its nut on the port and its axis on the port's direction."""
    from rua.host2 import hand_words as HW

    q = HW.quat([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    nut, grip, goal, out = np.array([0.5, 0.1, 1.0]), np.array([0.5, 0.1, 1.036]), [0.7, -0.1, 1.3], np.array([-1.0, 0.0, 0.0])
    plug = NS(in_hand={"right": "stub_a"}, stub_pose=lambda n: (nut, [0.0, 0.0, 1.0]), PAS=NS(SPEC=NS(STUB={"nut_len_m": 0.0119, "tube_len_m": 0.06})))
    from rua.skills import _facts as F
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [float(c) for c in grip])
    sess = NS(ad=NS(observe=lambda bs: {"hands": {"right": {"quat_xyzw": q}}}), bs=None)
    s = RA._hand_place(sess, plug, "stub_a", goal, out, "it sits on the port")
    x = np.array([float(c) for c in s.split("right hand at [")[1].split("]")[0].split(",")])
    ypr = [float(c) for c in s.split("ypr [")[1].split("]")[0].split(",")]
    R = np.array(HW.rot(HW.quat([list(r) for r in np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], float)])))
    cy, sy, cp, sp, cr, sr = (f(math.radians(a)) for a in ypr for f in (math.cos, math.sin))
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    assert np.allclose(R @ [0, 0, 1], out, atol=0.03) and np.allclose(x + R @ (nut - grip), goal, atol=2e-3)
    assert "turned as now" in RA._hand_place(sess, plug, "stub_a", goal, [0.0, 0.0, 1.0], "it comes to its rest place")
    assert RA._hand_place(sess, NS(in_hand={}), "stub_a", goal, out, "x") == ""


def _in_hand(monkeypatch, err):
    from rua.skills import _facts as F
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.440, 0.078, 1.289])
    T = {"axial_m": 0.002, "lateral_m": 0.0015, "angle_deg": 5.0}
    PAS = NS(SPEC=NS(STUB={"nut_len_m": 0.0119, "tube_len_m": 0.06}, SEAT_TOL=T), UNSEAT_M=0.020, seat_error=lambda ex, n, p: err, _state=lambda ex: {},
             seated_ok=lambda e: abs(e["along_m"]) <= T["axial_m"] and e["across_m"] <= T["lateral_m"] and e["angle_deg"] <= T["angle_deg"])
    plug = NS(in_hand={"left": "stub_a"}, inner=None, PAS=PAS, homes={"stub_a": {"home": [0.44, 0.0, 0.9]}}, port=lambda p: ([0.556, 0.075, 1.288], [-1.0, 0.0, 0.0]),
              stub_pose=lambda n: ([0.476, 0.075, 1.288], [-1.0, 0.0, 0.0]))
    return NS(plug=plug, ad=NS(observe=lambda bs: {"hands": {"left": {"quat_xyzw": (0.0, 0.0, 0.0, 1.0)}}}), bs=None)


def test_with_a_tube_end_in_the_hand_the_hands_place_comes_first(monkeypatch):
    """The served model sent the hand itself to the port point (5 of 5 replies) as long as the hand's place stood last, and to its place (5 of 5) with it first."""
    d = RA.now_connect(_in_hand(monkeypatch, {"along_m": 0.0797, "across_m": 0.0001, "angle_deg": 0.1}), "stub_a", "i:in")
    s = NW._t_connect({"ports": {"i:in": False}, "held": "stub_a", "at": [0.1, 0.2, 0.3], "to_port_mm": 80.0, **d})
    assert s.startswith("ports: i:in open; stub_a in the left hand, its nut's face 36 mm from that hand's grip point: that face lies on the port point with the left hand at [0.520, 0.078, 1.289], turned as now; now it is 80 mm out")
    assert s.endswith("the tube 0.1 deg off its outward direction (limit 5)") and s.count("[") == 1
    d = RA.now_connect(_in_hand(monkeypatch, {"along_m": 0.0005, "across_m": 0.0001, "angle_deg": 0.1}), "stub_a", "i:in")
    assert d["line"].endswith("the port takes it when the hand opens now") and "with the left hand" not in d["line"]


def test_a_tube_end_that_fell_is_told_with_how_it_stood_when_let_go(monkeypatch):
    """(run4, slot 54 k 143): dropped before the port, 11 turns with "ports: .. open" and nothing else."""
    sess = _in_hand(monkeypatch, {})
    p = sess.plug
    p.in_hand, p.events, sess.ad = {}, [{"event": "open", "stub": "stub_a", "let_go": True, "hand": "left", "stood": {"along_m": 0.041, "across_m": 0.0032, "angle_deg": 6.4}}], NS(HANDS=())
    monkeypatch.setattr(RA, "_near", lambda *a: "")
    say = lambda: NW._t_connect({"ports": {"i:in": False}, "held": None, **RA.now_connect(sess, None, "i:in")})     # noqa: E731
    monkeypatch.delenv("HOST2_RARE_SAYS", raising=False)
    assert say() == "ports: i:in open"
    monkeypatch.setenv("HOST2_RARE_SAYS", "1")
    s = say()
    assert "; stub_a is on no port and in no hand, 397 mm from its rest place: its nut's face at [0.476, 0.075, 1.288], the middle of its free tube at [0.440, 0.075, 1.288], the tube 90 deg from pointing straight up" in s
    assert s.endswith("when the left hand let it go, that face was 41 mm out from the port along its line (limit 2.0), 3.2 mm beside that line (limit 1.5), the tube 6.4 deg off its outward direction (limit 5)")
    p.homes["stub_a"]["home"] = [0.476, 0.075, 1.28]                              # at its rest place: nothing to say
    assert say() == "ports: i:in open"


def _knob(monkeypatch, on_at, opens=lambda h, R: [0.06, 0.09]):
    """A knob's facts on a stand-in hand: on_at(hand, R, front) -> what thumb and fingers end on."""
    from rua.skills import _facts as F
    monkeypatch.setenv("HOST2_KNOB_HOLDS", "1")
    monkeypatch.setattr(F, "at", lambda s, p: [0.43, 0.0, 1.559])
    monkeypatch.setattr(F, "way", lambda s, d, k=2: [-1.0, 0.0, 0.0])
    monkeypatch.setattr(F, "closing", lambda s: NS(of_hand=lambda g, h: [0.0, 0.0, 0.0], grip_from_point=lambda s_: None))
    monkeypatch.setattr(F, "shape_points", lambda s: {"pinch": [0, 0, 0], "power": [0, 0, 0]})
    name = lambda v: dict(zip(("thumb", "index", "middle"), v))                                                      # noqa: E731
    ad = NS(hands=lambda bs=None: ("left", "right"), openings=lambda bs, h, P: {"pinch": opens(h, np.asarray(P["pinch"][1]))},
            closes_on=lambda bs, h, s, R, c, ax, g, fr, part: [name(on_at(h, np.asarray(R), y)) for y in fr])
    return NS(ad=ad, bs=None)


def test_a_knob_is_told_with_the_ways_that_end_on_it_alone(monkeypatch):
    """the clear ways at the knob's middle all close on the body behind it; the place out in front and the turn that do not are named."""
    from rua.skills.regulator import holds as HO

    def ends(h, R, y):
        if R[2, 0] > 0.9 and R[0, 0] < 0.1 and y > 0.012:                                                            # fingers straight up: 15 mm and more in front
            return "it", "it", None
        return ("it", "/x/valve", "/x/valve") if R[0, 0] > 0.9 else ("/x/valve", "it", "it")
    L = HO.lines(_knob(monkeypatch, ends), None, None)
    assert "grip point 15 to 35 mm out in front of the knob's middle (25 mm: [0.405, 0.0, 1.559]), pinch open 60 to 90 mm, turned fingers up, palm forward (left or right hand) (looked at:" in L[0]
    assert "yaw_deg" not in L[0] and L[1].startswith("Closed with the fingers pointing forward (palm up, down, left, right; pinch or power,") and L[1].endswith("which stands still.")
    assert HO.lines(_knob(monkeypatch, ends, lambda h, R: []), None, None)[0].startswith("No way was found")      # the arm does not get there
    s, asked = _knob(monkeypatch, ends), []
    s.ad.follows = lambda bs, h, x, R, c, ax, d: asked.append(d) or (0.0 if h == "right" else 90.0)                  # live, the hydrogen knob: the right hand's hold is on the knob, its turn is refused
    assert "turned fingers up, palm forward (left hand: 90 deg) (looked at:" in HO.lines(s, None, None, True)[0] and set(asked) == {-90.0}
    assert "goes round" not in L[0]                                                                                    # a body that cannot say how far says nothing of it
    s.ad.follows = lambda bs, h, x, R, c, ax, d: asked.append(d) or (75.0 if h == "right" else 90.0)                 # the step asks 72, so the degrees are said and not the least of them
    L = HO.lines(s, None, None, True)
    assert "so far as said with each hand (looked at to 90 deg): grip point" in L[0] and "palm forward (left hand: 90 deg; right hand: 75 deg) (looked at:" in L[0]
    s.ad.follows = lambda bs, h, x, R, c, ax, d: asked.append(d) or (52.0 if h == "right" else 90.0)                                       # one goes far enough: the shorter one is left out ..
    assert "palm forward (left hand: 90 deg) (looked at:" in HO.lines(s, None, None, True)[0]
    s.ad.follows = lambda bs, h, x, R, c, ax, d: asked.append(d) or (52.0 if h == "right" else 47.0)                                       # .. none does: both, with their degrees
    assert "palm forward (left hand: 47 deg; right hand: 52 deg) (looked at:" in HO.lines(s, None, None, True)[0]
    asked.clear(), HO.lines(s, None, None, False)
    assert set(asked) == {90.0}
    monkeypatch.setenv("HOST2_KNOB_HOLDS", "0")
    assert HO.lines(_knob(monkeypatch, ends), None, None) is not None                                               # (the switch was set again by the stand-in)
    monkeypatch.setenv("HOST2_KNOB_HOLDS", "0")
    assert not HO.on()


def test_a_knobs_place_is_a_run_of_two_at_least_and_nothing_else_touched():
    from rua.skills.regulator import holds as HO
    it, no = {"thumb": "it", "index": "it", "middle": None}, {"thumb": "it", "index": "it", "middle": "/x/valve"}
    assert HO.places([no, it, no, it, it, it, no, it]) == (0.015, 0.025) and HO.places([no, it, no]) is None and HO.places([]) is None
    R = HO.turned([-1.0, 0.0, 0.0], 90.0, 20.0)                                                                    # up and 20 deg toward the thing, the palm to it
    assert np.allclose(R[:, 0], [math.sin(math.radians(20)), 0.0, math.cos(math.radians(20))]) and np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) > 0.99 and R[0, 2] < -0.9


def test_the_state_has_the_tube_end_the_judge_has(monkeypatch):
    from rua.host2 import step_session as SST
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    plug, h = NS(in_hand={"left": "stub_a"}), {"left": {"xyz": [0, 0, 1], "opening_m": 0.005, "holding": None, "gripped": None, "at_grip": "stub_a", "at_grip_of": {}}, "right": {"holding": None}}
    for on, said in (("0", "holding nothing"), ("1", "holding stub_a")):
        monkeypatch.setenv("HOST2_RARE_SAYS", on)
        hands = {k: dict(v) for k, v in h.items()}
        RA.judge_has(plug, hands)
        assert SST.in_hand(hands["left"]).startswith(said) and hands["right"]["holding"] is None
    RA.judge_has(None, h)


def test_the_target_line_of_a_disconnect(monkeypatch):
    s = NW._t_disconnect({"ends": {"stub_a": {"seated": False, "out_mm": 113.0, "held": True, "off_mm": 58.0, "more": "; it comes to its rest place with .."}}})
    assert s.startswith("stub_a: off its port, drawn out 113 mm, in the hand") and s.endswith("it comes to its rest place with ..")
    sess = _in_hand(monkeypatch, {})
    assert "seated" not in RA.now_disconnect(sess, "stub_a", {"held": True, "out_mm": 5.0}) and RA.now_disconnect(sess, "stub_a", {"held": True, "out_mm": 113.0})["seated"] is False


# ------------------------------------------------------------------------------------------------ where it begins
def test_the_parrs_gas_line_begins_where_a_hand_did_it(monkeypatch):
    f = lambda cls: SD.find("unitree_g1d_dex3", cls, "x", "parr_4591_vessel:gas_in", "l6_lab5_parr_hydrogenation")     # noqa: E731
    monkeypatch.delenv("HOST2_TUBE_STAND", raising=False)
    assert f("connect") is None and f("disconnect") is None
    monkeypatch.setenv("HOST2_TUBE_STAND", "1")
    assert f("connect")["right"] == f("disconnect")["right"] == [0.075, 0.06] and f("connect")["of_port"]
    assert SD.find("unitree_g1d_dex3", "connect", "x", "alicat_mc_1slpm_rev6:inlet", "l6_lab3_cuo_reduction") is None


def test_the_esters_valve_begins_nearer_only_with_its_switch(monkeypatch):
    seen, held = [], {}
    monkeypatch.setattr(ST2, "stand_at", lambda port, station, st, u, v, info: seen.append((station, u, v)) or dict(info))
    ad = NS(name="unitree_g1d_dex3", HANDS=("left", "right"), gripped=lambda bs, h: held.get(h), holding=lambda bs, h: None, spec=NS(base_v_range_m=(0.02, 1.0)))
    inner = NS(scene=NS(containers={}), where=lambda n: (None,))
    port = NS(_inner=lambda: inner, SC=NS(STATE={"adapter": ad}), body=[None, None, "gas_cabinet_flammable"])
    row = {"verb_class": "valve", "args": ["cyl_h2_1", "close"], "item": "cyl_h2_1", "task": "l6_lab1_gc_monitored_ester"}
    go = lambda **k: SD.begin(port, {**row, **k}, k.get("station", "gas_cabinet_flammable"), {})     # noqa: E731
    monkeypatch.delenv("HOST2_VALVE_STAND", raising=False)
    assert go() is None and not seen
    monkeypatch.setenv("HOST2_VALVE_STAND", "1")
    assert go()["hand"] == "right" and seen == [("gas_cabinet_flammable", -0.2, -0.06)]
    held["right"] = "vial"                                       # the other hand's way, and no nearer than the body's own base control goes
    assert go()["hand"] == "left" and seen[-1] == ("gas_cabinet_flammable", -0.2, 0.02)
    held.clear()
    n = len(seen)
    assert go(args=["cyl_ch4_1", "close"], item="cyl_ch4_1") is None and go(task="l6_lab5_parr_hydrogenation") is None and go(station="cylinder_rack_rb") is None
    assert go(verb_class="regulator") is None and go(verb_class="door") is None and len(seen) == n


def test_what_each_call_did_to_a_knob_is_said_with_its_switch(monkeypatch):
    from rua.host2 import session as HSN
    from rua.skills.regulator import facts as RF
    v = {"q": math.radians(90.0)}
    CVH = types.ModuleType("cyl_valve_head"); CVH.joint_value = lambda inner, cid, part: v["q"]     # noqa: E702
    pk = types.ModuleType("matterix_tasks.chemlab_embodied"); pk.cyl_valve_head = CVH     # noqa: E702
    for n, m in (("matterix_tasks", types.ModuleType("matterix_tasks")), ("matterix_tasks.chemlab_embodied", pk), ("matterix_tasks.chemlab_embodied.cyl_valve_head", CVH)):
        monkeypatch.setitem(sys.modules, n, m)
    s = NS(inner=None, ctx={"cylinder": "cyl_a", "part": "knob", "sense": -1, "joint0": math.radians(124.0)})
    was = RF.part_now(s)
    assert abs(was - 34.0) < 1e-6                                                                    # turned back 34 deg of the 72 asked, as the [target] line counts
    v["q"] = math.radians(107.0)
    out = RF.after_call(s, was, {})
    assert out == {"part": {"name": "the adjusting knob's turn", "was": 34.0, "now": 17.0, "unit": "deg"}}
    assert SS._part_moved(out) == "; in this call the adjusting knob's turn went from 34 to 17 deg"
    assert RF.after_call(s, None, {}) == {} and RF.part_now(NS(inner=None, ctx={})) is None
    monkeypatch.delenv("HOST2_RARE_SAYS", raising=False)
    assert HSN._TURNED() == ()
    monkeypatch.setenv("HOST2_RARE_SAYS", "1")
    assert HSN._TURNED() == ("valve", "regulator")


def test_the_hands_place_at_the_port_is_told_before_it_holds_a_tube_end(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.bodies.unitree_g1d_dex3 import closing as C
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F
    from rua.skills import _seat_ahead as SA

    now, seen = HW.quat(HW.rot_ypr(-45, 21, 0)), []

    def openings(bs, h, poses, tried=None, whole=False):
        out = {}
        for k, (xyz, R) in poses.items():
            seen.append((h, HW.shift(xyz, HW.quat(R), C.of_hand(C.grip_from_point(k), h)), np.array(R)))
            out[k] = [0.03, 0.046] if h == "left" or not whole else []                                                                        # the right hand alone has room at the tube, the robot's trunk has none
        return out
    hands = {h: {"xyz": g, "quat_xyzw": now, "shape": "nip"} for h, g in (("left", [0.443, -0.082, 0.941]), ("right", [0.2, -0.3, 1.2]))}
    s = NS(ad=NS(openings=openings, observe=lambda bs: {"hands": hands}), bs=None)
    monkeypatch.setattr(F, "closing", lambda s: C), monkeypatch.setattr(F, "shape_points", lambda s: {"nip": C.grip_from_point("nip")})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) + 1.0 for c in p]), monkeypatch.setattr(F, "model_xyz", lambda s, h: [c + 1.0 for c in hands[h]["xyz"]])
    tube = lambda plug, n: (np.array([0.443, -0.082, 0.905]), np.array([0.0, 0.0, 1.0]), np.array([0.443, -0.082, 0.941]))
    plug = NS(verb="connect", in_hand={}, ends=["p:gas_in"], port=lambda p: ([0.556, 0.075, 1.288], (-1.0, 0.0, 0.0)))
    monkeypatch.delenv(SA.ENV, raising=False)
    assert SA.line(s, plug, tube, ["a"]) is None and not seen
    monkeypatch.setenv(SA.ENV, "1")
    t = SA.line(s, plug, tube, ["a"])
    assert "a taken by the left hand turned as at the start: that hand at [1.520, 1.075, 2.288], ypr [" in t and "right hand" not in t      # (the frame of the calls is 1 m on here)
    h, x, R = next(v for v in seen if v[0] == "left")
    assert np.allclose(R @ np.array(HW.rot(now)).T @ [0, 0, 1], [-1, 0, 0], atol=1e-6) and np.allclose(x, [1.520, 1.075, 2.288], atol=1e-6)      # the tube's line in the hand is the port's line there
    ypr = [int(v) for v in t.split("ypr [")[1].split("]")[0].split(",")]
    assert np.allclose(HW.rot_ypr(*ypr), R, atol=0.03)
    plug.in_hand = {"left": "a"}
    assert SA.line(s, plug, tube, ["a"]) is None


def test_a_tube_end_let_go_names_the_limit(monkeypatch):
    plug = NS(in_hand={}, PAS=NS(UNSEAT_M=0.01))
    x = {"held": False, "seated_now": False, "home_off_mm": 8.6, "out_mm": 106.0}
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    say = lambda: NW._t_disconnect({"ends": {"stub_3": {"out_mm": 106.0, "seated": False, "held": False, "off_mm": 8.6, **RA.now_disconnect(NS(plug=plug), "stub_3", x)}}})     # noqa: E731
    monkeypatch.delenv("HOST2_RARE_SAYS", raising=False)
    assert say() == "stub_3: off its port, drawn out 106 mm, not in a hand, 8.6 mm from its rest place"
    monkeypatch.setenv("HOST2_RARE_SAYS", "1")
    assert say() == "stub_3: off its port, not in a hand, 8.6 mm from its rest place (limit 20)"


def test_the_grip_at_a_tube_end_is_the_one_done_by_hand():
    """a record of the project: right hand, fingers forward, the tips 36 mm from the nut's face; seated in a port the same hand turned with the tube."""
    b, face = ses(), np.array([8.0, 13.0, 1.0])
    up = BODY.around_tube(b, face, [0.0, 0.0, 1.0], 0.003175, "stub_a")
    assert {next(iter(g["hands"])) for g in up} == {"left", "right"} and all(h["shape"] == "nip" for g in up for h in g["hands"].values())
    R, p = BODY.frame_of(b, "right", up[0]["hands"]["right"])
    assert np.linalg.norm(TURN.T @ (p - face) - [0.030, -0.030, 0.115]) < 0.015 and (TURN.T @ R)[0, 0] > 0.9      # by hand at pitch 15: [0.026 .. 0.031, -0.030, 0.111 .. 0.121]
    out = TURN @ np.array([-1.0, 0.0, 0.0])
    lie = BODY.around_tube(b, face, out, 0.003175, "stub_a", free=("right",))
    R2, p2 = BODY.frame_of(b, "right", lie[0]["hands"]["right"])
    D = HS.onto([0.0, 0.0, 1.0], out)
    assert np.allclose(R2, D @ R, atol=1e-9) and np.allclose(p2 - face, D @ (p - face), atol=1e-9)


def test_a_thing_on_a_level_line_is_turned_about_that_line():
    seen = []
    go = NS(body=NS(fits=lambda bs, s, R, p, **kw: seen.append((R, p)) or ""), bs=None)
    now, to, n = (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])), np.array([1.0, 0.0, 1.3]), np.array([-1.0, 0.0, 0.0])
    hand = (np.eye(3), np.array([0.0, 0.0, 1.05]))
    for _deg, R, p in HS.Go.turns(go, "right", hand, now, to, n):
        assert np.allclose(R @ [0.0, 0.0, 1.0], n, atol=1e-9) and np.allclose(p - to, 0.05 * n, atol=1e-9)                    # the tube along the port, its nut at the place, whatever the turn
    for deg, R, p in HS.Go.turns(go, "right", hand, now, to):                                       # upright things: about the upright, as before
        assert np.allclose(R, HS.rot_z(deg), atol=1e-9)


def test_a_swirl_that_begins_in_the_hand_counts_from_there():
    from rua.skills.swirl.judge import SwirlWatch

    at = {"p": [0.0, 0.0, 1.0], "tilt": 0.0}
    inner = NS(pose=lambda n: (at["p"], (0.0, 0.0, 0.0, 1.0)), held=lambda n: True, tilt_deg=lambda q: at["tilt"], hold=lambda s: None)
    w = SwirlWatch(inner, "flask", False, (0.0, 0.0))
    w.hold, at["tilt"] = "steady", 30.0
    w.max_tilt, w.turn_deg, w.best_deg, w.xs, w.ys = 30.0, 400.0, 400.0, [0.0, 0.2], [0.0, 0.2]
    at["tilt"] = 1.0
    go = NS(inner=inner, bs=None, ad=NS(holding=lambda bs, s: "flask"), sess=NS(ctx={"swirl_watch": w}, reward_mem={}), close=lambda s, h: None, felt=lambda s, n: None)
    go.by = lambda s, d, **kw: at.update(p=[a + float(b) for a, b in zip(at["p"], d)]) or {"status": "reached"}
    r = {"hands": ["right"], "goal": {"hands": {"right": {}}}}
    assert HS._swirl(go, {}, r, {"n": "flask", "lift_m": 0.06}) == "" and r["up_mm"] == pytest.approx(60.0)
    assert (w.max_tilt, w.turn_deg, w.best_deg, w.xs, w.held0, w.rest_xy, w.hold, w.begun_held) == (0.0, 0.0, 0.0, [], False, (0.0, 0.0), "steady", True)


def test_they_begin_so_only_when_they_are_named():
    for c in ("swirl", "connect", "disconnect"):
        assert c in HS.CLASSES and c in HS.STEP and c in NR.HELD and c in NR.NAMED and c in NS2.CLASSES and c not in NR.ONLY_HELD
        assert NR.stage_of("held", c) == NR.stage_of("near2", c) == NR.stage_of("recap=held", c) == ""
        assert NR.stage_of(f"{c}=held", c) == "held" and NR.stage_of(f"{c}=near2", c) == "near2" and NR.stages_of("held", c) == ("held", "near2", "near1")
    with pytest.raises(ValueError):
        NR.stage_of("scrape=near2", "scrape")


def test_what_is_done_goes_one_stage_back(tmp_path):
    seen = {"held": [(1, 1.0)] * 9}
    s, _said = NR.step(None, {}, 1.0, "held", 1, NR.stages_of("held", "connect"))
    s, said = NR.step(s, seen, 1.0, "held", 2, NR.stages_of("held", "connect"))
    assert (s["held"], s["near2"], s["near1"]) == (0.5, 0.5, 0.0) and "to near2" in said


def test_the_parrs_head_stays_on_its_stand(monkeypatch):
    """HOST2_PARR_HEAD: only the vessel moves in the fixed-head form; without the switch the asset's free joint stays (0 .. 120 mm)."""
    from rua.host2 import cover_repairs as CR
    from rua.tests.test_cover_repairs_1223 import _stage

    way = lambda s: float(s.GetPrimAtPath("/parr_4591/Physics/lid_joint").GetAttribute("physics:upperLimit").Get())     # noqa: E731
    monkeypatch.delenv("HOST2_PARR_HEAD", raising=False)
    s = _stage(CR.PARR)
    CR.repair_parr(s, "/parr_4591")
    assert way(s) == pytest.approx(0.12)
    monkeypatch.setenv("HOST2_PARR_HEAD", "1")
    s = _stage(CR.PARR)
    got = CR.repair_parr(s, "/parr_4591")
    assert way(s) == pytest.approx(CR.HEAD_FIXED_M) and got["head_fixed_mm"] == pytest.approx(0.2)
    assert float(s.GetPrimAtPath("/parr_4591/Physics/vessel_joint").GetAttribute("physics:upperLimit").Get()) == pytest.approx(0.2)


def test_the_spatulas_second_place_is_told_too(monkeypatch):
    """tip_more for a scrape: over the opening and in the place, both as the hand's own xyz; a vessel at another station by that station."""
    from rua.skills import _facts as F

    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.129, -0.205, 1.104])
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    tu = NS(name="spat", verb="scrape", tool=NS(spec={"parts": {"rod": ("cyl", (0.0, 0.0, 0.08), (0.0015, 0.16))}}), phase=lambda k, w: None)
    d = {"done": 0, "loaded": True, "at": [0.130, -0.205, 0.971], "lean": {"deg": 11.0, "about": [1.0, 0.0, 0.0]}, "hand": "right", "end": "the spoon's centre", "off_mm": 900.0}
    n = {"what": "release", "in": "dst", "way": [0.261, -0.087, 0.126], "over": True, "mouth": {"off_mm": 250.0, "up_mm": -132.0, "over": [0.261, -0.087, 0.142]}, "hand_at": [0.390, -0.292, 1.246], "hand_ypr": None}
    s = NS(ad=NS(observe=lambda _b: {"hands": {"right": {"quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}), bs=None, reward_mem={}, inner=None)
    NW.tip_more(s, tu, "right", d, n, (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
    assert n["in_at"] == [0.390, -0.292, 1.230]                      # 11 deg of lean is no reason to turn a spatula (its limit is 45)
    said = NW._t_hand_at(d, n, "it is over the middle of the opening, 10 mm above the rim") + NW._t_tip_more(d, n)
    assert "[0.390, -0.292, 1.246], turned as now" in said and "in the release place with the right hand at [0.390, -0.292, 1.230], turned the same" in said.replace("that hand", "the right hand")
    far = dict(n, hand_at=[-11.811, -11.458, 1.246])
    s.inner = NS(pose=lambda _n: ([0.0, 0.0, 1.0], None), scene=NS(containers={"dst": "dst"}))
    monkeypatch.setattr(NW, "_station_near", lambda sess, p: "parr_4591")
    NW.tip_more(s, tu, "right", d, far, (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
    assert far["hand_at"] is None and "at the station parr_4591" in NW._t_tip_more(d, far)


def test_a_swirl_says_where_the_hand_puts_it_back(monkeypatch):
    from rua.skills import _facts as F

    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.50, 0.10, 1.12])
    sess = NS(reward_mem={("now0", "flask"): [0.48, 0.11, 0.90]})
    d = {"name": "flask", "at": [0.49, 0.12, 0.96], "hand": "right", "held": True, "up_mm": 60.0, "tilt": 1.0, "rounds": 0.0, "rounds_asked": 2.0, "span_mm": 0.0, "span_asked_mm": 10.0, "max_tilt": 1.0, "tilt_limit": 20.0}
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    s = NW._t_swirl(dict(d, **RA.now_swirl(sess, "flask", d)))
    assert s.endswith("in the right hand, 60 mm above where it stood; it stands there again with the right hand at [0.490, 0.090, 1.060], turned as now")
    monkeypatch.setenv("HOST2_RARE_FACTS", "0")
    assert NW._t_swirl(dict(d, **RA.now_swirl(sess, "flask", d))).endswith("60 mm above where it stood")


def test_what_stood_before_a_held_start_outlives_the_rewards_begin(monkeypatch):
    from rua.skills import _reward as RW

    monkeypatch.setattr(RW, "_signal", lambda sess, readout=None: {})
    s = NS(ctx={"stood": {("now0", "flask"): [1.0, 2.0, 3.0]}})
    RW.at("start", s)
    assert s.reward_mem == {("now0", "flask"): [1.0, 2.0, 3.0]}
    s = NS(ctx={})
    RW.at("start", s)
    assert s.reward_mem == {}


def test_a_scrapes_vessel_at_another_station_is_told_by_that_station():
    d = {"name": "spat", "verb": "scrape", "done": 0, "loads": 1, "from": "a", "to": "v", "spilled": False, "hand": "right", "held": True, "docked": False, "loaded": True, "off_mm": 900.0,
         "end": "the spoon's centre", "at": [0.6, 0.1, 0.95], "lean": {"deg": 0, "about": None},
         "next": {"what": "release", "in": "v", "way": [-12.4, -11.6, 0.14], "over": True, "hand_at": None, "hand_ypr": None, "words": True, "far": {"m": 17.0, "at": "parr_4591"},
                  "mouth": {"off_mm": 16956.0, "up_mm": -151.0}, "still": {"in": "a", "down_mm": 68.0, "hand_at": [0.618, 0.099, 1.163]}}}
    s = NW._t_tool(d)
    assert "the release place is in v" in s and "it is out of it" in s and "at the station parr_4591" in s and "12400" not in s and "16956" not in s
    d["next"] = {"what": "back", "way": [-12.4, -11.8, -0.19], "hand_at": None, "far": {"m": 17.0, "at": "pads_fume_hood"}, "words": True}
    s = NW._t_tool(dict(d, done=1, loaded=False))
    assert "its stand is 17.0 m from the robot, at the station pads_fume_hood" in s and "-12.4" not in s
    assert "[-12.400" in NW._t_tool(dict(d, done=1, loaded=False, verb="pipette"))


def _scrape_d(**n):
    return {"name": "spat", "verb": "scrape", "done": 0, "loads": 1, "from": "a", "to": "v", "spilled": False, "hand": "right", "held": True, "docked": False, "loaded": True, "off_mm": 300.0,
            "end": "the spoon's centre", "at": [0.785, 0.323, 0.913], "lean": {"deg": 1, "about": None},
            "next": {"what": "release", "in": "v", "way": [-0.041, -0.161, 0.297], "over": True, "hand_at": [0.740, 0.164, 1.403], "in_at": [0.740, 0.164, 1.387], "hand_ypr": None, "words": True,
                     "mouth": {"off_mm": 158.0, "up_mm": -303.0}, "still": {"in": "a", "down_mm": 67.0, "hand_at": [0.781, 0.325, 1.166]}, **n}}


def test_a_spatulas_places_stand_in_the_order_they_are_reached(monkeypatch):
    monkeypatch.setenv("HOST2_RARE_FACTS", "1"); monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    s = NW._t_tool(_scrape_d())
    a, b, c = s.index("[0.781, 0.325, 1.166]"), s.index("[0.740, 0.164, 1.403]"), s.index("[0.740, 0.164, 1.387]")
    assert a < b < c and "then it is over the middle of the opening of v, 10 mm above its rim, with the right hand at" in s
    assert "from there 16 mm straight down it is in the release place, with the right hand at [0.740, 0.164, 1.387]" in s and s.count("still in a") == 1
    assert "; it is over the middle of the opening of v" in NW._t_tool(_scrape_d(still=None))
    monkeypatch.setenv("HOST2_RARE_FACTS", "0")
    s = NW._t_tool(_scrape_d())
    assert s.index("1.403") < s.index("1.166") < s.index("1.387") and "straight down it is" not in s


def test_a_spoon_beside_its_place_says_where_it_was(monkeypatch):
    """The lab's own checks of lab 3 k 79."""
    needs.build("matterix_tasks.chemlab_embodied.skills_tools")
    from rua.skills import _tool_words as TW

    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    tu = NS(verb="scrape", done_strokes=0)
    ev = {"event": "release", "stroke": 1, "ok": False, "effect": "released outside the target's work point: the load is lost (spilled)", "check": {"radial_mm": 16.5, "r_in_mm": 8.5, "below_rim_mm": 181.2, "ok": False}}
    assert TW.effect(tu, ev) == ": the spoon's centre was 181 mm below the rim (20 at most), 16 mm beside the middle of its opening (8 at most)".replace("16 mm beside", f"{16.5:.0f} mm beside").replace("(8 at", f"({8.5:.0f} at")
    ev["check"].update(radial_mm=0.4, below_rim_mm=-24.0)
    assert TW.effect(tu, ev) == ": the spoon's centre was 24 mm above the rim (8 at most)"
    assert TW.effect(tu, dict(ev, ok=True, effect="delivered")) == ""
    monkeypatch.setenv("HOST2_RARE_FACTS", "0")
    assert TW.effect(tu, ev) == ""


def test_the_tube_stand_counts_from_the_port(monkeypatch):
    """The old room's port lies 0.345 m along the Parr's line (u 0.42 as proven); 0.72 m further left the same row stands 0.72 m further left; no such port: no stand."""
    from rua.host2.labtask import stands as SD
    from rua.host2.room import plug2 as P2

    st = {"origin_xy": (10.0, 1.0), "direction_xy": (-1.0, 0.0)}
    port = NS(SC=NS(env_origin=lambda inner: (2.0, 0.0, 0.0)))
    where = {"parr_4591_vessel:gas_in": ((8.0 - 0.345, 0.4, 1.2), None)}
    monkeypatch.setattr(P2, "_PAS", lambda: NS(port_pose=lambda inner, n: where[n]))
    row = next(e for e in SD.table("unitree_g1d_dex3") if e.get("env") == "HOST2_TUBE_STAND")
    assert row["right"][0] + SD._port_u(port, None, "parr_4591_vessel:gas_in", st) == pytest.approx(0.42, abs=1e-6)
    where["parr_4591_vessel:gas_in"] = ((8.0 - 0.345 + 0.72, 0.4, 1.2), None)
    assert row["right"][0] + SD._port_u(port, None, "parr_4591_vessel:gas_in", st) == pytest.approx(-0.30, abs=1e-6)
    assert SD._port_u(port, None, "nothing:gas_in", st) is None


def test_a_held_spatulas_places_are_told_as_the_hands_own_too(monkeypatch):
    from rua.skills import _facts as F
    from rua.skills.scrape import facts as SF

    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.618, 0.225, 1.242]); monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    tu = NS(tool_now=lambda: ([0.618, 0.225, 1.208], [0.619, 0.226, 1.108], [0.0, 0.0, 1.0], None))
    p = {"kind": "release", "x": 0.743, "y": -0.125, "z0": 0.921, "z1": 0.949}
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    assert SF._hand_there(None, tu, F, p, "left") == " The left hand, turned as now, is then at x 0.742, y -0.126, z 1.055 to 1.083."
    assert SF._hand_there(None, tu, F, p, None) == "" and SF._hand_there(None, tu, F, dict(p, x=-12.0), "left") == ""
    monkeypatch.setenv("HOST2_RARE_FACTS", "0")
    assert SF._hand_there(None, tu, F, p, "left") == ""


def test_a_spatula_goes_back_into_its_ring_from_above(monkeypatch):
    monkeypatch.setenv("HOST2_RARE_FACTS", "1"); monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    d = _scrape_d(what="back", way=[-0.16, -0.451, -0.303], hand_at=[0.581, -0.289, 1.084], in_at=None, over=False, still={"in": "v", "down_mm": 5.4, "hand_at": [0.741, 0.162, 1.402]}, mouth=None)
    s = NW._t_tool(dict(d, done=1, loaded=False))
    assert "the tool is in its place with the right hand at [0.581, -0.289, 1.084]" in s                 # no ring measured: as before
    d["next"]["ring"] = {"up_mm": 66.5, "across_mm": 12.5}
    s = NW._t_tool(dict(d, done=1, loaded=False))
    assert s.index("[0.741, 0.162, 1.402]") < s.index("10 mm over that ring with the right hand at [0.581, -0.289, 1.151], turned as now") < s.index("66 mm straight down the tool is in its place, with the right hand at [0.581, -0.289, 1.084]")


def test_the_ring_is_measured_at_the_empty_place(monkeypatch):
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    spec = {"spoon_m": (-0.1205, 0.0, 0.00075), "spoon_r_m": 0.0025, "parts": {"spoon": ("box", (-0.1205, 0.0, 0.00075), (0.009, 0.005, 0.0015))}}
    T = NS(quat_mat=lambda q: [[0, 0, 0], [0, 0, 0], [1, 0, 0]], mat_vec=lambda R, v: tuple(sum(R[i][k] * v[k] for k in range(3)) for i in range(3)), add=lambda *v: tuple(map(sum, zip(*v))))
    monkeypatch.setattr(OB, "env_origin", lambda inner: (0.0, 0.0, 0.0)); monkeypatch.setattr(CL, "_skip", lambda inner, names: names)
    monkeypatch.setattr(CL, "_rays", lambda c, d, m: float(c[2])); monkeypatch.setattr(CL, "first_other", lambda z, sk: (0.00625, "rack/c5") if 0.9205 - 0.001 <= z - 0.0 <= 0.9305 else None)
    tu = NS(verb="scrape", name="spat", T=T, tool=NS(spec=spec))
    sess = NS(inner=NS(_dock_pose=lambda n: ((6.0, 6.0, 1.0), None)), reward_mem={})
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    r = RA.ring(sess, tu)                                                                                 # the spoon hangs at z 0.8795, the ring is at 0.92 to 0.93: 50 mm + its half length + 10
    assert r["across_mm"] == pytest.approx(12.5) and 62.0 <= r["up_mm"] <= 67.0
    monkeypatch.setenv("HOST2_RARE_FACTS", "0")
    assert RA.ring(NS(inner=sess.inner, reward_mem={}), tu) is None


def test_a_load_beside_a_leaning_vessel_says_that_it_leans(monkeypatch):
    """The lab's own check of lab 3 k 79: the spoon where it was told to be, the tube pushed aside on the way."""
    needs.build("matterix_tasks.chemlab_embodied.skills_tools")
    from rua.skills import _tool_words as TW

    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    ev = {"event": "release", "stroke": 1, "ok": False, "effect": "released outside the target's work point: the load is lost (spilled)",
          "check": {"container_tilted": {"tilt_deg": 5.0, "inside": False, "frame_local_mm": [-18.7, 16.9, 301.5], "container": "autosorb_tube_1"}, "radial_mm": 1.7, "r_in_mm": 8.5, "below_rim_mm": 5.5, "ok": False}}
    assert TW.effect(NS(verb="scrape", done_strokes=0), ev) == ": the spoon's centre was 25 mm beside the middle of its opening: autosorb_tube_1 leaned 5 deg at that moment"


def test_a_spoon_crosses_level_between_two_vessels(monkeypatch):
    from rua.skills import _facts as F

    monkeypatch.setenv("HOST2_RARE_FACTS", "1"); monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.781, 0.325, 1.090]); monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(NW, "_mouth", lambda sess, tu, ph, work: {"off_mm": -5.0, "up_mm": -67.0})
    tu = NS(name="spat", verb="scrape", phase=lambda k, w: NS(holder=NS(cid="a")))
    s = NS(ad=NS(observe=lambda _b: {"hands": {"right": {"quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}), bs=None, reward_mem={}, inner=None)
    for hand_z, out_z, over_z, a, b in ((1.403, 1.403, 1.403, 246, 10), (1.100, 1.167, 1.167, 10, 77)):      # the target higher than the source; lower
        d = _scrape_d(still=None, in_at=None, hand_at=[0.740, 0.164, hand_z], way=[-0.041, -0.161, hand_z - 0.016 - 1.090])
        NW.tip_more(s, tu, "right", d, d["next"], (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
        n = d["next"]
        assert n["still"]["hand_at"] == [0.781, 0.325, out_z] and n["hand_at"] == [0.740, 0.164, over_z] and n["in_at"][2] == pytest.approx(hand_z - 0.016, abs=1e-6)
        t = NW._t_tool(d)
        assert f"it is out of it, {a} mm above that rim" in t and f"{b} mm above its rim, with the right hand at [0.740, 0.164, {over_z:.3f}]" in t and f"from there {1e3 * (over_z - hand_z + 0.016):.0f} mm straight down" in t


def test_a_spoon_crosses_30_mm_over_the_higher_target(monkeypatch):
    """Lab 3 k 79 and k 257 by hand, 12-23 20:02: at 10 mm the 308 mm tube was pushed 18 to 21 mm aside, the load fell beside it (2 of 3 first loads); at 30 mm 0 of 2.  A lower target: as before."""
    from rua.skills import _facts as F

    monkeypatch.setenv("HOST2_RARE_FACTS", "1"); monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.781, 0.325, 1.090]); monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(NW, "_mouth", lambda sess, tu, ph, work: {"off_mm": -5.0, "up_mm": -67.0})
    tu = NS(name="spat", verb="scrape", phase=lambda k, w: NS(holder=NS(cid="a")))
    s = NS(ad=NS(observe=lambda _b: {"hands": {"right": {"quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}), bs=None, reward_mem={}, inner=None)
    for says, up in (("0", 0.0), ("1", 0.020)):
        monkeypatch.setenv("HOST2_RARE_SAYS", says)
        low = _scrape_d(still=None, in_at=None, hand_at=[0.740, 0.164, 1.100], way=[-0.041, -0.161, -0.006])
        NW.tip_more(s, tu, "right", low, low["next"], (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
        assert low["next"]["hand_at"][2] == low["next"]["still"]["hand_at"][2] == 1.167
        d = _scrape_d(still=None, in_at=None, hand_at=[0.740, 0.164, 1.403], way=[-0.041, -0.161, 0.297])
        NW.tip_more(s, tu, "right", d, d["next"], (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
        n = d["next"]
        assert n["hand_at"] == [0.740, 0.164, pytest.approx(1.403 + up)] and n["still"]["hand_at"] == [0.781, 0.325, pytest.approx(1.403 + up)] and n["in_at"][2] == pytest.approx(1.387)
        t = NW._t_tool(d)
        assert f"{10 + 1e3 * up:.0f} mm above its rim, with the right hand at [0.740, 0.164, {1.403 + up:.3f}]" in t and f"from there {16 + 1e3 * up:.0f} mm straight down it is in the release place" in t


def test_a_way_up_beyond_the_arm_is_said_with_the_place_from_where_it_is_not(monkeypatch):
    """Lab 3 k 79, 12-23 23:04: straight up to the tube's height is 28 mm beyond the right arm over the bottle; the hand went across from inside the bottle and the load fell beside the tube (1 of 3 plays)."""
    from rua.skills import _facts as F
    from rua.skills import _tool_words as TW

    monkeypatch.setenv("HOST2_RARE_FACTS", "1"); monkeypatch.setenv("HOST2_TRUE_WORDS", "0"); monkeypatch.setenv("HOST2_RARE_SAYS", "1")
    monkeypatch.setattr(F, "model_xyz", lambda sess, h: [0.781, 0.325, 1.090]); monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(NW, "_mouth", lambda sess, tu, ph, work: {"off_mm": -5.0, "up_mm": -67.0})
    tu, asked = NS(name="spat", verb="scrape", phase=lambda k, w: NS(holder=NS(cid="a"))), []
    ad = NS(observe=lambda _b: {"hands": {"right": {"quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}, would=lambda *a: {"free": True})
    s = NS(ad=ad, bs=NS(hand_pose=lambda h: ([0.781, 0.325, 1.090], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])), reward_mem={}, inner=None)
    monkeypatch.setattr(TW, "no_room", lambda sess, H, name, p, ypr, sure=False: asked.append(p) or ("that is out of the arm's reach by 28 mm" if p[1] > 0.27 and p[2] > 1.3 else ""))
    d = _scrape_d(still=None, in_at=None, hand_at=[0.740, 0.164, 1.403], way=[-0.041, -0.161, 0.297], mouth={"off_mm": 158.0, "up_mm": -303.0, "over": [-0.041, -0.161, 0.313]})
    NW.tip_more(s, tu, "right", d, d["next"], (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
    t, k = NW._t_tool(d), d["next"]["still"]
    assert "10 mm above that rim, straight up, with the right hand at [0.781, 0.325, 1.167]; straight up from there to z 1.423, the height of the level way to v, is out of the arm's reach by 28 mm; on that way the hand is in reach from [0.766, 0.267, 1.423] on; then it is over the middle of the opening of v, 30 mm above its rim" in t, t
    n = len(asked)
    e = _scrape_d(still=None, in_at=None, hand_at=[0.740, 0.164, 1.403], way=[-0.041, -0.161, 0.297], mouth={"off_mm": 158.0, "up_mm": -303.0, "over": [-0.041, -0.161, 0.313]})
    NW.tip_more(s, tu, "right", e, e["next"], (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
    assert len(asked) == n and e["next"]["still"] == k                                                                 # looked at once a place
    monkeypatch.setattr(TW, "no_room", lambda *a, **q: "there the wrist would be 9 mm inside the shelf"); s.reward_mem.clear()
    e = _scrape_d(still=None, in_at=None, hand_at=[0.740, 0.164, 1.403], way=[-0.041, -0.161, 0.297], mouth={"off_mm": 158.0, "up_mm": -303.0, "over": [-0.041, -0.161, 0.313]})
    NW.tip_more(s, tu, "right", e, e["next"], (0.0, 0.0, 0.0), (0.0, 0.0, 0.133))
    assert e["next"]["still"]["hand_at"] == [0.781, 0.325, 1.423] and "no" not in e["next"]["still"]                    # only the arm's end is said here


def test_a_drawn_tube_end_says_where_the_hand_is_when_it_is_off_its_port(monkeypatch):
    """the nut's place alone was told, 11 of 20 first moves sent the hand there, 17 mm into the port; with the hand's own place 1 of 20."""
    sess = _in_hand(monkeypatch, {})
    sess.plug.stub_pose = lambda n: ([0.556, 0.075, 1.288], [-1.0, 0.0, 0.0])
    sess.plug.PAS._state = lambda inner: {"stub_a": {"unthreaded_from": "i:in", "seated": "i:in"}}
    more = RA.now_disconnect(sess, "stub_a", {"held": True, "out_mm": -0.8, "seated_now": "i:in"})
    assert "seated" not in more and "it is 25 mm straight out of its port, off it (from 20 mm on), with the left hand at [0.415, 0.078, 1.289], turned as now" in more["more"]
    assert more["more"].index("straight out of its port") < more["more"].index("it comes to its rest place") < more["more"].index("the hand opened, it falls unless it is back there within 20 mm, or less than 20 mm out")
    s = NW._t_disconnect({"ends": {"stub_a": {"seated": True, "out_mm": -0.8, "held": True, "off_mm": 428.0, "more": more["more"]}}})
    assert "drawn out 0 mm" in s
    far = RA.now_disconnect(sess, "stub_a", {"held": True, "out_mm": 113.0})
    assert "straight out of its port" not in far["more"] and far["more"].endswith("the hand opened, it falls unless it is back there within 20 mm") and far["seated"] is False


@pytest.mark.parametrize("cls,on,told", [("disconnect", "1", True), ("connect", "1", True), ("connect", "0", False), ("pick", "1", False)])
def test_an_open_hand_at_a_tube_end_is_told_where_the_nip_closes(monkeypatch, cls, on, told):
    """12-23 17:20 (lab 5 k 120, the served model): 7 closings in a row beside the tube: the open hand's point stood on it, the nip closes 24 mm further out and 27 mm to the side."""
    import types

    from rua.host2 import hand_words as HW
    from rua.host2 import step_session as SST

    monkeypatch.setenv("HOST2_RARE_FACTS", on)
    pts = {"open": {"left": [0.0, 0.0, 0.0]}, "power": {"left": [0.0, 0.0, 0.0]}, "pinch": {"left": [0.0, 0.0, 0.018]}, "nip": {"left": [0.0, 0.027, 0.024]}}
    monkeypatch.setattr(HW, "offset", lambda points, side, now: tuple((points.get((now or {}).get("shape")) or {}).get(side) or (0.001, 0.0, 0.0)))
    h = {"xyz": [0.52, 0.075, 1.287], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "shape": "open", "holding": None}
    me = types.SimpleNamespace(state_now={"hands": {"left": h}}, points=pts, start={"verb_class": cls})
    act = {"control": "move", "hand": "left", "xyz": h["xyz"]}
    out = SST.StepSession._seen_out(me, dict(act, status="reached"), act, {"hands": {"left": h}})
    assert ("nip" in out["closes_at"]) is told and "pinch" in out["closes_at"]
    assert ("nip at [" in SST.say(act, out)) is told


def test_the_reply_of_a_closing_says_the_same_as_the_state(monkeypatch):
    """12-23 17:31 (lab 5 k 108, the served model): "opening 32 mm; holding stub_fume_hood_3" in the call's reply beside "not held" in the state: "contradictory", it opened the hand and tried again, 4 turns."""
    import types

    from rua.host2 import step_session as SST

    p = {"thing": "stub_a", "open_mm": 32, "from_mm": 1.7, "to_mm": 4.7}
    h = {"xyz": [0.5, 0.075, 1.288], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "shape": "tip", "opening_m": 0.032, "holding": None, "gripped": "stub_a", "pressed": p}
    act = {"control": "hand", "hand": "left", "shape": "tip", "value": -1.0}
    raw = dict(act, status="stopped", reason="contact", holding="stub_a", measured_opening_m=0.032, fingers_stopped={"thumb": True, "index": True}, hands={"left": {"xyz": [0.4, 0.0, 1.3], "opening_m": 0.032}})
    me = types.SimpleNamespace(state_now={"hands": {"left": h}}, points={}, start={"verb_class": "disconnect"})
    said = SST.say(act, SST.StepSession._seen_out(me, raw, act, {"hands": {"left": h}}))
    assert "its fingers press on stub_a, not held: the hand's opening is 32 mm" in said and "holding stub_a" not in said
    me.state_now = {"hands": {"left": {k: v for k, v in h.items() if k != "pressed"} | {"holding": "stub_a"}}}                     # held by the rule, or HOST2_TUBE_HELD=0: as before
    assert "holding stub_a" in SST.say(act, SST.StepSession._seen_out(me, raw, act, {"hands": {"left": h}}))


def test_the_shapes_that_stay_too_wide_for_a_tube_are_named():
    e = {"power": 12.0, "pinch": 0.2, "tip": 9.0, "nip": 0.2}
    assert RA._too_wide(e, 0.003175, NS(w_tol=0.0015)) == " power and tip stop wider open than the 4.7 mm at which the hold rule still takes a tube end."
    assert RA._too_wide({"nip": 0.2}, 0.003175, NS(w_tol=None, PAS=NS(GRIP_W_TOL_M=0.0015))) == ""


@pytest.mark.parametrize("on", ["0", "1"])
def test_the_state_names_what_is_at_the_grip_point(monkeypatch, on):
    """The manual: a hand() without a value "closes when something is at its grip point (the state says what)"; compact_state dropped the key, so no state line ever said it."""
    from rua.host2 import step_session as SST

    monkeypatch.setenv("HOST2_STATE_AT_GRIP", on)
    h = {"xyz": [0.52, 0.075, 1.287], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], "shape": "nip", "opening_m": 0.03, "holding": None, "gripped": None, "at_grip": "stub_a", "at_grip_of": {}}
    line = SST.state_line({"hands": {"left": h, "right": dict(h, at_grip=None)}})
    assert line.count("at its grip point: ") == int(on) and ("holding nothing, at its grip point: " in line) is (on == "1")
    assert "at its grip point" not in SST.state_line({"hands": {"left": dict(h, holding="stub_a")}})


def test_a_release_into_a_shallow_vessel_is_told_over_its_floor():
    """Lab 3 k 232: the sample holder's rim at 0.927, 2 mm deep, on a post: the told middle 0.921 lay in the post; 5 mm over the rim counted."""
    from rua.skills import _facts as F
    from rua.skills.scrape import facts as SF

    z = F.over_the_floor(0.907, 0.935, 0.9268, {"spoon_half_len_m": 0.0045})
    assert z == pytest.approx((0.9313, 0.935))
    assert F.over_the_floor(0.907, 0.935, 0.880, {"spoon_half_len_m": 0.0045}) == (0.907, 0.935)          # a crucible: as the lab's rule says it
    assert F.over_the_floor(0.907, 0.935, 0.934, {"spoon_half_len_m": 0.0045}) == (0.935, 0.935)          # never above the lab's bound
    p = {"kind": "release", "cid": "h", "loads": [1], "z0": 0.9313, "z1": 0.935, "r_mm": 31, "x": 0.833, "y": 0.2, "rim": 0.927, "inside": "58", "band": (-0.008, 0.020)}
    assert "in h, from 4.5 mm above its floor (half a spoon) to 8 mm above its rim: z 0.931 to 0.935" in SF._place_line(dict(p, floor_mm=4.5), 1, "the spoon's centre")
    assert "in h, from 20 mm below its rim to 8 mm above it: z 0.907" in SF._place_line(dict(p, z0=0.907), 1, "the spoon's centre")
