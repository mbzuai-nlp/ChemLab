"""what only the first body had (HOST2_CLOSE_ON, HOST2_POUR_ROOM, HOST2_DOOR_FACTS5, HOST2_TURN_FOLLOWS, the rest of HOST2_RARE_FACTS), on the H2 Plus.  Off = as before.  No simulator."""
import math
import types

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("rua.bodies.unitree_h2plus.model.kin")
from rua.bodies.unitree_h2plus import close_on as CO, closing as CL, follow as FO, manual as MN, regrip as RG, session as SM, spec as S, tilt_room as TR  # noqa: E402
from rua.bodies.unitree_h2plus.session import R_REF, euler_H, rot_axis  # noqa: E402
from rua.host2 import bodies as BD, turn_follows as TD  # noqa: E402
from rua.skills.door import far as FAR  # noqa: E402
from rua.tests.test_around_h2_1222 import _Body, box  # noqa: E402

SWITCHES = ("HOST2_CLOSE_ON", "HOST2_POUR_ROOM", "HOST2_DOOR_FACTS5", "HOST2_TURN_FOLLOWS", "HOST2_RARE_FACTS")
Z = np.array([0.0, 0.0, 1.0])


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("HOST2_MOVE_AROUND", "1")
    for k in SWITCHES:
        monkeypatch.delenv(k, raising=False)


def body(*rows):
    return _Body(None, None, "/R", objects={}, stations={}).start(list(rows))


# ------------------------------------------------------------------------------------------------ HOST2_CLOSE_ON
class Hand:
    """Thumb and index on one line (mm): the thumb from -20, the index from +20, both end at 0; a thing (lo, hi) between them that gives way to one alone."""

    def __init__(self, thumb, index, thing, stuck=False):
        self.names = [f"left_{k}" for k in S.FINGER_LIMIT_RAD]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.q = np.array([thumb if "thumb" in n else index if "index" in n else 0.0 for n in self.names], float)
        self.q_cmd, self.lim = self.q.copy(), np.tile([-2.0, 2.0], (len(self.names), 1))
        self.onames, self.cl = ["tube"], {("left", f): [i] for i, f in enumerate(S.FINGERS)}
        self.thing, self.stuck, self.n, self.moved, self.finger_cmd, self.driven = list(thing), stuck, 0, 0.0, {"left": False}, []
        self.feel()

    def at(self, f):
        s = float(np.mean([self.q[i] for n, i in self.idx.items() if f in n]))
        return 20.0 * s - 20.0 if f == "thumb" else 20.0 - 20.0 * s

    def feel(self):
        lo, hi = self.thing
        self.mat = np.zeros((len(S.FINGERS), 1, 3))
        for i, f in enumerate(S.FINGERS):
            if (f == "thumb" and lo - self.at("thumb") <= 0.15) or (f == "index" and self.at("index") - hi <= 0.15):
                self.mat[i, 0, 0] = 1.0

    def _tick(self):
        self.n += 1
        old = self.q.copy()
        self.q = self.q + np.clip(self.q_cmd - self.q, -0.02, 0.02)
        lo, hi = self.thing
        push = max(0.0, self.at("thumb") - lo) - max(0.0, hi - self.at("index"))
        if push and (self.stuck or (self.at("thumb") >= lo and self.at("index") <= hi)):
            self.q = old
        elif push:
            self.thing, self.moved = [lo + push, hi + push], self.moved + push
        self.feel()

    def _drive_fingers(self, side, goal, speed=None):
        self.driven.append(speed)
        return 5, {}, False


GOAL = {f"left_{k}": 1.0 for k in S.FINGER_LIMIT_RAD}
moved = lambda h, name: (np.array([1e-3 * h.moved, 0.0, 0.0]), np.eye(3))      # noqa: E731


def test_a_tube_loose_between_the_tips_is_taken_and_then_held_as_ever():
    h = Hand(0.5, 0.5, (-8.0, 8.0))                                                      # 2 mm of air on both sides
    r = CO.go(h, "left", "nip", GOAL, {"thumb": "tube", "index": "tube"}, moved)
    assert r["both"] == "tube" and r["why"] == "both" and h.moved < 2.5 and h.finger_cmd["left"] is False and r["steps"] <= CO.STEPS_MAX
    h = Hand(0.5, 0.5, (-8.0, 8.0))
    r = CO.close(h, "left", "nip", GOAL, {"thumb": "tube"})
    assert h.driven == [S.REGRIP_SMALL_RADS] and r["steps"] > 5                           # the closing's own tightening, slowly between two tips


def test_nothing_to_do_when_both_press_or_nothing_was_met():
    assert CO.go(Hand(0.6, 0.6, (-8.0, 8.0)), "left", "nip", GOAL, {"thumb": "tube", "index": "tube"}, moved) is None
    assert CO.go(Hand(0.2, 0.2, (-8.0, 8.0)), "left", "nip", GOAL, {}, moved) is None and CO.go(Hand(0.2, 0.2, (-8.0, 8.0)), "left", "open", GOAL, {"thumb": "tube"}, moved) is None


def test_a_digit_alone_does_not_shove_a_thing_about():
    h = Hand(0.0, 0.6, (-6.0, 8.0))
    for n, i in h.idx.items():                                                           # a thumb that cannot move
        if "thumb" in n:
            h.lim[i] = (0.0, 0.0)
    r = CO.go(h, "left", "nip", GOAL, {"index": "tube"}, moved)
    assert r["both"] is None and h.moved > -1e3 * CO.bounds()[0] - 1.5 and r["why"] in ("pushed", "end")


def test_the_seconds_are_the_first_bodys():
    assert (CO.STEPS_MAX * S.CONTROL_DT_S, CO.PRESS_STEPS, CO.LOOK_STEPS) == (pytest.approx(1.26, abs=0.011), 2, 2) and CO.faces("power") == S.FINGERS and CO.faces("tripod") == ("thumb", "index", "middle")


# ------------------------------------------------------------------------------------------------ HOST2_POUR_ROOM
@pytest.mark.parametrize("side, axis, sign", [("left", Z, 1.0), ("left", Z, -1.0), ("right", Z, 1.0), ("right", np.array([1.0, 0.0, 0.0]), 1.0), ("left", np.array([0.0, 1.0, 0.0]), 1.0)])
def test_the_tilt_is_what_the_turns_own_look_says(side, axis, sign):
    s = body()
    p0, R0 = s._hand_meas(side)
    was, c = s.q_cmd.copy(), p0 + np.array([0.05, 0.0, 0.03])
    lo, hi = s._arc_deg(side, axis, c, p0, R0 @ R_REF.T, [], list(s.waist) + list(s.arm[side]))
    got = TR.reach(s, side, sign * axis, c, 180.0)
    want = hi if sign > 0 else -lo
    assert want - 10.0 <= got <= want + 12.5 and np.array_equal(s.q_cmd, was) and len(s._tilt_room) == 1
    assert TR.reach(s, side, sign * axis, c, 0.0) == 0.0 and TR.reach(s, side, sign * axis, c, 5.0) == 5.0
    assert TR.SWING is None                                                              # to be measured: a pour's text says nothing of it


# ------------------------------------------------------------------------------------------------ HOST2_DOOR_FACTS5
def test_how_far_a_hold_goes_round_with_a_leaf(monkeypatch):
    ad, s = BD.H2Plus(), body()
    assert not hasattr(ad, "follows") and not hasattr(ad, "stands_so")                   # off: this body says nothing of it
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    p, H = np.array([0.50, 0.25, 1.10]), euler_H(0.0, 0.0, -90.0)
    hinge, was = np.array([0.60, 0.65, 1.10]), s.q_cmd.copy()
    out, in_ = (ad.follows(s, "left", p, H, hinge, Z, d) for d in (-90.0, 90.0))
    assert 0.0 < out <= 90.0 and 0.0 <= in_ <= 90.0 and np.array_equal(s.q_cmd, was)
    assert ad.follows(s, "left", p + np.array([2.0, 0.0, 0.0]), H, hinge, Z, -90.0) is None
    q, (p0, R0) = s.q_cmd.copy(), s._hand_meas("left")                                   # from where the hand is: the same as the tilt's own look
    assert abs(FO.follow_deg(s, "left", p0, R0 @ R_REF.T, hinge, Z, -60.0) - TR.reach(s, "left", -Z, hinge, 60.0)) <= 15.0 and np.array_equal(s.q_cmd, q)


@pytest.mark.parametrize("side, fingers, palm, start, turned", [("left", (1, 0, 0), (0, -1, 0), (0.61, -0.114), 41.4), ("right", (0, 1, 0), (1, 0, 0), (0.61, -0.114), 24.5),
                                                                ("right", (1, 0, 0), (0, 1, 0), (0.278, -0.334), 24.1)])
def test_the_turns_of_the_simulator_are_told_within_five_degrees(side, fingers, palm, start, turned):
    """fridge_4c, 12-23 (a record of the projectus6: the served model's try of command 101 and a try by hand): how far the hand had turned when the turn stopped (balance, joint limit, joint limit)."""
    from rua.host2 import hand_words as HW

    R = HW.rot(HW.orientation({"fingers": [float(v) for v in fingers], "palm": [float(v) for v in palm]}, [0.0, 0.0, 0.0, 1.0]))
    assert FO.follow_deg(body(), side, (*start, 1.10), R, (0.745, -0.672, 1.10), Z, 90.0) == pytest.approx(turned, abs=5.0)


def test_whether_it_stands_there_is_asked_with_the_fingers_of_that_shape(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    ad, H, p = BD.H2Plus(), euler_H(0.0, 0.0, 0.0), np.array([0.50, 0.25, 1.20])
    s = body()
    q, c = s.q.copy(), s.q_cmd.copy()
    assert ad.stands_so(s, "left", p, H) == {"room": True, "part": None}
    assert np.array_equal(s.q, q) and np.array_equal(s.q_cmd, c)                         # the fingers are put back
    w = body(box("/L/wall", -1, (0.50, 0.25, 1.20), (0.20, 0.20, 0.20)))
    assert ad.stands_so(w, "left", p, H)["room"] is False
    ahead = body(box("/L/post", -1, (0.61, 0.25, 1.26), (0.04, 0.30, 0.04)))             # where the straight fingers' ends are, not the bent ones
    assert ad.stands_so(ahead, "left", p, H)["room"] is False and ad.stands_so(ahead, "left", p, H, "power", 0.03)["room"] is True


def test_a_flat_hand_stands_as_far_off_a_leaf_as_this_hand_is_thick():
    g1 = types.SimpleNamespace(ad=types.SimpleNamespace())
    assert FAR.gap(g1) == FAR.GAP_M == 0.065 and FAR.gap(types.SimpleNamespace(ad=BD.H2Plus())) == 0.005
    low = min(float((o + CL._model()[1][k] @ M)[:, 2].min()) for k, (o, M) in CL._links("open", 0.0).items())
    assert 0.025 < low < 0.030                                                                   # every part of the open hand lies behind its grasp point by more than that


# ------------------------------------------------------------------------------------------------ HOST2_TURN_FOLLOWS
def test_the_looks_are_as_often_on_both_bodies():
    g1, h2 = types.SimpleNamespace(dt=1.0 / 120.0), types.SimpleNamespace(tick_s=S.CONTROL_DT_S)
    assert TD.every(g1) == (5, 1.0 / 120.0) and TD.settle_ticks(g1) == TD.SETTLE_STEPS == 90
    assert TD.every(h2) == (2, 0.02) and TD.settle_ticks(h2) * 0.02 == pytest.approx(0.75, abs=0.02) and SM.Session.tick_s == S.CONTROL_DT_S


def closes(monkeypatch, on, lift=0.003):
    """A cap that closing fingers lifted by `lift` off its thread, screwed on in one call: it goes where the hand goes, down to where its thread has it (5 mm in 450 deg)."""
    monkeypatch.setenv("HOST2_TURN_FOLLOWS", on)
    s = body(box("/L/bench", -1, (0.75, 0.0, 0.45), (0.7, 1.8, 0.9)))
    s.act({"control": "move", "hand": "right", "xyz": [0.45, -0.15, 1.10], "quat_xyzw": SM.R_quat(euler_H(0.0, 35.0, 0.0)), "speed_m_s": 0.2, "use": "whole", "path": "straight"})
    z0, p0 = s.hand_pose("right")[0][2], s.hand_pose("right")[0].copy()
    st = {"turned": 0.0, "R": s.hand_pose("right")[1].copy(), "z": lift, "low": 0.0}
    s.gripped, s.objects, s.hand = {"right": "b_cap", "left": None}, {"b_cap": None}, {"right": {"shape": "tip", "value": -1.0}, "left": {"shape": "open"}}
    monkeypatch.setattr(RG, "cap_centre", lambda ses, cap: p0)
    monkeypatch.setattr(RG, "falls", lambda *a, **k: None)
    monkeypatch.setattr(s, "grip_centre", lambda side: p0.copy())
    monkeypatch.setattr(s, "_drive_fingers", lambda side, goal, **k: (3, {}, False))
    tick = s._tick

    def go(*a, **k):
        tick(*a, **k)
        p, R = s.hand_pose("right")
        st["turned"] += SM.step_about(R @ st["R"].T, Z)
        st["R"], st["low"] = R, min(st["low"], p[2] - z0)
        st["z"] = max(0.005 * (1 - min(1.0, max(0.0, -st["turned"]) / math.radians(450.0))), lift + p[2] - z0 + 0.005)
    s._tick, s.cap_rest = go, {}
    s.cap_height = lambda cap: (0.9 + st["z"], (0.0, 0.0, 0.9), 0.005 * (1 - min(1.0, max(0.0, -st["turned"]) / math.radians(450.0))), 0.0)
    return RG.turn(s, {"hand": "right", "axis": [0.0, 0.0, 1.0], "angle_deg": -60.0, "speed_deg_s": 40.0, "regrip": True}, 0.0), st


def test_the_hand_goes_down_with_the_cap(monkeypatch):
    (a, off), (b, on) = closes(monkeypatch, "0"), closes(monkeypatch, "1")
    assert a["status"] == b["status"] == "reached" and abs(a["turned_deg"] + 60.0) < 4 and abs(b["turned_deg"] + 60.0) < 4
    assert off["low"] > -0.0015 and -0.006 < on["low"] < -0.0025                         # the 3 mm that the fingers had lifted it are given back, no more than its thread asks


# ------------------------------------------------------------------------------------------------ the rest of HOST2_RARE_FACTS
def test_the_least_openings_and_where_thin_things_are_held(monkeypatch):
    assert not hasattr(CL, "ends_at") and MN.points("connect") == MN.points("pick")
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    assert CL.ends_at() == {"power": 7.9, "pinch": 0.5, "tripod": 10.2, "tip": 0.5, "nip": 0.4} and MN.points("pick")["nip"] == list(CL.GRIP_M["nip"])
    p = MN.points("connect")["nip"]
    assert 0.004 < math.dist(p, CL.GRIP_M["nip"]) < 0.008 and math.dist(CL.shut_at("nip", 12.0), CL.GRIP_M["nip"]) < 0.0005
    assert {k: v for k, v in MN.points("scrape").items() if k != "nip"} == {k: v for k, v in MN.points("pick").items() if k != "nip"}
    assert S.SLIPS_BELOW_M == {} and not CL.slips("pinch", 0.003)                        # nobody has measured it: no shape is said to lose anything
    monkeypatch.setitem(S.SLIPS_BELOW_M, "pinch", 0.008)
    assert CL.slips("pinch", 0.005) and not CL.slips("pinch", 0.009) and not CL.slips("nip", 0.003)


def test_no_shape_of_this_hand_is_said_to_keep_a_gas_tube_before_it_is_measured(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import closing as G1
    from rua.skills import _rare as RA

    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    words = lambda C: RA._too_wide(C.ends_at(), 0.0032, types.SimpleNamespace(PAS=types.SimpleNamespace(GRIP_W_TOL_M=0.0015), closing_=C))      # noqa: E731
    assert "keep" in words(G1) and "keep" not in words(CL) and words(CL).endswith("still takes a tube end.")
    monkeypatch.setitem(S.SLIPS_BELOW_M, "nip", 0.0)
    assert words(CL).endswith("; nip keeps it and closes that far.")


def test_a_closing_that_meets_nothing_is_the_same_with_the_setting(monkeypatch):
    out = []
    for on in ("0", "1"):
        monkeypatch.setenv("HOST2_CLOSE_ON", on)
        s = body()
        s.AT_TOUCH = True
        out.append((s._c_hand({"hand": "left", "shape": "tip", "value": -1.0}, 0.0), s.q_cmd.copy()))
    assert out[0][0] == out[1][0] and "closed_on" not in out[1][0] and np.array_equal(out[0][1], out[1][1])


def test_a_closing_that_met_something_on_one_side_goes_on(monkeypatch):
    """The whole hand() with a thing that only the index has met: what CLOSE_ON does stands in the outcome."""
    monkeypatch.setenv("HOST2_CLOSE_ON", "1")
    s = body()
    s.AT_TOUCH = True
    monkeypatch.setattr(s, "_finger_contact", lambda side: {f: f == "index" and s.sim_t > 0.2 for f in S.FINGERS})
    monkeypatch.setattr(CO, "digits_on", lambda ses, side: {"index": "vial"} if ses.sim_t > 0.2 else {})
    asked = []
    monkeypatch.setattr(CO, "both", lambda ses, side, shape: asked.append(1) or ("vial" if len(asked) > 10 else None))
    o = s._c_hand({"hand": "left", "shape": "nip", "value": -1.0}, 0.0)
    assert s.met == {"index": "vial"} and o["closed_on"]["both"] == "vial" and o["closed_on"]["why"] == "both" and o["fingers_stopped"]["index"] is True


# ------------------------------------------------------------------------------------------------ what this body is not asked for (rl_lab/doable)
def test_what_the_first_body_cannot_do_is_not_asked_of_this_one_unless_shown(tmp_path):
    import json
    import os

    from rua.host2.labtask import doable as DO

    (tmp_path / "one.json").write_text(json.dumps({"recap|nmr_tube_*|*": {"state": "impossible"}, "uncap|vial_2ml|*": {"state": "impossible"}, "pick|vial_2ml|*": {"state": "shown"}}))
    (tmp_path / "two.json").write_text(json.dumps({"_as": "one", "uncap|vial_2ml|*": {"state": "shown"}, "pick|jar|*": {"state": "impossible"}}))
    v = lambda c, i: {"verb_class": c, "item": i}      # noqa: E731
    one, two = DO.impossible(str(tmp_path / "one.json")), DO.impossible(str(tmp_path / "two.json"))
    asked = [v("recap", "nmr_tube_3"), v("uncap", "vial_2ml_1"), v("pick", "vial_2ml_1"), v("pick", "jar"), v("pour", "jar")]
    assert [bool(one(s)) for s in asked] == [True, True, False, False, False]
    assert [bool(two(s)) for s in asked] == [True, False, False, True, False]
    (tmp_path / "one.json").write_text(json.dumps({"pour|jar|*": {"state": "impossible"}}))
    os.utime(tmp_path / "one.json", (1, 1))                                              # the first body's table changes: read again
    assert [bool(two(s)) for s in asked] == [False, False, False, True, True]


def test_the_h2_plus_goes_by_the_first_bodys_table_and_its_own():
    from rua.host2.labtask import doable as DO

    f = DO.impossible("unitree_h2plus", "l6_lab4_sensitiser_qc_photoox")
    assert f({"verb_class": "recap", "item": "nmr_tube_3"}) and f({"verb_class": "pipette", "item": "x", "target": "syringe_2ml_1"}) and not f({"verb_class": "uncap", "item": "vial_2ml_1"})


def test_the_rule_of_what_is_not_asked_stands_in_the_bodys_folder_with_its_reason():
    import json

    from rua.host2.labtask import doable as DO

    rule = json.loads((DO.FOLDER.parents[1] / "bodies" / "unitree_h2plus" / "run.json").read_text())["not_asked"]
    assert rule["as"] == json.loads((DO.FOLDER / "unitree_h2plus.json").read_text())[DO.LIKE] and rule["why"] and rule["rule"]


def test_a_vial_and_its_cap_are_one_thing_between_thumb_and_finger(monkeypatch):
    from rua.bodies.unitree_h2plus import close_on as CO

    on = {}
    monkeypatch.setattr(CO, "digits_on", lambda ses, side: on)
    on.update(thumb="vial_2ml_1", index="vial_2ml_1_cap")
    assert CO.both(None, "right", "pinch") == "vial_2ml_1_cap"
    on.update(index="bottle_100ml_1")
    assert CO.both(None, "right", "pinch") is None
    on.pop("thumb")
    assert CO.both(None, "right", "pinch") is None
