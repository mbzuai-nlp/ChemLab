"""HOST2_ROBOT_GIVES=1: a standing robot pushes and pulls no harder than it can stand; the number in the text is what the robot pushes with."""
import math
import types

import numpy as np
import pytest

from rua.bodies._twohand import robot_gives as RG
from rua.bodies.unitree_g1d_dex3 import session as G1, spec as S1
from rua.bodies.unitree_h2plus import session as H2, spec as S2
from rua.host2 import step_session as SS

RIM, W, COM, DT = RG.edges(S1.STAND["rim"]), 702.0, np.array([0.036, 0.0, 0.7]), 1 / 120


def at(F, p):
    """The load of a force F at the point p."""
    return RG.load(F, np.cross(np.subtract(p, COM), F), COM, COM, W, RIM, S1.STAND["floor_n"])


def test_the_limit_is_the_weight_about_the_wheels():
    assert at((0, 0, 0), (0, 0, 1))["share"] == 0.0
    # by hand: 702 N x (0.142 - 0.036) m = 74 N m forward, x 0.226 = 159 N m back; at 1.1 m 67.6 N and 144 N; straight down 0.7 m ahead 74.4 / 0.558 = 133 N
    for F, p, n in (((1, 0, 0), (0.6, 0, 1.1), 67.6), ((-1, 0, 0), (0.6, 0, 1.1), 144.2), ((0, 0, -1), (0.7, 0, 1.0), 133.4)):
        f = np.array(F, float) * n
        assert at(f, p)["share"] == pytest.approx(1.0, abs=0.01) and at(f, p)["why"] == "tips"
    low = at((-200, 0, 0), (0.4, 0, 0.1))
    assert low["why"] == "slides" and low["share"] == pytest.approx(200 / 188.0)
    assert at((0, 0, 900), (0.1, 0, 1))["share"] > 1.0                                   # it would lift itself off the floor
    assert RG.fields(at((70, 0, 0), (0.6, 0, 1.1)))["to"] == "forward" and RG.fields(at((-150, 0, 0), (0.6, 0, 1.1)))["to"] == "back"


def test_a_held_load_that_grows_ends_the_motion_and_one_that_falls_does_not():
    w = RG.Watch(DT)
    r = [w.tick(at((0.5 * k, 0, 0), (0.6, 0, 1.1))) for k in range(300)]
    i = next(k for k, q in enumerate(r) if q)
    assert 67 < 0.5 * i < 80 and r[i]["share"] >= 1.0                                    # the mean of 0.25 s: a little late
    w = RG.Watch(DT)
    assert not any(w.tick(at((90 - 0.3 * k, 0, 0), (0.6, 0, 1.1))) for k in range(200))  # over it when the motion begins, and it lets go
    w = RG.Watch(DT)
    assert not any(w.tick(at((90, 0, 0), (0.6, 0, 1.1))) for k in range(200))            # as it was: nothing grows
    assert any(w.tick(at((90 + 0.1 * k, 0, 0), (0.6, 0, 1.1))) for k in range(100))
    w = RG.Watch(DT)
    assert not any(w.tick(at((150 if k % 30 < 5 else 0, 0, 0), (0.6, 0, 1.1))) for k in range(300))      # touches
    w = RG.Watch(DT)
    assert not any(w.tick(None) for _ in range(30))                                       # nothing touched when it began: the limit itself counts
    assert any(w.tick(at((75, 0, 0), (0.6, 0, 1.1))) for _ in range(40))


@pytest.mark.parametrize("gap", (20, 50))
def test_a_hand_that_chatters_is_still_counted(gap):
    """one step under the touch level in 20 emptied the window: a push to 300 N was never ended, and a hand that let go was stopped."""
    p = (0.6, 0, 1.1)
    w = RG.Watch(DT)
    r = [w.tick(None if k % gap == 0 else at((0.5 * k, 0, 0), p)) for k in range(600)]
    assert 0.5 * next(k for k, q in enumerate(r) if q) < 85
    for first in (0, 10, 29):
        w = RG.Watch(DT)
        assert not any(w.tick(None if k % gap == first % gap else at((95 - 0.1 * k, 0, 0), p)) for k in range(300))


def test_who_has_the_force_on_it():
    assert RG.who("right", "hand_palm") == "the right hand" and RG.who("body", "torso") == "the robot's torso" and RG.who("left", "held bottle_100ml") == "bottle_100ml in the left hand"


def test_what_the_writing_takes_out_is_what_the_world_put_in():
    """A free body of three masses gets a push for one step; the writing puts its velocity back."""
    m = np.array([40.0, 25.0, 6.0])
    pc, R = np.array([[0.0, 0, 0.2], [0.05, 0.0, 1.0], [0.5, -0.2, 1.1]]), np.stack([np.eye(3)] * 3)
    own = np.stack([np.diag([1.0, 1.2, 0.8]), np.diag([0.6, 0.5, 0.2]), np.diag([0.02, 0.03, 0.03])])
    com, I = RG.whole(m, pc, R, own)
    assert com == pytest.approx((pc * m[:, None]).sum(0) / 71.0)
    F, p, root = np.array([-80.0, 10.0, 25.0]), np.array([0.6, -0.2, 1.1]), np.array([0.0, 0.0, 0.1])
    dw = np.linalg.solve(I, np.cross(p - com, F) * DT)
    v_root = F * DT / m.sum() + np.cross(dw, root - com)
    F_, M_ = RG.of_writing(-np.concatenate([v_root, dw]), root, com, m.sum(), I, DT)
    assert F_ == pytest.approx(F) and M_ == pytest.approx(np.cross(p - com, F))


class Rig1:
    """The first body's own contact check on made-up readings: a hand on a door that presses F, the base held."""

    def __init__(self, monkeypatch, on=True):
        monkeypatch.setenv(RG.ENV, "1" if on else "0")
        s = self.s = G1.Session.__new__(G1.Session)
        s.dt, s.names, s.bodies = DT, [], ["AGV_link", "right_shoulder_pitch_link", "right_hand_palm_link", "left_shoulder_pitch_link"]
        s.B, s.mass = {n: i for i, n in enumerate(s.bodies)}, np.array([60.0, 3.0, 2.0, 5.0])
        s.sense_links, s.si = {"right": ["right_hand_palm_link"], "left": ["left_hand_palm_link"]}, {"right_hand_palm_link": 0, "left_hand_palm_link": 1}
        s.body_links, s.f_body, s.push_level, s.base_mode = ["torso_link"], np.zeros((1, 3)), {}, "carried"
        s._rg = RG.edges(S1.STAND["rim"]) if RG.on() else None
        s.root_p, s.RA, s.to_action = np.zeros(3), np.eye(3), (lambda p: np.asarray(p, float))
        s.touching, s.obj_names = (lambda side: []), []
        s._world_pairs = lambda own=(): [{"link": "right_hand_palm_link", "other": "/W/door", "at": np.array([0.6, -0.2, 1.1])}]
        s._name = lambda path: path.rsplit("/", 1)[-1]
        s._contact_hit = lambda c0, held: None
        self.pc = np.array([[0.02, 0, 0.6], [0.0, -0.2, 1.3], [0.55, -0.2, 1.1], [0.0, 0.2, 1.2]])
        self.quat, self.own, self.joint = np.array([[0, 0, 0, 1.0]] * 4), np.stack([np.eye(3) * 0.5] * 4), np.zeros((4, 6))
        s.robot = types.SimpleNamespace(data=types.SimpleNamespace(body_com_pos_w=[self.pc], body_com_quat_w=[self.quat], body_inertia=[self.own]),
                                        root_view=types.SimpleNamespace(get_link_incoming_joint_force=lambda: self.joint))
        self.c0 = {"gives": RG.Watch(DT)} if RG.on() else {}
        self.f0 = {"right": np.zeros(3), "left": np.zeros(3)}

    def step(self, F, normal=None):
        s, F = self.s, np.asarray(F, float)
        com, I = RG.whole(s.mass, self.pc, np.stack([np.eye(3)] * 4), self.own)
        dw = np.linalg.solve(I, np.cross(np.array([0.6, -0.2, 1.1]) - com, F) * DT)
        s._taken = -np.concatenate([F * DT / s.mass.sum() + np.cross(dw, s.root_p - com), dw])
        n = np.array(F if normal is None else normal, float)
        s.f_raw = (np.array([n, [0, 0, 0]]), np.zeros((2, 0, 3)), np.zeros((0, 3)))
        s.f_net, s.f_mat, s.f_obj = s.f_raw
        self.joint[1, :3] = F * (1 - 5.0 / 70.0)
        s.ext_force = lambda side, held=None, raw=False: n if side == "right" else np.zeros(3)
        return s._contact_check(self.c0, self.f0, {"right": None, "left": None}, self.free)

    free = ("right",)


def test_the_first_body_ends_a_motion_at_its_own_limit(monkeypatch):
    r = Rig1(monkeypatch)
    r.step((0, 0, 0))
    q = next(q for q in (r.step((0.5 * k, 0, 0)) for k in range(400)) if q)
    msg, info = q
    assert info["contact_by"] == "right" and info["contact_with"] == "door" and info["robot_gives"]["why"] == "tips" and info["robot_gives"]["to"] == "forward"
    assert 60 < info["contact_force_n"] < 85 and "the robot's own limit" in msg and "the robot itself would tip over forward" in msg
    line = SS.say({"control": "move", "hand": "right", "xyz": [0.7, -0.2, 1.1]}, dict(info, status="stopped", reason="contact", hands={}))
    assert "N between the right hand and door at [0.600, -0.200, 1.100] the robot itself would tip over forward (the force acts on it along [1.00, 0.00, 0.00])" in line and "tip over forward" in line and " met " not in line


def test_when_both_limits_are_passed_the_robots_own_is_said(monkeypatch):
    """12-23 22:20: a hand pressed on a door with 270 to 420 N was told only that the door does not give: the contact rule's stop went first."""
    r = Rig1(monkeypatch)
    r.free, r.s.push_level, r.s.contact_where = (), {"right": 20.0}, (lambda side, held=None: "hand_index_1")
    r.s._arm_partner, r.s._arm_push = (lambda side, held=None: ("hand_index_1", "door", None)), (lambda side: 60.0)
    said = [q for q in (r.step((min(1.0 * k, 150.0), 0, 0)) for k in range(300)) if q]
    assert "robot_gives" not in said[0][1] and "met door" in said[0][0]                         # over the arm's level, under the robot's limit: as before
    assert said[-1][1]["robot_gives"]["why"] == "tips" and said[-1][1]["contact_by"] == "right" and "the robot's own limit" in said[-1][0]


def test_the_part_that_really_leans_is_named(monkeypatch):
    """with a hand that touches something and the trunk against the bench the hand was named."""
    r = Rig1(monkeypatch)
    r.free, r.s._name = ("right", "left"), (lambda path: "door")
    r.s.f_body = np.array([[70.0, 0, 0]])
    q = next(q for q in (r.step((0.5 * k, 0, 0), normal=(12.0, 0, 0)) for k in range(400)) if q)
    assert q[1]["contact_by"] == "body" and "the robot's torso" in q[0] and q[1]["contact_with"] is None


def test_off_nothing_changes(monkeypatch):
    r = Rig1(monkeypatch, on=False)
    assert all(r.step((k, 0, 0)) is None for k in range(0, 400, 5))                       # as before: the pressing arm of a stroke has no limit
    r.free = ()
    _msg, info = r.step((4.0, 0, 0), normal=(340.0, 0, 0))
    assert info["contact_force_n"] == 340.0 and "robot_gives" not in info


def test_the_number_of_a_wedged_hand_is_the_arms_own_push(monkeypatch):
    r = Rig1(monkeypatch)
    r.free = ()
    _msg, info = r.step((30.0, 0, 0), normal=(340.0, 0, 0))
    assert info["contact_force_n"] == pytest.approx(30.0) and "robot_gives" not in info
    _msg, info = r.step((3.0, 0, 0), normal=(340.0, 0, 0))
    assert info["contact_force_n"] == S1.CONTACT_STOP_N                                   # never under the level that ended the motion
    _msg, info = r.step((60.0, 0, 0), normal=(20.0, 0, 0))
    assert info["contact_force_n"] == 20.0                                                # never over the contact's own number


class Rig2:
    """The second body's reading: what the pelvis hold and the floor under the feet carry, less the weight."""

    def __init__(self):
        s = self.s = H2.Session.__new__(H2.Session)
        s.bodies = ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link", "right_shoulder_pitch_link", "right_hand_C_MC"]
        s.bidx, s.mass = {n: i for i, n in enumerate(s.bodies)}, np.array([60.0, 5.0, 5.0, 4.0, 3.24])
        s.body_links, s._foot_ids, s.feet = ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"], [1, 2], {"left_ankle_roll_link", "right_ankle_roll_link"}
        s.watch, s.net, s.bnet = ["right_hand_C_MC", "left_ankle_roll_link"], np.array([[50.0, 0, 0], [0, 0, 300.0]]), np.zeros((3, 3))
        s.base, s._rg = (0.0, 0.0, 0.0), RG.edges(S2.STAND["rim"])
        s.pose = np.array([[0.0, 0, 1.04, 0, 0, 0, 1], [0, .08, .05, 0, 0, 0, 1], [0, -.08, .05, 0, 0, 0, 1], [0, -.2, 1.4, 0, 0, 0, 1], [.5, -.2, 1.1, 0, 0, 0, 1.0]])
        s.com_w = np.array([[0.01, 0, 1.0], [0.03, .08, .04], [0.03, -.08, .04], [0, -.2, 1.35], [.5, -.2, 1.1]])
        s.wc = types.SimpleNamespace(pairs=lambda: self.feet)
        self.feet, self.w = [], np.zeros((5, 6))
        s.robot = types.SimpleNamespace(root_view=types.SimpleNamespace(get_link_incoming_joint_force=lambda: self.w))

    def set(self, F, p, floor=0.0):
        """The world pushes F at p; `floor` N of the weight are carried by the left foot, the rest by the hold."""
        s, F, up = self.s, np.asarray(F, float), np.array([0.0, 0, 1.0])
        W = 9.81 * s.mass.sum()
        com, pel, foot = (s.com_w * s.mass[:, None]).sum(0) / s.mass.sum(), s.pose[0, :3], np.array([0.05, 0.08, 0.0])
        self.w[0, :3] = -F + W * up - floor * up
        self.w[0, 3:] = -np.cross(np.subtract(p, pel), F) + np.cross(com - pel, W * up) - np.cross(foot - pel, floor * up)
        self.feet = [{"link": "left_ankle_roll_link", "other": "/W/floor", "at": foot, "force": floor * up, "normal_z": 1.0}] if floor else []
        self.w[3, :3] = -F + 9.81 * 7.24 * up
        return s._gives_load()


@pytest.mark.parametrize("floor", (0.0, 300.0))
def test_the_second_body_reads_the_push_from_hold_and_floor(floor):
    r = Rig2()
    q = r.set((60.0, 0, 0), (0.55, -0.2, 1.1), floor)
    com_x = float((r.s.com_w[:, 0] * r.s.mass).sum() / r.s.mass.sum())
    assert q["n"] == pytest.approx(60.0) and q["why"] == "tips"
    assert q["share"] == pytest.approx(60.0 * 1.1 / (9.81 * r.s.mass.sum() * (S2.FOOT_X_M[1] - com_x)), rel=1e-6)
    assert r.s._arm_push("right") == pytest.approx(60.0)
    r.s.net[0] = 0.0
    assert r.set((0, 0, 0), (0, 0, 1), 300.0) is None                                     # only its feet touch


def test_the_second_body_says_it():
    g = {"n": 71.0, "share": 1.01, "why": "tips", "to": "back", "along": [-0.9, 0.0, -0.44]}
    assert H2.Session._contact_msg({"contact_by": "right", "contact_with": "door", "robot_gives": g}) == "stopped: this is the robot's own limit, not the thing's: with more than these 71 N between the right hand and door the robot itself would tip over back (the force acts on it along [-0.90, 0.00, -0.44])"


def test_both_bodies_have_their_numbers_and_the_starter_passes_the_switch():
    from pathlib import Path
    for S, m in ((S1, 71.6), (S2, 77.24)):
        assert len(S.STAND["rim"]) >= 4 and all(0 < n < 9.81 * m for n in S.STAND["floor_n"])
    assert "HOST2_ROBOT_GIVES=${HOST2_ROBOT_GIVES:-0} " in __import__("rua.rl_lab.fleet", fromlist=["x"]).start_script()
    assert math.isclose(sum(np.linalg.norm(n) for n, _e in RG.edges(S2.STAND["rim"])), 4.0)


def test_the_direction_of_the_force_is_the_mean_of_the_window():
    w = RG.Watch(0.05)                                                                     # 5 steps a window
    q = [dict(at((f, 0, 0), (0.6, 0, 1.1))) for f in (10, 10, 10, 10, 10, 90, 90, 90, 90, 90)]
    hit = [w.tick(x) for x in q][-1]
    g = RG.fields(hit)
    assert g["along"] == [1.0, 0.0, 0.0] and g["to"] == "forward" and RG.fields(dict(hit, f=(-30.0, 0.0, 40.0)))["along"] == [-0.6, 0.0, 0.8]
