"""the fingertip pinch "nip", turn(..., regrip=True) in the contract, the arc a hand turns about a cap's axis (no Isaac: the
body's own kinematics), and the judges that no longer count a cap that was already off / on when the step began."""
import math
import types

import numpy as np
import pytest

from rua.bodies._twohand import contract as C
from rua.bodies.unitree_g1d_dex3 import regrip as RG, spec as S
from rua.skills.recap.judge import check_recap
from rua.skills.uncap.judge import check_uncap
from rua.skills.uncap.scene import outcome_count, thread_count


# ------------------------------------------------------------------------------------------------ the hand
def test_nip_is_a_shape_of_its_own_with_its_own_pad_points():
    assert "nip" in S.SHAPES and S.SHAPE_PADS["nip"] is S.NIP_POINTS and "nip" in S.GRIP_AT_PADS_SHAPES
    assert S.OPPOSING["nip"] == ("index",)                      # the thumb faces the index finger alone
    ap = [o for _, o in S.SHAPES["nip"]["aperture"]]
    assert ap == sorted(ap, reverse=True) and ap[0] > 0.04 and ap[-1] < 0.002       # opens round a 40 mm thing, closes to nothing
    for o in (0.0085, 0.0118, 0.022):
        t = S.aperture_to_t("nip", o)
        assert 0.0 < t < 1.0
        for side in C.HANDS:
            q = S.shape_joint_q(side, "nip", t)
            assert len(q) == 7 and all(math.isfinite(v) for v in q.values())


# ------------------------------------------------------------------------------------------------ the control
def turn(**k):
    return {"control": "turn", "hand": "right", "axis": [0, 0, 1], **k}


def test_regrip_is_taken_and_lets_the_angle_go_beyond_one_grip():
    a = C.validate_action(turn(angle_deg=470, regrip=True), S.SPEC)
    assert a["regrip"] is True and a["angle_deg"] == 470
    assert "regrip" not in C.validate_action(turn(angle_deg=90, regrip=False), S.SPEC)
    with pytest.raises(C.ContractError):
        C.validate_action(turn(angle_deg=C.TURN_ANGLE_MAX_DEG + 1), S.SPEC)            # one grip: the old limit stays
    with pytest.raises(C.ContractError):
        C.validate_action(turn(angle_deg=C.TURN_REGRIP_MAX_DEG + 1, regrip=True), S.SPEC)
    with pytest.raises(C.ContractError):
        C.validate_action(turn(angle_deg=90, regrip="yes"), S.SPEC)


def test_a_body_without_regrip_refuses_it():
    import dataclasses

    with pytest.raises(C.ContractError):
        C.validate_action(turn(angle_deg=90, regrip=True), dataclasses.replace(S.SPEC, turn_regrip=False))
    assert "grip_lost" in C.STOP_REASONS and "NOT_GRIPPING" in C.REFUSE_REASONS


# ------------------------------------------------------------------------------------------------ the judges
class Prim:
    def __init__(self, on, opened=0, closed=0):
        self.on, self.opened, self.closed = [on], [opened], [closed]
        self.held, self.twist, self._blocked, self._grip, self._last_yaw, self._ee = [False], [0.0], [False], [False], [0.0], None
        self.cfg = types.SimpleNamespace(unscrew_rad=math.radians(360), screw_rad=math.radians(360), ee_frame="grasp")

    def step(self):
        pass


class Lab:
    env_index = 0

    def __init__(self, prim):
        self.prim, self.scene = prim, types.SimpleNamespace(containers={"vial_1": "vial_1"})

    def P(self, name):
        return self.prim if name == "vial_1/ScrewCap" else None

    def cap_on(self, n):
        return bool(self.prim.on[0])

    def pose(self, n):
        return (np.array([0.5, 7.0, 0.93 if n.endswith("_cap") else 0.905]), np.array([0.0, 0.0, 0.0, 1.0]))

    def tilt_deg(self, q):
        return 0.0

    def where(self, n):
        return {"place": "analysis_pad", "position": "P6"}, "analysis_pad:P6", {}

    def held(self, n):
        return False


def start(lab):
    return {"container": "vial_1", "where0": lab.where("vial_1")[0], "thread0": thread_count(lab, "vial_1")}


def test_a_recap_whose_cap_was_never_off_is_not_done():
    lab = Lab(Prim(on=True, opened=1, closed=1))
    r = check_recap(lab, start(lab))
    assert r["code"] == "WAS_ON" and not r["success"] and r["progress"] == 0.0


def test_a_recap_turned_on_in_the_step_is_done():
    lab = Lab(Prim(on=False, opened=1))
    ctx = start(lab)
    assert check_recap(lab, ctx)["code"] == "CAP_OFF"
    lab.prim.on, lab.prim.closed = [True], [1]
    r = check_recap(lab, ctx)
    assert r["code"] == "OK" and r["success"] and r["progress"] == 1.0


def test_the_outcome_of_a_turn_says_how_far_the_cap_is_turned():
    from rua.host2.step_session import say

    lab = Lab(Prim(on=True))
    t0 = start(lab)["thread0"]
    lab.prim.twist, lab.prim.held = [math.radians(259.0)], [True]
    r = outcome_count(lab, "vial_1", t0)
    assert r == {"cap_count_deg": 259.0, "cap_needed_deg": 360.0, "cap_gripped": True, "cap_on": True}
    line = say({"control": "turn", "hand": "right", "angle_deg": 470}, dict({"control": "turn", "status": "reached", "turned_deg": 470.0}, **r))
    assert "cap turned 259 of 360 deg (gripped)" in line          # the hand's 470 deg are not the cap's
    lab.prim.on, lab.prim.twist = [False], [0.0]                  # off: the rule is back at 0, the cap was turned all the way
    r = outcome_count(lab, "vial_1", t0)
    assert (r["cap_count_deg"], r["cap_on"]) == (360.0, False)
    t0 = start(lab)["thread0"]                                    # a recap: clockwise counts below zero in the rule
    lab.prim.twist = [math.radians(-120.0)]
    assert outcome_count(lab, "vial_1", t0)["cap_count_deg"] == 120.0
    lab.prim.on, lab.prim.twist = [True], [0.0]
    r = outcome_count(lab, "vial_1", t0)
    assert (r["cap_count_deg"], r["cap_on"]) == (360.0, True)
    assert outcome_count(lab, "beaker_1", None) == {}


def test_an_uncap_needs_the_cap_taken_off_in_the_step():
    lab = Lab(Prim(on=False, opened=3))
    r = check_uncap(lab, start(lab))
    assert r["code"] == "WAS_OFF" and not r["success"] and r["progress"] == 0.0
    lab = Lab(Prim(on=True, opened=3))
    ctx = start(lab)
    assert check_uncap(lab, ctx)["code"] == "CAP_ON"
    lab.prim.on, lab.prim.opened = [False], [4]
    assert check_uncap(lab, ctx)["code"] == "OK"


# ------------------------------------------------------------------------------------------------ what the hand on a cap meets
def _arm(forces):
    """A session with only the contact table of one arm: links x named objects, N (world frame = action frame)."""
    from rua.bodies.unitree_g1d_dex3.session import Session
    s = Session.__new__(Session)
    links, names = ["hand_thumb_2", "hand_index_1"], ["vial", "vial_cap", "rack"]
    f_mat = np.zeros((2, 3, 3))
    for (l, o), f in forces.items():
        f_mat[links.index(l), names.index(o)] = f
    s.si, s.sense_links, s.obj_names = {l: i for i, l in enumerate(links)}, {"right": links}, names
    s.f_mat, s.f_net, s.f_obj, s.RA = f_mat, f_mat.sum(1), -f_mat.sum(0), np.eye(3)
    s.f_raw = (s.f_net, s.f_mat, s.f_obj)
    s.wc = types.SimpleNamespace(pairs=lambda: [])
    return s


def test_the_container_under_a_gripped_cap_is_not_an_obstacle():
    s = _arm({("hand_thumb_2", "vial_cap"): [4, 0, 0], ("hand_index_1", "vial_cap"): [-4, 0, 0], ("hand_index_1", "vial"): [0, 0, 17]})
    assert np.allclose(s.ext_force("right", held="vial_cap"), 0)          # a finger on the shoulder of the vial it lifts by its cap: no stop at 14 N
    assert np.linalg.norm(s.ext_force("right", held=None)) == pytest.approx(17)
    s = _arm({("hand_thumb_2", "vial_cap"): [4, 0, 0], ("hand_index_1", "vial_cap"): [-4, 0, 0], ("hand_index_1", "rack"): [0, 0, 17]})
    assert np.linalg.norm(s.ext_force("right", held="vial_cap")) == pytest.approx(17)      # anything else still counts


def test_a_held_thing_may_be_carried_nearer_to_the_body():
    assert S.CARRY_Y_TRY_M[0] == S.CARRY_Y_M and list(S.CARRY_Y_TRY_M) == sorted(S.CARRY_Y_TRY_M, reverse=True) and S.CARRY_Y_TRY_M[-1] <= 0.16


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("ends", [(0.0, -1.2), (-1.2, 0.8), (0.8, -1.2), (0.0, 0.8)])
def test_a_stroke_goes_one_way_whatever_order_the_arc_was_solved_in(order, ends):
    A = np.linspace(-1.3, 0.9, 45)[::order]
    Q, seen = np.stack([2.0 * A, -A], axis=1), {}

    class Ses:
        dt, J, tgt = 1 / 120, {"a": 0, "b": 1}, [2.0 * ends[0], -ends[0]]

        def hand_pose(self, side):
            return np.zeros(3), np.eye(3)

        def _timing(self, tasks, joints, P, steps, min_total=1.0):
            seen["P"] = P
            return np.linspace(0, min_total, len(P))

        def _servo(self, *a, **k):
            return {"status": "reached", "steps": 1}
    arc = types.SimpleNamespace(side="right", joints=["a", "b"], task=None, axis=np.array([0, 0, 1.0]), pose=None)
    RG._stretch(Ses(), arc, A, Q, *ends, 60.0)
    d = np.diff(seen["P"][:, 0]) * (1 if ends[1] > ends[0] else -1)
    assert (d >= -1e-9).all() and seen["P"][-1, 0] == pytest.approx(2.0 * ends[1])


# ------------------------------------------------------------------------------------------------ a small light thing between two fingertips
class Fingers:
    """What Session._run_fingers uses of a session; the joints follow their targets at once."""
    dt = 1.0 / 120.0

    def __init__(self, names):
        self.J = {n: i for i, n in enumerate(names)}
        self.tgt, self.q, self.qd, self.n = np.zeros(len(names)), np.zeros(len(names)), np.zeros(len(names)), 0
        self.shape = {"right": "nip"}

    def _step(self, n=1):
        self.n += n
        self.q[:] = self.tgt

    def finger_force(self, side):
        return {"thumb": 0.0, "index": 0.0, "middle": 0.0}

    def opening(self, side):
        return 0.02

    def holding(self, side):
        return None

    def _outcome(self, control, status, steps, **k):
        return dict(k, control=control, status=status, steps=steps)


def test_a_small_cap_is_let_go_and_taken_again_along_the_shape_and_slowly():
    from rua.bodies.unitree_g1d_dex3.session import Session

    assert set(S.REGRIP_SMALL_SHAPES) <= set(S.SHAPES) and S.REGRIP_SMALL_RADS < S.FINGER_RATE_RADS
    for o in (0.0072, 0.0184):                                    # the caps of a 2 ml vial and of a 20 ml headspace vial between the pads
        a, b = S.aperture_to_t("nip", o), S.aperture_to_t("nip", o + S.REGRIP_OPEN_M)
        assert 0.0 <= b < a <= 1.0                                # there is room left to open by that much
    goal = {f"right_hand_{j}_joint": 0.2 for j in ("thumb_1", "index_0")}
    quick, slow = Fingers(goal), Fingers(goal)
    n0 = Session._run_fingers(quick, "turn", "right", goal)["steps"]
    n1 = Session._run_fingers(slow, "turn", "right", goal, rate=S.REGRIP_SMALL_RADS)["steps"]
    assert abs((n1 - n0) - 0.2 / slow.dt * (1 / S.REGRIP_SMALL_RADS - 1 / S.FINGER_RATE_RADS)) < 2


# ------------------------------------------------------------------------------------------------ a pose is refused only after the elbow's other places
@pytest.mark.parametrize("found", [False, True])
def test_a_reach_is_refused_only_after_the_elbows_other_places_were_tried(found):
    from rua.bodies.unitree_g1d_dex3.session import Session

    class Planned(Exception):
        pass

    def plan(*a, **k):
        raise Planned

    def ik(tasks, joints, q0, seeds=(), **k):
        asked.append(list(seeds))
        return found and len(asked) == 2, {}, 0.03, 0.0

    s, asked = Session.__new__(Session), []
    s.arm, s.palm, s.tgt = {"right": [f"r{i}" for i in range(7)]}, {"right": "palm"}, None
    s.pAc, s.RAc, s.K = np.zeros(3), np.eye(3), types.SimpleNamespace(fk=lambda q, links: ({"palm": (np.eye(3), np.zeros(3))}, None))
    s.qdict, s._seeds, s._ik_model, s._plan, s._refuse = (lambda t: {}), (lambda sides: ["usual"]), ik, plan, (lambda c, why, text, **k: why)
    go = lambda: Session._go(s, "move", [types.SimpleNamespace(side="right", local=np.zeros(3), ref=None)], [], 10, watch=("right",), what="the right hand")
    if found:
        with pytest.raises(Planned):                              # a solution from the second set goes on to the planner
            go()
    else:
        assert go() == "IK_UNREACHABLE"
    assert asked[0] == ["usual"] and len(asked) == 2 and len(asked[1]) == len(S.REGRIP_ARM_SEEDS)
    assert [asked[1][0][f"r{i}"] for i in range(7)] == [v * m for v, m in zip(S.REGRIP_ARM_SEEDS[0], (1, -1, -1, 1, -1, 1, -1))]      # the left arm's, mirrored


# ------------------------------------------------------------------------------------------------ HOST2_HANDS_COLLIDE: hands that cannot pass through each other
def test_solid_hands_are_the_default_and_the_setting_wins(monkeypatch):
    from rua.bodies._twohand import worldcontact as W
    from rua.bodies.unitree_g1d_dex3 import spec as S

    monkeypatch.delenv("HOST2_HANDS_COLLIDE", raising=False)                                     # solid hands on every body
    assert S.HANDS_COLLIDE and W.hands_collide(S.HANDS_COLLIDE) and W.WorldContact("/World/envs/env_0/Robot", 1 / 120, S.HANDS_COLLIDE).hands
    assert not W.hands_collide()                                                                 # a body that says nothing: as before
    for v, on in (("1", True), ("0", False), ("off", False), ("", True)):
        monkeypatch.setenv("HOST2_HANDS_COLLIDE", v)
        assert W.hands_collide(S.HANDS_COLLIDE) is on


def test_the_solid_pairs_are_arm_against_arm_and_hand_against_trunk():
    from rua.host2.bodies import G1D

    f = lambda a, b: G1D.solid(a, b) or G1D.solid(b, a)
    assert f("left_hand_index_1_link", "right_hand_thumb_2_link") and f("left_wrist_pitch_link", "right_elbow_link")
    assert f("right_hand_palm_link", "torso_link") and f("head_link", "left_hand_middle_0_link")
    assert not f("left_elbow_link", "left_wrist_roll_link") and not f("left_hand_palm_link", "left_hand_index_0_link")      # neighbours of one arm
    assert not f("left_shoulder_pitch_link", "torso_link") and not f("left_elbow_link", "torso_link") and not f("left_shoulder_yaw_link", "right_hand_palm_link")


def test_a_stop_at_the_other_hand_is_named_as_such():
    from rua.bodies._twohand import worldcontact as W

    root = "/World/envs/env_0/Articulations_robot_twohand"
    names = {root: "robot_twohand"}                                                              # the scene knows the body as a thing, too
    assert W.short_name(root + "/Geometry/torso_link/left_elbow_link/left_hand_palm_link", names) == "the left hand"
    assert W.short_name(root + "/Geometry/right_wrist_roll_link", names) == "the right forearm"
    assert W.short_name(root + "/Geometry/AGV_link", names) == "robot_twohand"
    assert W.short_name("/World/envs/env_0/left_rack") == "left_rack"
