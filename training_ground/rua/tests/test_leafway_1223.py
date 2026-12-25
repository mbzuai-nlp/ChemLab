"""(part of HOST2_TURN_LED; the three cases): with the hand on the bar of the L9 furnace's flap the trunk leans over it and the flap's bar came down on the robot's own head at 58 to 78 deg.
The leaf that goes round with the hand is looked at against head and trunk: a turn ends before it, the start text's number too."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies._twohand.roomshapes import BALL, BOX, HULL, PILL, ROD, hull_planes
from rua.bodies.unitree_g1d_dex3 import closing as CL
from rua.bodies.unitree_g1d_dex3 import follow as FO
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import leafway as LW
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2 import hand_words as HW
from rua.tests.test_doors6_1223 import ses  # noqa: F401 - the robot's model without a simulator

I, NO = np.eye(3), np.zeros((0, 4))
HINGE, AXIS, GRIP = np.array([0.608, -0.02, 1.135]), np.array([0.0, -1.0, 0.0]), np.array([0.579, -0.02, 1.395])
FLAP = [(np.array([0.626, -0.02, 1.282]), I, np.array([0.020, 0.1975, 0.1475])), (GRIP, I, np.array([0.016, 0.146, 0.016]))]
R_ = KM.rot_axis(np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0), 0.7)
C_, H_, K_ = np.array([0.4, -0.1, 1.0]), np.array([0.02, 0.10, 0.05]), R_[:, 1]
CORNERS = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * H_ @ R_.T + C_


@pytest.mark.parametrize("kind, piece, inside", [
    (BOX, (BOX, np.concatenate([R_.T, H_[:, None]], 1), C_, np.zeros(3), 0.0, 0.0), lambda d: np.all(np.abs(d @ R_) <= H_, axis=1)),
    (HULL, (HULL, hull_planes(CORNERS), C_, np.zeros(3), 0.0, 0.0), lambda d: np.all(np.abs(d @ R_) <= H_, axis=1)),
    (BALL, (BALL, NO, C_, np.zeros(3), 0.05, 0.0), lambda d: np.linalg.norm(d, axis=1) <= 0.05),
    (ROD, (ROD, NO, C_, K_, 0.03, 0.1), lambda d: (np.abs(d @ K_) <= 0.1) & (np.linalg.norm(d - (d @ K_)[:, None] * K_, axis=1) <= 0.03)),
    (PILL, (PILL, NO, C_, K_, 0.03, 0.1), lambda d: np.linalg.norm(d - np.clip(d @ K_, -0.1, 0.1)[:, None] * K_, axis=1) <= 0.03)])
def test_a_point_is_inside_a_piece_where_the_distance_is_not_above_zero(kind, piece, inside):
    x = np.random.default_rng(kind).uniform(-0.15, 0.15, (4000, 3)) + C_
    f, i = LW._far(piece, x), inside(x - C_)
    assert i.any() and np.all(f[i] < 1e-6) and np.all(f[~i] > -1e-6)


def test_the_leaf_goes_round_with_the_turn():
    s = NS(RAc=I, pAc=np.zeros(3))
    L = LW.of_boxes(s, FLAP, AXIS, HINGE, math.radians(90.0))
    q = HINGE + KM.rot_axis(AXIS, math.radians(45.0)) @ (GRIP - HINGE)              # where the bar is half way
    r = np.array([0.0])
    assert L.gap(0.5, q[None], r) < -0.01 and L.gap(0.0, q[None], r) > 0.05 and L.gap(0.0, GRIP[None], r) < -0.01 and L.gap(1.0, GRIP[None], r) > 0.05
    assert L.gap(0.5, q[None], np.array([0.03])) == pytest.approx(L.gap(0.5, q[None], r) - 0.03)
    assert LW.of_boxes(s, [], AXIS, HINGE, 1.0) is None


def test_the_flap_stops_before_the_head_and_the_other_hand_has_the_whole_way(ses, monkeypatch):          # noqa: F811
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    q = HW.orientation({"fingers": "up", "palm": "forward"}, [0.0, 0.0, 0.0, 1.0])
    ask = lambda hand, leaf: FO.follow_deg(ses, hand, HW.shift([0.567, -0.02, 1.395], q, CL.of_hand(CL.grip_from_point("pinch"), hand), -1.0), np.array(HW.rot(q)), HINGE, AXIS, 90.0,  # noqa: E731
                                           fingers=("pinch", 0.032), leaf=leaf)
    monkeypatch.setattr(ses, "M", {h: np.array(S.PALM_IN_HAND[h]) for h in ("left", "right")}, raising=False)
    FO._SAID.clear()
    bare, right, left = ask("right", None), ask("right", FLAP), ask("left", FLAP)
    assert bare > 84.0 and 60.0 < right < 80.0                                       # by hand (an earlier version): the head met the flap at 78 deg
    assert left > 88.0                                                               # by hand: 0 to 88 deg in one turn


def test_the_leaf_is_the_body_thumb_and_fingers_press_on(monkeypatch):
    """A knuckle on the cabinet's front beside the bar can press harder than the grip: what is gripped has the thumb on it too."""
    from rua.bodies._twohand.roomshapes import RoomShapes
    from rua.bodies.unitree_g1d_dex3 import around as AW
    M = np.eye(4)
    M[3, :3] = [0.6, 0.0, 1.2]
    room = RoomShapes.of_rows([("/w/house", 0, "Cube", {"a": np.array([0.3, 0.3, 0.3])}, np.eye(4)), ("/w/door", 1, "Cube", {"a": np.array([0.02, 0.2, 0.15])}, M)], ["/w/house", "/w/door"],
                              [(np.eye(3), np.zeros(3))] * 2)
    room.poses = lambda: (room.R0, room.t0)
    monkeypatch.setattr(AW, "on", lambda: True)
    monkeypatch.setattr(AW, "finder", lambda s: NS(_room=lambda: room))
    pairs = [{"link": "right_hand_thumb_2_link", "other": "/w/door", "force": np.array([12.0, 0, 0])}, {"link": "right_hand_index_1_link", "other": "/w/door", "force": np.array([12.0, 0, 0])},
             {"link": "right_hand_index_0_link", "other": "/w/house", "force": np.array([40.0, 0, 0])}, {"link": "head_link", "other": "/w/house", "force": np.array([90.0, 0, 0])}]
    s = NS(on_fixed=lambda h: h == "right", finger_links={"right": {"thumb": ["right_hand_thumb_2_link"], "index": ["right_hand_index_0_link", "right_hand_index_1_link"]}}, wc=NS(pairs=lambda: pairs),
           RAc=I, pAc=np.zeros(3), root_R=I, root_p=np.zeros(3), log=lambda m: pytest.fail(m))
    L = LW.in_hand(s, "right", AXIS, HINGE, 1.0)
    assert len(L.pieces) == 1 and L.gap(0.0, np.array([[0.6, 0.0, 1.2]]), np.array([0.0])) == pytest.approx(-0.02) and L.gap(0.0, np.zeros((1, 3)), np.array([0.0])) > 0.5
    assert LW.in_hand(s, "left", AXIS, HINGE, 1.0) is None
    said = []
    s.log, s.wc = said.append, None
    assert LW.in_hand(s, "right", AXIS, HINGE, 1.0) is None and "leafway" in said[0]           # a look that fails changes nothing and is written down


@pytest.mark.parametrize("cut, made", [(0.7, "room"), (0.1, "led")])
def test_a_way_with_more_room_for_the_arm_is_told_and_kept_only_as_far_as_the_hand_is_clear(ses, monkeypatch, cut, made):          # noqa: F811
    """the way was kept uncut (the next turn went past the told end), and a way that the hand ends earlier than the one before took its place."""
    from rua.bodies.unitree_g1d_dex3 import led as LED
    from rua.bodies.unitree_g1d_dex3 import turn_room as TR
    from rua.tests.test_turn_room_1223 import HEAD, H, W, stand
    s, _p, _R = stand(ses, HEAD[:1], monkeypatch)
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    monkeypatch.setenv("HOST2_ARM_ROOM", "1")
    js, went = list(s.arm[H]), []
    way = lambda share, by: np.array([s.q[[s.J[n] for n in js]] + by * x for x in np.linspace(0.0, share, int(round(share * 20)) + 1)])      # noqa: E731
    ends = {"room": way(cut, 0.10)[-1], "led": way(0.6, 0.02)[-1]}
    monkeypatch.setattr(LED, "longer", lambda ses_, side, task, ref, m, now, **k: (way(0.6, 0.02), 0.6, js, now[3], "torso"))
    monkeypatch.setattr(TR, "clearer", lambda ses_, side, task, ref, m, now, deg: (way(0.9, 0.10), 0.9, js, now[3]))
    monkeypatch.setattr(LED, "again", lambda ses_, side, plan, leaf=None: (way(cut, 0.10), cut, js, plan[3], "head"))
    s._timing, s._servo = lambda *a, **k: 1, lambda c, tasks, joints, n, path=None, **k: went.append(path) or {"status": "reached"}
    s.grip_centre = lambda h: W + [0.3, 0.0, 0.0]          # a leaf's swing, the hand on nothing that is fixed (ARM_ROOM does not look at a door's bar)
    s.on_fixed = lambda h: False
    out = s._do_turn({"control": "turn", "hand": H, "axis": [0, 0, 1.0], "center": W.tolist(), "angle_deg": -30.0, "speed_deg_s": 30.0, "max_steps": 400})
    assert out["status"] == "stopped" and out["own_part"] == {"room": "head", "led": "torso"}[made] and len(went) == 1
    assert np.abs(went[0][-1] - ends[made]).max() < 0.004


@pytest.mark.parametrize("off, held, asked", [(0.30, None, True), (0.30, "beaker_1", False), (0.0, None, False)])
def test_the_led_plan_is_for_a_leafs_swing_only(ses, monkeypatch, off, held, asked):          # noqa: F811
    """a pour gained 1.6 deg by it and paid with 63 deg of the waist; caps and valves turn about the hand's own line."""
    from rua.bodies.unitree_g1d_dex3 import led as LED
    from rua.tests.test_turn_room_1223 import HEAD, H, W, stand
    s, _p, _R = stand(ses, HEAD[:1], monkeypatch)
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    monkeypatch.delenv("HOST2_ARM_ROOM", raising=False)
    n = []
    monkeypatch.setattr(LED, "longer", lambda ses_, side, task, ref, m, now, **k: n.append(k["swing"]) or (*now, None))
    s._timing, s._servo = lambda *a, **k: 1, lambda c, tasks, joints, m, path=None, **k: {"status": "reached"}
    s.gripped, s.grip_centre = (lambda h: held if h == H else None), (lambda h: W + [off, 0.0, 0.0])
    s._do_turn({"control": "turn", "hand": H, "axis": [0, 0, 1.0], "center": W.tolist(), "angle_deg": -30.0, "speed_deg_s": 30.0, "max_steps": 400})
    assert n == ([True] if asked else [])


def test_next_to_nothing_is_asked_again_from_where_a_move_brings_the_hand(ses, monkeypatch):          # noqa: F811
    """The vacuum oven's door (lab 1): told 6 deg for the hold with which one turn made 77: the one IK from the hanging arm sat at a joint's end."""
    q = HW.orientation({"fingers": "right", "palm": "forward"}, [0, 0, 0, 1.0])
    R = np.array(HW.rot(q))
    x = np.array(HW.shift([0.622, 0.049, 1.23], q, CL.of_hand(CL.grip_from_point("pinch"), "right"), -1.0))
    tgt = ses.tgt.copy()
    for n, v in zip(ses.arm["right"], (0.525, -1.244, -1.191, -0.811, 1.908, 0.636, -0.536)):          # as the arm hangs when a step begins
        tgt[ses.J[n]] = v
    monkeypatch.setattr(ses, "tgt", tgt)
    monkeypatch.setattr(ses, "M", {h: np.array(S.PALM_IN_HAND[h]) for h in ("left", "right")}, raising=False)
    ask = lambda **k: FO._follow_deg(ses, "right", x, R, [0.681, -0.5, 0.0], [0, 0, 1.0], 85.9, fingers=("pinch", 0.027), **k)          # noqa: E731
    monkeypatch.setenv("HOST2_TURN_LED", "0")
    assert ask() < 15.0                                    # as built
    monkeypatch.setenv("HOST2_TURN_LED", "1")
    assert ask() > 70.0
    n = []
    monkeypatch.setattr(FO, "_follow_one", lambda *a: n.append(a) or 40.0)
    assert ask() == 40.0 and len(n) == 1                   # a hold that goes further than that is not worked out twice
