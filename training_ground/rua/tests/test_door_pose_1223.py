"""(rua/skills/door/pose.py): one full clear pose of a hand at a door as it stands now: at the handle, on the side to be pushed, for opening and for shutting."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills.door import facts as DF
from rua.skills.door import far as FAR
from rua.skills.door import pose as PO
from rua.tests.test_doors5_1223 import GOAL, room


def at(monkeypatch, v, goal, fits=(("right", "forward", "right"),), hold=56.0, clear=None, follows=None):
    P, s = room(monkeypatch, clear=clear, follows=follows)
    asked = []

    def fits_at(sess, p, where, poses=DF.FITS, seen=None):
        asked.append(tuple(poses))
        seen += [(h, f, m, [0.6, 0.05, 1.0], [0.0, 0.0, 0.0, 1.0], "power", 0.177) for h, f, m in fits if (f, m) in poses]
        return ["x"]
    monkeypatch.setattr(DF, "fits_at", fits_at)
    s.v = v
    monkeypatch.setattr(DF, "moving", lambda sess: (P, "fridge", "door", sess.v, goal))
    return P, s, asked


def test_at_a_shut_door_the_hold_that_goes_farthest_from_the_start_text(monkeypatch):
    deg = {"left": 30.0, "right": 56.0}
    P, s, asked = at(monkeypatch, 0.0, GOAL, follows=lambda bs, h, p, R, c, k, a: deg[h])
    seen = [(h, "forward", "right", [0.6, 0.05, 1.0], [0.0, 0.0, 0.0, 1.0], "power", 0.177) for h in ("left", "right")]
    assert FAR.held_lines(s, P, 0.0, GOAL, seen)
    s.ad.follows = s.ad.stands_so = None                      # nothing is asked again
    r = PO.now(s)
    assert not asked and r["looked"] == 14
    assert r["pose"] == {"at": "its grip", "hand": "right", "shape": "power", "open_mm": 177, "xyz": [0.66, 0.05, 1.0], "fingers": "forward", "palm": "right", "to_deg": 56}


def test_ajar_only_the_ways_that_were_clear_are_asked_again(monkeypatch):
    P, s, asked = at(monkeypatch, 0.0, GOAL)
    FAR.held_lines(s, P, 0.0, GOAL, [("right", "forward", "right", [0.6, 0, 1], [0.0, 0.0, 0.0, 1.0], "power", 0.177)])
    s.v = -math.radians(8.0)
    r = PO.now(s)
    assert asked == [(("forward", "right"),)] and r["looked"] == 2 and r["pose"]["to_deg"] == 90 and r["pose"]["xyz"] != [0.66, 0.05, 1.0]


@pytest.mark.parametrize("goal,side", [(GOAL, "inner"), (0.0, "outer")])
def test_a_leaf_that_stands_open_is_pushed_on_the_side_that_takes_it_there(monkeypatch, goal, side):
    v = -math.radians(60.0)
    P, s, _ = at(monkeypatch, v, goal)
    r = PO.now(s)["pose"]
    c, n = P.leaf(v)[0], DF.outward(P, v)
    p, m, f = (np.asarray(r[k], float) for k in ("xyz", "palm", "fingers"))
    sg = 1.0 if side == "inner" else -1.0
    assert r["at"] == f"its {side} side" and r["shape"] == "open" and r["open_mm"] is None and r["to_deg"] == (90 if side == "inner" else 0)
    assert abs(sg * float((p - c) @ n) + 0.01 + FAR.GAP_M) < 2e-3                          # off that side by the wrist's thickness, the palm to the leaf: the push goes the way it is asked
    assert sg * float(m @ n) > 0.99 and float(m @ P.toward(c, 1.0 if goal >= v else -1.0)) > 0.9
    assert float(f @ (np.array([0.70, 0.60, 0.0]) - np.array([p[0], p[1], 0.0]))) > 0.0     # the fingers toward the hinge


def test_the_open_leaf_has_the_place_the_text_names(monkeypatch):
    v = -math.radians(60.0)
    P, s, _ = at(monkeypatch, v, GOAL)
    F, r = FAR.flat(s, P, v, GOAL, float(P.leaf(v)[0][2])), PO.now(s)["pose"]
    assert np.allclose(r["xyz"], F[r["hand"]]["at"], atol=1e-3) and np.allclose(r["palm"], F[r["hand"]]["palm"], atol=1e-2)


def test_beside_the_handle_when_that_is_in_the_way(monkeypatch):
    v, z0 = -math.radians(60.0), 1.0
    P, s, _ = at(monkeypatch, v, 0.0, clear=lambda bs, h, p, R, *a: {"room": abs(p[2] - z0) > 0.2, "part": "x"})
    r = PO.now(s)
    assert abs(r["pose"]["xyz"][2] - z0) == pytest.approx(0.25) and r["looked"] == 7


def test_where_no_hold_fits_a_side_a_push_drives(monkeypatch):
    P, s, _ = at(monkeypatch, 0.0, GOAL, fits=())
    monkeypatch.setattr(FAR, "push_sides", lambda *a, **k: [({"c": np.array([0.66, 0.05, 1.1]), "n": np.array([0.0, 0.0, 1.0])}, True)])
    r = PO.now(s)["pose"]
    assert r["at"] == "a side of its grip" and r["palm"] == [0.0, 0.0, -1.0] and r["xyz"] == [0.66, 0.05, round(1.1 + FAR.GAP_M, 3)] and abs(r["fingers"][2]) < 1e-6 and r["to_deg"] is None


def test_none_found_says_how_many_were_looked_at(monkeypatch):
    P, s, _ = at(monkeypatch, -math.radians(60.0), 0.0, clear=lambda *a: {"room": False, "part": "x"})
    assert PO.now(s) == {"pose": None, "looked": 18}


def test_a_hand_that_holds_it_needs_none(monkeypatch):
    P, s, _ = at(monkeypatch, 0.0, GOAL)
    assert PO.now(s, {"touch": [["right", "thumb 2", "its grip", 9.0], ["right", "index 1", "its grip", 8.0]]}) is None
    assert PO.now(s, {"touch": [["right", "thumb 2", "its grip", 9.0], ["left", "index 1", "its grip", 8.0]]}) is not None


def test_kept_until_the_part_or_the_base_moves(monkeypatch):
    v = -math.radians(60.0)
    n = []
    P, s, _ = at(monkeypatch, v, 0.0, clear=lambda *a: n.append(1) or {"room": True, "part": None})
    a, k = PO.now(s), len(n)
    s.v = v + math.radians(1.0)
    assert PO.now(s) is a and len(n) == k
    s.v = v + math.radians(3.0)
    assert PO.now(s) is not a and len(n) > k
    k = len(n)
    s.observe = lambda: {"state": {"hands": {"left": {"xyz": [0.3, 0.2, 1.0]}, "right": {"xyz": [0.3, -0.2, 1.0]}}}}
    PO.now(s)                                                        # the hands are known now: asked once, then kept while they stay within 5 cm
    a, k = PO.now(s), len(n)
    s.observe = lambda: {"state": {"hands": {"left": {"xyz": [0.32, 0.2, 1.0]}, "right": {"xyz": [0.3, -0.2, 1.0]}}}}
    assert PO.now(s) is a and len(n) == k
    s.observe = lambda: {"state": {"hands": {"left": {"xyz": [0.4, 0.2, 1.0]}, "right": {"xyz": [0.3, -0.2, 1.0]}}}}
    assert PO.now(s) is not a and len(n) > k
    k = len(n)
    s.ad.base_xy_yaw = lambda bs: (0.05, 0.0, 0.0)
    PO.now(s)
    assert len(n) > k


# ------------------------------------------------------------------------------------- the room question without the way there (around.Finder.goal_only)
def test_whether_the_place_has_room_is_the_same_answer_without_the_search_for_a_way():
    from rua.tests import test_around_1222 as T

    F = T.finder([T.BENCH, T.WALL, T.box("/r/cup", -1, (0.80, -0.35, 1.1), (0.5, 0.5, 1.4)), T.box("/r/bar", -1, (0.52, -0.2, 1.1), (0.016, 0.016, 0.3))])
    rng, q, seen = np.random.default_rng(3), T.rest(), []
    F._reach_, F._reach = F._reach, lambda *a, **k: seen.append(1) or F._reach_(*a, **k)
    inside = 0
    for _ in range(14):
        side = "left" if rng.random() < 0.5 else "right"
        p = (rng.uniform(0.3, 0.7), rng.uniform(-0.1, 0.4) * (1 if side == "left" else -1), rng.uniform(0.85, 1.3))
        try:
            x, g, R = T.solve(F, q, side, p, F.b["arms"][side], None)
        except AssertionError:                                          # the arm does not reach it
            continue
        J = F.b["arms"][side]
        Q = T.swing(np.array([q[k] for k in J]), x)
        F.goal_only = False
        a = F.way(J, q, Q, [(side, g, R)], T.ROOT)
        F.goal_only, n = True, len(seen)
        b = F.way(J, q, Q, [(side, g, R)], T.ROOT)
        assert len(seen) == n                                           # no search
        said = [None if w is None else w.info.get("goal_inside") for w in (a, b)]
        assert said[0] == said[1]
        inside += bool(said[0])
    assert inside >= 1


def test_the_look_asks_only_that_and_gives_the_finder_back(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import around as AW
    from rua.bodies.unitree_g1d_dex3 import spec as S
    from rua.host2 import bodies as BO

    f, was = NS(goal_only=False), []
    monkeypatch.setattr(AW, "on", lambda: True)
    monkeypatch.setattr(AW, "finder", lambda ses: f)
    monkeypatch.setattr(S, "shape_joint_q", lambda *a: {})
    cls = next(c for c in vars(BO).values() if isinstance(c, type) and "stands_so" in vars(c))
    ad = cls.__new__(cls)

    class Ses:
        M = {"left": np.eye(3)}

        def qdict(self, q=None):
            return {}
    monkeypatch.setattr(cls, "would", lambda self, *a: was.append(f.goal_only) or (_ for _ in ()).throw(RuntimeError("x")), raising=False)
    with pytest.raises(RuntimeError):
        ad.stands_so(Ses(), "left", [0.5, 0.1, 1.0], np.eye(3), "open")
    assert was == [True] and f.goal_only is False


def near_only(monkeypatch, mm, value="1"):
    """A grip like the furnace's bar: no hand has room at its middle, from mm in front of it on one has (HOST2_FITS_NEAR)."""
    monkeypatch.setenv("HOST2_FITS_NEAR", value)
    P, s, _ = at(monkeypatch, 0.0, GOAL)
    from rua.host2.labtask.stand_clear import grip_index
    B, asked = P.boxes(0.0)[grip_index(P)], []
    c, n = np.asarray(B[0], float), DF.outward(P, 0.0)

    def fits_at(sess, p, where, poses=DF.FITS, seen=None):
        d = 1e3 * float((np.asarray(p, float) - c) @ n)
        asked.append(round(d))
        if d > mm - 1e-6 and ("forward", "right") in poses:
            seen.append(("right", "forward", "right", list(np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + np.asarray(sess._o0(), float)), float)), [0.0, 0.0, 0.0, 1.0], "pinch", 0.1))
        return ["x."]
    monkeypatch.setattr(DF, "fits_at", fits_at)
    from rua.skills.door import near as NR
    monkeypatch.setattr(NR, "openings_at", lambda sess, p, poses=None: 5 if 1e3 * float((np.asarray(p, float) - c) @ n) > mm - 1e-6 else 0)
    monkeypatch.setattr(FAR, "hold_at", lambda sess, h, xyz, q, shape: [float(x) for x in xyz])      # (the stub hand's grip point is where it stands)
    return P, s, asked, np.asarray(s.ad.to_action(s.bs, c + np.asarray(s._o0(), float)), float), n


@pytest.mark.parametrize("told_before", [True, False])
def test_in_front_of_the_middle_the_look_names_that_place(monkeypatch, told_before):
    P, s, asked, mid, n = near_only(monkeypatch, 8)
    if told_before:                                                                         # the start text has asked already: its hold is taken
        seen = []
        DF.fits_line(s, P, 0.0, seen=seen)
        assert FAR.held_lines(s, P, 0.0, GOAL, seen)
        asked.clear()
    r = PO.now(s)["pose"]
    assert r["at"] == "its grip" and float(np.linalg.norm(np.asarray(r["xyz"]) - mid)) == pytest.approx(0.008, abs=1.1e-3)
    assert asked == ([] if told_before else [0, 8])


def test_a_grip_with_room_at_its_middle_keeps_it(monkeypatch):
    P, s, asked, mid, _ = near_only(monkeypatch, 0)
    assert np.allclose(PO.now(s)["pose"]["xyz"], mid, atol=6e-4) and asked == [0]


def test_without_the_switch_nothing_in_front_is_asked(monkeypatch):
    P, s, asked, mid, _ = near_only(monkeypatch, 8, value="0")
    r = PO.now(s)["pose"]
    assert asked == [0] and (r is None or r["at"] != "its grip")



@pytest.mark.parametrize("v_deg,goal", [(0.0, GOAL), (-60.0, GOAL), (-60.0, 0.0)])
def test_a_hand_that_holds_something_is_not_named(monkeypatch, v_deg, goal):
    P, s, _ = at(monkeypatch, math.radians(v_deg), goal, fits=(("left", "forward", "right"), ("right", "forward", "right")))
    first = PO.now(s)["pose"]["hand"]
    other = "left" if first == "right" else "right"
    s.observe = lambda: {"state": {"hands": {first: {"holding": "xrd_holder_1"}, other: {"holding": None}}}}
    assert PO.now(s)["pose"]["hand"] == other                                      # what was looked up before is not said again: a hand has been filled since
    s.observe = lambda: {"state": {"hands": {h: {"holding": "x"} for h in ("left", "right")}}}
    r = PO.now(s)
    assert r is None or r["pose"] is None
