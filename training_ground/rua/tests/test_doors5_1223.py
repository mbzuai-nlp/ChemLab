"""HOST2_DOOR_FACTS5: how far each hold takes a leaf, and an open hand on its inner side: where it has room, how far round it gets."""
import math
import re
from types import SimpleNamespace as NS

import numpy as np

from rua.skills.door import facts as DF
from rua.skills.door import far as FAR
from rua.skills.door.swing import Part

LEAF = [((0.70, 0.30, 1.0), np.eye(3), (0.01, 0.30, 0.9)), ((0.66, 0.05, 1.0), np.eye(3), (0.008, 0.008, 0.1))]      # hinge at y 0.6, the bar at the free edge
GOAL = -math.radians(90.0)                               # it opens toward the robot (-x), clockwise seen from above


def room(monkeypatch, follows=None, clear=None, hits=None):
    from rua.skills import _facts as AF
    from rua.skills.door import swing as SW
    P = Part("revolute", (0.70, 0.60, 0.0), (0, 0, 1.0), LEAF, opens=-1.0)
    monkeypatch.setattr(AF, "closing", lambda s: NS(of_hand=lambda g, h: g, grip_from_point=lambda s: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(AF, "shape_points", lambda s: {"pinch": [0.0, 0.0, 0.0], "power": [0.0, 0.0, 0.0], "open": [0.0, 0.0, 0.0]})
    monkeypatch.setattr(AF, "at", lambda s, p: [float(x) for x in p])
    monkeypatch.setattr(SW, "body_hits", lambda s, skip=(): hits or (lambda *_a: []))
    ad = NS(hands=lambda bs: ("left", "right"), to_action=lambda bs, p: np.asarray(p, float), base_xy_yaw=lambda bs: (0.0, 0.0, 0.0),
            follows=follows or (lambda bs, h, p, R, c, k, deg: abs(deg)), stands_so=clear or (lambda bs, h, p, R, *a: {"room": True, "part": None}))
    return P, NS(ad=ad, bs=None, _o0=lambda: [0.0, 0.0, 0.0], reward_mem={}, observe=lambda: {"state": {"hands": {}}})


def test_nothing_is_said_or_asked_without_the_switch(monkeypatch):
    monkeypatch.delenv("HOST2_DOOR_FACTS5", raising=False)
    assert not FAR.on()
    d = {"goes": [0, 1, 0], "side": "inner", "there": []}
    assert DF.now_text(dict(d)) == DF.now_text(dict(d, flat="")) and "open hand" not in DF.now_text(d)
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    assert FAR.on() and DF.now_text(dict(d, flat="X Y")).count("; X Y") == 1


def test_every_hold_that_stands_clear_says_how_far_it_takes_the_leaf(monkeypatch):
    deg = {"left": 65.2, "right": None}
    P, s = room(monkeypatch, follows=lambda bs, h, p, R, c, k, a: deg[h] if a == -90.0 else 1 / 0)
    q = [0.0, 0.0, 0.0, 1.0]
    seen = [("left", "left", "forward", [0.6, 0, 1], q, "pinch", 0.05), ("left", "left", "forward", [0.6, 0, 1], q, "power", 0.1), ("right", "left", "forward", [0.6, 0, 1], q, "pinch", 0.05)]
    (t,) = FAR.held_lines(s, P, 0.0, GOAL, seen)
    assert "90 deg asked" in t and t.endswith("fingers left, palm forward: 65 deg in the left hand.") and "nothing in the way counted" in t
    s.ad.stands_so = lambda bs, h, p, R, shape, wide: {"room": False, "part": "head_link"} if (shape, wide) == ("pinch", 0.05) else 1 / 0
    (t,) = FAR.held_lines(s, P, 0.0, GOAL, seen)
    assert t.endswith("fingers left, palm forward: none in the left hand (the robot's head has no room there).")
    deg["left"] = None
    assert FAR.held_lines(s, P, 0.0, GOAL, seen) == [] == FAR.held_lines(s, P, 0.0, GOAL, [])
    del s.ad.follows                                     # a body that cannot say it
    assert FAR.held_lines(s, P, 0.0, GOAL, seen) == []


def test_the_open_hand_is_on_the_inner_side(monkeypatch):
    P, s = room(monkeypatch)
    v = -math.radians(60.0)
    F = FAR.flat(s, P, v, GOAL, 1.0)
    assert set(F) == {"left", "right"} and set(F["left"]) == {"at", "fingers", "palm", "to_deg"}
    c, R, h = P.leaf(v)
    n, e, p = DF.outward(P, v), DF.free_edge(P, v, 1.0), np.asarray(F["left"]["at"])
    assert abs(float((p - c) @ n) + 0.01 + FAR.GAP_M) < 1e-6                                     # in front of its inner side, the wrist's thickness off it
    assert abs(P.radius(p - n * float((p - c) @ n)) - (P.radius(e) - FAR.IN_M[0])) < 0.002       # so far in from the free edge
    f, m = np.asarray(F["left"]["fingers"]), np.asarray(F["left"]["palm"])
    assert float(m @ n) > 0.999 and float(f @ (np.array([0.70, 0.60, 1.0]) - e)) > 0.0            # the palm to the leaf, the fingers toward the hinge
    assert round(F["left"]["to_deg"]) == 90


def test_at_the_start_only_the_reach_is_said_no_place(monkeypatch):
    asked = []

    def follows(bs, h, p, R, c, k, a):
        asked.append(a)
        return {"left": 40.0, "right": None}[h]
    P, s = room(monkeypatch, follows=follows, clear=lambda *a: 1 / 0)                              # room is not asked: the robot may still move
    (t,) = FAR.start_lines(s, P, 0.0, GOAL, 1.0)
    assert "with the leaf at 45 deg" in t and t.endswith("to 85 deg in the left hand.") and "[" not in t and "nothing in the way counted" in t
    assert all(abs(a + 45.0) < 1e-6 for a in asked)
    P, s = room(monkeypatch, follows=follows)
    now, t = FAR.start_lines(s, P, -math.radians(70.0), GOAL, 1.0)                                # it stands further open already: from there, and the place the [target] line gives for it, from the first turn on
    assert "with the leaf at 70 deg" in t and now.startswith("As the leaf stands now: with its grip point at [") and "go round with the leaf to " in now
    assert FAR.start_lines(s, P, GOAL, 0.0, 1.0) == []                                            # to be shut
    P, s = room(monkeypatch, follows=lambda *a: None)
    assert FAR.start_lines(s, P, 0.0, GOAL, 1.0) == []


def test_a_place_without_room_is_not_told(monkeypatch):
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    P, s = room(monkeypatch, clear=lambda bs, h, p, R: {"room": h == "right"})
    t = FAR.now_words(s, P, -math.radians(60.0), GOAL, 1.0)
    assert t.count("with its grip point at [") == 1 and "(right hand)" in t and "round with the leaf to 90 deg" in t and "no room there for the left hand, or out of its reach" in t
    P, s = room(monkeypatch, clear=lambda bs, h, p, R: {"room": False})
    t = FAR.now_words(s, P, -math.radians(60.0), GOAL, 1.0)
    assert "[" not in t and "no room there for the left or the right hand" in t


def test_hands_at_one_place_are_one_entry(monkeypatch):
    P, s = room(monkeypatch, follows=lambda bs, h, p, R, c, k, a: {"left": 28.0, "right": 30.0}[h])
    t = FAR.flat_words(FAR.flat(s, P, -math.radians(60.0), GOAL, 1.0))
    assert t.count("with its grip point at") == 1 and "(left or right hand)" in t and t.endswith("to 88 deg (left), 90 deg (right)")


def test_the_farthest_place_is_told_when_none_gets_to_the_end(monkeypatch):
    tried = []

    def follows(bs, h, p, R, c, k, a):
        tried.append(h)
        return {1: 12.0, 2: 20.0, 3: 5.0}[tried.count(h)]
    P, s = room(monkeypatch, follows=follows)
    F = FAR.flat(s, P, -math.radians(60.0), GOAL, 1.0)
    assert len(tried) == 6 and round(F["left"]["to_deg"]) == 80


def test_only_a_leaf_that_is_being_opened_and_stands_open(monkeypatch):
    P, s = room(monkeypatch)
    assert FAR.now_words(s, P, -math.radians(5.0), GOAL, 1.0) == ""                              # no hand behind it yet
    assert FAR.now_words(s, P, -math.radians(60.0), 0.0, 1.0) == ""                              # being shut
    assert FAR.now_words(s, P, -math.radians(89.0), GOAL, 1.0) == ""                             # there
    slide = Part("prismatic", (0, 0, 0), (0, 0, 1.0), LEAF, opens=1.0)
    assert FAR.now_words(s, slide, 0.1, 0.4, 1.0) == ""


def test_worked_out_again_when_the_robot_or_the_leaf_has_moved(monkeypatch):
    n = []
    P, s = room(monkeypatch, clear=lambda bs, h, p, R: n.append(h) or {"room": True})
    hand = {"left": {"xyz": [0.3, 0.2, 1.0]}}
    s.observe = lambda: {"state": {"hands": hand}}
    a = FAR.now_words(s, P, -math.radians(60.0), GOAL, 1.0)
    assert FAR.now_words(s, P, -math.radians(60.5), GOAL, 1.0) == a and len(n) == 2
    hand["left"] = {"xyz": [0.3, 0.25, 1.0]}
    FAR.now_words(s, P, -math.radians(60.5), GOAL, 1.0)
    assert len(n) == 4
    assert FAR.now_words(s, P, -math.radians(65.0), GOAL, 1.0) != a


def test_what_of_the_robot_stands_in_the_leafs_way_now(monkeypatch):
    shoulder = np.array([0.35, 0.50, 1.0])               # the leaf passes there at about 74 deg

    def hits(c, R, h):
        return ["left_shoulder_roll_link"] if np.all(np.abs((shoulder - np.asarray(c)) @ np.asarray(R)) <= np.asarray(h) + 0.02) else []
    P, s = room(monkeypatch, hits=hits)
    t = FAR.in_way(s, P, -math.radians(40.0), GOAL)
    m = re.search(r"turned to (\d+) deg the leaf would meet it \(left shoulder roll\)", t)
    assert m and 66 <= int(m.group(1)) <= 78, t
    P, s = room(monkeypatch)
    assert FAR.in_way(s, P, -math.radians(40.0), GOAL) == ""


def test_the_target_line_says_when_the_part_stands_inside_the_judges_tolerance(monkeypatch):
    d = {"goes": [0.0, 1.0, 0.0], "value": math.radians(87.0), "asked": math.radians(90.0), "tol": 0.06, "slides": False}
    monkeypatch.delenv("HOST2_DOOR_FACTS5", raising=False)
    assert "3 deg to go" in DF.now_text(dict(d)) and "inside" not in DF.now_text(dict(d))
    monkeypatch.setenv("HOST2_DOOR_FACTS5", "1")
    assert "3 deg to go, inside the tolerance now" in DF.now_text(dict(d))
    for v in (86.4, 93.6):
        assert "inside" not in DF.now_text(dict(d, value=math.radians(v)))
    assert "inside" in DF.now_text(dict(d, value=0.195, asked=0.2, tol=0.006, slides=True)) and "inside" not in DF.now_text({k: x for k, x in d.items() if k != "tol"})


def test_where_no_hold_fits_the_sides_a_push_drives_are_named(monkeypatch):
    from rua.skills import _facts as AF

    P0, s = room(monkeypatch)
    monkeypatch.setattr(AF, "way", lambda _s, n: [round(float(x), 1) + 0.0 for x in n])
    leaf = ((0.626, 0.0, 1.282), np.eye(3), (0.018, 0.197, 0.147))                                    # the furnace's door: hinged below, a bar across its top that leaves 11 mm behind it
    bar = ((0.579, 0.0, 1.395), np.eye(3), (0.016, 0.146, 0.016))
    P = Part("revolute", (0.608, 0.0, 1.135), (0, -1.0, 0), [leaf, bar], opens=1.0, friction=0.98)
    t = FAR.push_lines(s, P, 0.0, math.radians(90.0))
    assert len(t) == 1 and "the side of its grip that looks along [0.0, 0.0, 1.0] (292 x 32 mm, its middle at [0.579, 0.0, 1.411])" in t[0]
    need = re.search(r"pushed along \[0.0, 0.0, -1.0\] with (\d+) N or more", t[0])
    assert need and 32 <= int(need.group(1)) <= 36                                                   # 0.98 N m / 29 mm
    ring = [((0.5 + 0.06 * math.cos(q), 0.06 * math.sin(q), 1.0), np.array([[math.cos(q), -math.sin(q), 0], [math.sin(q), math.cos(q), 0], [0, 0, 1.0]]), (0.004, 0.008, 0.03)) for q in np.linspace(0, 2 * math.pi, 25)[:-1]]
    C = Part("prismatic", (0.5, 0.0, 1.0), (-0.8, 0, -0.6), ring, opens=1.0, friction=0.1)
    t = FAR.push_lines(s, C, 0.2, 0.0)[0]                                                            # back in: against the near side of its round wall, named once, at the place next to the robot
    m = re.search(r"looks along \[-1.0, 0.0, 0.0\] \(made of (\d+) pieces, the one nearest to the robot at \[([\d.]+), ", t)
    assert m and 3 <= int(m.group(1)) <= 7 and float(m.group(2)) < 0.30, t
    assert "N or more" not in t and t.count("the side of") <= 2


def test_the_flat_hand_is_told_in_the_three_angles_too(monkeypatch):
    """the angles were worked out from the two directions with roll 0 in 24 of 33 moves: the palm looked down."""
    import re

    from rua.host2 import hand_words as HW

    P, s = room(monkeypatch)
    for deg in (30.0, 60.0, 85.0):
        F = FAR.flat(s, P, -math.radians(deg), GOAL, 1.0)
        w = FAR.flat_words(F)
        y, p, r = (float(x) for x in re.search(r", which is yaw_deg (-?\d+), pitch_deg (-?\d+), roll_deg (-?\d+) \(", w).groups())
        R = np.array(HW.rot(HW.orientation({"yaw_deg": y, "pitch_deg": p, "roll_deg": r}, None)))
        f, m = F["left"]["fingers"], F["left"]["palm"]
        assert float(R[:, 0] @ f) > 0.999 and float(-R[:, 2] @ m) > 0.999 and abs(r) > 80.0


def test_a_hand_is_on_a_side_only_in_front_of_the_leaf(monkeypatch):
    P, s = room(monkeypatch)
    v = -math.radians(60.0)
    c, n = P.leaf(v)[0], DF.outward(P, v)
    assert FAR.before(s, P, v, c - 0.10 * n) and FAR.before(s, P, v, c + 0.30 * n)
    e = DF.free_edge(P, v, 1.0)
    out = (e - c) / np.linalg.norm(e - c)
    assert FAR.before(s, P, v, e + 0.05 * out - 0.05 * n) and not FAR.before(s, P, v, e + 0.15 * out - 0.05 * n)
    assert not FAR.before(s, P, v, [-0.2, -0.3, 1.0])                    # behind the robot
