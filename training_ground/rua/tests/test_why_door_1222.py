"""the training signal of door / lid / sash between "a hand is near it" and "it moves" (rua/skills/door/swing.py, reward.py)."""
import importlib
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _reward as RW
from rua.skills.door import swing as SW

E = np.eye(3)
RAIL = 0.043                                           # the bar's middle stands this far out of the leaf


def cabinet(friction=6.0):
    """A leaf 0.6 wide hinged at its left (y = +0.3) in the plane x = 0.6, its outer side looking at the robot (-x), a bar at its free side."""
    leaf = ([0.61, 0.0, 1.0], E, [0.01, 0.3, 0.9])
    bar = ([0.6 - RAIL + 0.008, -0.25, 1.0], E, [0.008, 0.008, 0.1])
    posts = [([0.6 - 0.02, -0.25, 1.0 + z], E, [0.02, 0.006, 0.006]) for z in (-0.09, 0.09)]
    return SW.Part("revolute", [0.6, 0.3, 0.0], [0, 0, 1.0], [leaf, bar, *posts], 0.0, 0.0, friction)       # the value grows as the free edge comes out (to -x)


def sash():
    glass = ([0.6, 0.0, 1.4], E, [0.003, 0.6, 0.4])
    ledge = ([0.58, 0.0, 1.035], E, [0.02, 0.6, 0.006])
    return SW.Part("prismatic", [0.6, 0.0, 1.0], [0, 0, 1.0], [glass, ledge], 0.0, 0.0, 11.0)


def claw(p, name="claw", tip=0.0):
    p = np.asarray(p, float)
    return RW.Hand(name, p, {"a": p + [tip, 0.0, 0.0]}, None, None, 0.1)


def phi(part, v, p, mem, goal=1.5, start=0.0, ok=False, touches=(), hits=None, monkeypatch=None):
    mem.setdefault("swing", part)
    mem.setdefault("part_links", ("Art", ("leaf",)))
    r = {"success": ok, "code": "DOOR_SHORT", "instrument": "i", "joint": "j", "value": v, "start": start, "goal": goal}
    ctx = dict(hands=[claw(p)], mem=mem, readout=r, touches=lambda: list(touches), body_hits=hits)
    return importlib.import_module("rua.skills.door.reward").phi(None, ctx)


def push(at, f_on_part):
    f = np.asarray(f_on_part, float)
    return {"hand": "claw", "prim": "Art/leaf", "n": float(np.linalg.norm(f)), "at": at, "f": list(-f)}


# ------------------------------------------------------------------------------------------------ geometry
def test_the_part_turns_the_way_its_value_grows():
    p = cabinet()
    e0, e1 = p.move([0.6, -0.3, 1.0], 0.0), p.move([0.6, -0.3, 1.0], math.pi / 2)
    assert np.allclose(e0, [0.6, -0.3, 1.0]) and np.allclose(e1, [1.2, 0.3, 1.0])
    assert np.allclose(p.toward([0.6, -0.3, 1.0], -1.0), [-1.0, 0.0, 0.0])


def opened(p):
    """The same cabinet with the axis turned round, so that a growing value brings the free edge toward the robot."""
    return SW.Part("revolute", p.point, -p.axis, p._b, 0.0, 0.0, p.friction)


def test_shut_leaf_is_opened_by_the_back_of_its_bar_only():
    p = opened(cabinet())
    fs = SW.faces(p, 0.0, 1.0)
    assert len(fs) == 1 and fs[0]["n"] @ [1.0, 0.0, 0.0] > 0.99 and 0.02 < fs[0]["room"] < 0.04       # looks at the leaf, a finger's room
    x_back = fs[0]["c"][0]
    assert SW.face_dist([x_back + 0.005, -0.25, 1.0], fs[0]) == pytest.approx(0.005, abs=1e-6)         # behind the bar
    front = SW.face_dist([x_back - 0.03, -0.25, 1.0], fs[0])
    assert front > 0.03 and not SW.in_front([x_back - 0.03, -0.25, 1.0], fs[0])                          # before the bar: the way round it


def test_a_leaf_that_stands_ajar_can_be_pushed_from_inside():
    p = opened(cabinet())
    big = [f for f in SW.faces(p, math.radians(12), 1.0) if f["h"].max() > 0.5]
    assert len(big) == 1 and big[0]["room"] > 0.1
    pt = big[0]["c"] - big[0]["n"] * 0.05                                                                # on the outer side of the leaf
    assert SW.face_dist(pt, big[0]) > 0.25                                                              # the way round is by the free edge, not by the hinge
    ends = {round(float(p.radius(0.5 * (a + b))), 2) for a, b in big[0]["edges"]}
    assert min(ends) > 0.2


def test_shutting_is_a_push_on_the_outer_side():
    p = opened(cabinet())
    fs = SW.faces(p, math.pi / 2, -1.0)
    assert any(f["h"].max() > 0.5 for f in fs) and all(f["n"] @ p.toward(f["c"], -1.0) < -0.5 for f in fs)


def test_a_sash_goes_up_by_the_under_side_of_its_ledge_and_down_by_its_top():
    s = sash()
    up, down = SW.faces(s, 0.0, 1.0), SW.faces(s, 0.4, -1.0)
    assert up and all(f["n"][2] < -0.99 for f in up) and any(abs(f["c"][2] - 1.029) < 1e-6 for f in up)
    assert not any(abs(f["c"][2] - 1.0) < 1e-6 for f in up)                                             # its lower edge stands on the sill: no room
    assert any(abs(f["c"][2] - 1.0 - 0.4 - 0.0) < 1e-6 for f in SW.faces(s, 0.4, 1.0))                     # raised: there is
    assert down and all(f["n"][2] > 0.99 for f in down)


def test_effort_has_the_sign_of_the_asked_way():
    p = opened(cabinet())
    at = [0.565, -0.25, 1.0]
    e, n = SW.pushes(p, [push(at, [-10.0, 0.0, 0.0])], 1.0)
    assert e == pytest.approx(10.0 * 0.55, rel=0.02) and n == pytest.approx(10.0)
    assert SW.pushes(p, [push(at, [10.0, 0.0, 0.0])], 1.0)[0] < -5.0
    assert SW.pushes(sash(), [push([0.58, 0, 1.03], [0.0, 0.0, 8.0])], 1.0)[0] == pytest.approx(8.0)


# ------------------------------------------------------------------------------------------------ phi
def test_phi_grows_along_an_opening_by_the_bar():
    p, mem = opened(cabinet()), {}
    f = lambda v, at, **k: phi(p, v, at, mem, **k)["phi"]
    x = 0.6 - RAIL + 0.016                                                                              # the bar's back
    way = [f(0.0, [0.2, 0.1, 1.2]), f(0.0, [0.35, -0.1, 1.1]), f(0.0, [0.5, -0.2, 1.0]), f(0.0, [0.56, -0.3, 1.0]), f(0.0, [x + 0.01, -0.26, 1.0])]
    pull = [f(0.0, [x + 0.01, -0.25, 1.0], touches=[push([x, -0.25, 1.0], [-n, 0.0, 0.0])]) for n in (3.0, 7.0, 12.0)]
    move = [f(v, p.move([x + 0.01, -0.25, 1.0], v)) for v in (0.01, 0.03, 0.1, 0.4, 0.9, 1.3)]
    v = way + pull + move
    assert v[0] < 0.05 and all(a < b for a, b in zip(v, v[1:])), v
    assert max(b - a for a, b in zip(v[:8], v[1:9])) < 0.14 and v[-1] < 0.96                                # no stage is worth more than a third of the others
    assert f(1.45, [0.0, 0.5, 1.2], ok=True) == 1.0


def test_pressing_the_leaf_shut_is_worth_only_its_nearness():
    p, mem = opened(cabinet()), {}
    f = lambda at, **k: phi(p, 0.0, at, mem, **k)
    f([0.2, 0.1, 1.2])
    a = f([0.59, -0.1, 1.0])
    b = f([0.59, -0.1, 1.0], touches=[push([0.6, -0.1, 1.0], [40.0, 0.0, 0.0])])
    c = f([0.59, 0.1, 1.0], touches=[push([0.6, 0.1, 1.0], [40.0, 0.0, 0.0])])
    assert b["phi"] == a["phi"] < 0.17 and b["terms"]["push"] == 0.0 and c["phi"] < b["phi"]                    # nearer to the bar is nearer


@pytest.mark.parametrize("at,force", [([0.63, -0.2, 1.0], [-20.0, 0.0, 0.0]), ([0.63, -0.29, 0.8], [-14.0, 0.0, 0.0])])
def test_pushing_the_inner_side_counts_like_pulling_the_bar(at, force):
    p, mem = opened(cabinet()), {}
    phi(p, 0.0, [0.2, 0.1, 1.2], mem)
    v = 0.02
    q = p.move(at, v)
    r = phi(p, v, q, mem, touches=[push(q, force)])
    assert r["terms"]["push"] > 0.4 and r["phi"] > 0.4


def test_waving_at_it_earns_nothing_twice():
    p, mem = opened(cabinet()), {}
    pts = [[0.2, 0.1, 1.2], [0.5, -0.2, 1.0], [0.2, 0.1, 1.2], [0.5, -0.2, 1.0], [0.2, 0.1, 1.2]]
    v = [phi(p, 0.0, q, mem)["phi"] for q in pts]
    assert v[0] == v[2] == v[4] and v[1] == v[3]


def test_what_the_part_has_done_stays_when_the_hand_leaves():
    p, mem = opened(cabinet()), {}
    phi(p, 0.0, [0.2, 0.1, 1.2], mem)
    near = phi(p, 0.3, p.move([0.575, -0.25, 1.0], 0.3), mem)["phi"]
    far = phi(p, 0.3, [0.0, 0.8, 1.2], mem)["phi"]
    assert near - 0.05 <= far < near and far > 0.45


def test_the_wrong_way_and_past_the_goal_count_back():
    p, mem = opened(cabinet()), {}
    a = [0.575, -0.25, 1.0]
    x0 = phi(p, 0.4, p.move(a, 0.4), mem, start=0.4)["phi"]
    assert phi(p, 0.2, p.move(a, 0.2), mem, start=0.4)["phi"] < x0
    m = {}
    phi(p, 0.0, a, m, goal=1.0)
    assert phi(p, 1.3, a, m, goal=1.0)["phi"] < phi(p, 0.9, a, m, goal=1.0)["phi"] < 1.0


def body_box(lo, hi):
    """A robot body as one upright box: does a part's box (sampled) reach into it."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)

    def hits(c, R, h):
        g = np.array([[a, b, e] for a in np.linspace(-1, 1, 21) for b in np.linspace(-1, 1, 3) for e in np.linspace(-1, 1, 21)]) * np.asarray(h)
        for axes in (g, g[:, [2, 0, 1]] * 0 + np.array([[a, b, e] for a in np.linspace(-1, 1, 3) for b in np.linspace(-1, 1, 21) for e in np.linspace(-1, 1, 21)]) * np.asarray(h)):
            P = np.asarray(c) + axes @ np.asarray(R).T
            if np.any(np.all((P > lo) & (P < hi), axis=1)):
                return ["torso"]
        return []
    return hits


def test_the_body_in_the_leafs_way_is_measured_and_standing_back_is_worth_something():
    p, mem = opened(cabinet()), {}
    near, back = body_box([-0.3, -0.25, 0.0], [0.45, 0.25, 1.4]), body_box([-0.9, -0.25, 0.0], [-0.1, 0.25, 1.4])
    s, at, what = SW.free_way(p, 0.0, 1.5, near)
    assert 0.0 < s < 0.6 and what == "torso" and at == pytest.approx(1.5 * s)
    assert SW.free_way(p, 0.0, 1.5, back) == (1.0, None, None)
    off, backs = (lambda b: np.array([b, 0.0, 0.0])), [0.05 * i for i in range(15)]
    none = lambda c, R, h: []                                     # a body whose trunk is never in the way: only the standing body counts
    b, share = SW.stand_back(p, 0.0, 1.5, near, none, off, backs)
    assert share == 1.0 and 0.2 <= b <= 0.5
    b2, _ = SW.stand_back(p, 0.0, 1.5, near, near, off, backs)    # all of it leans: that much further back
    assert b2 == pytest.approx(b + SW.LEAN_M, abs=0.051)
    assert SW.stand_back(p, 0.0, 1.5, near, near, off, backs[:int(b / 0.05) + 2])[0] == pytest.approx(b)      # not that much room behind it: the place where the standing body is clear
    a = phi(p, 0.0, [0.0, 0.3, 1.2], mem, hits=near)
    c = phi(p, 0.0, [0.0, 0.3, 1.2], mem, hits=back)
    assert a["phi"] < 0.03 and c["phi"] == pytest.approx(a["phi"] + 0.05 * (1 - s), abs=1e-3) and a["terms"]["met_body"] == 1


def test_what_leans_is_what_stands_above_the_foot():
    foot, trunk = body_box([-0.3, -0.25, 0.0], [0.3, 0.25, 0.4]), body_box([-0.1, -0.2, 0.7], [0.1, 0.2, 1.4])
    hits = lambda c, R, h: (["chassis"] if foot(c, R, h) else []) + (["torso"] if trunk(c, R, h) else [])
    lean = SW.leaning(hits, 0.0, 0.0)
    all_of_it = (np.array([0.0, 0.0, 0.8]), np.eye(3), np.array([0.5, 0.5, 0.8]))
    assert sorted(hits(*all_of_it)) == ["chassis", "torso"] and lean(*all_of_it) == ["torso"]


def test_the_line_after_a_turn_says_where_the_leaf_is_and_what_is_on_it():
    from rua.skills import _now as NW
    from rua.skills.door import facts as DF
    p = opened(cabinet())
    e0, e1 = DF.free_edge(p, 0.0, 1.1), DF.free_edge(p, 0.3, 1.1)
    assert e0[2] == pytest.approx(1.1) and p.radius(e0) == pytest.approx(p.radius(e1)) and 0.05 < np.linalg.norm(e1 - e0) < 0.3
    d = {"kind": "joint", "name": "door of c", "slides": False, "value": 0.08, "asked": 1.57, "tol": 0.05, "at": [0.3, 0.1, 1.0], "what": "its grip", "goes": [-0.98, 0.2, 0.0], "edge": [0.33, 0.03, 1.0],
         "gap_mm": 43.7, "hands": [{"hand": "left", "grip": [0.25, 0.1, 1.0], "to": [0.05, 0.0, 0.0], "on": []}], "touch": [["left", "index 1", "its door's grip", 12.3]]}
    s = NW.text(d)
    assert "from here moving along [-0.98, +0.20, +0.00] toward the asked value" in s and "free edge at [0.330, 0.030, 1.000], 44 mm from where it shuts" in s
    assert "the left hand's index 1 on its door's grip (12 N)" in s and "from the left hand's grip point its grip is [+0.050" in s
    assert "phi" not in s and NW.text({k: v for k, v in d.items() if k not in ("goes", "edge", "gap_mm", "hands", "touch")}).endswith("its grip centred at [0.300, 0.100, 1.000]")


def test_where_placed_walks_are_on_the_stand_is_on(monkeypatch):
    from rua.host2.labtask import stand_clear as ST
    for walk, own, want in ((None, None, False), ("1", None, True), ("1", "0", False), ("0", None, False), (None, "1", True)):
        for k, v in (("HOST2_WALK_PLACE", walk), ("HOST2_STAND_CLEAR", own)):
            monkeypatch.delenv(k, raising=False) if v is None else monkeypatch.setenv(k, v)
        assert ST.on() is want
    assert ST.before_verb(NS(), {"verb_class": "door"}) == {}          # a port without a simulator: nothing


def test_a_latched_door_is_opened_at_its_button():
    from rua.skills.door import latch as L
    p, mem = opened(cabinet()), {}
    pos = np.zeros((1, 2))
    lt = NS(state="latched", row={"button": "oven_door_button_joint"}, b=1, lo=0.0, hi=0.002, art=NS(data=NS(joint_pos=pos)))
    face = {"c": np.array([0.6, 0.6, 1.0]), "n": np.array([-1.0, 0.0, 0.0]), "ax": np.array([[0, 1.0, 0], [0, 0, 1.0]]), "h": np.array([0.01, 0.01]),
            "edges": [(np.array([0.6, 0.6, 1.0]),) * 2], "room": 1.0, "box": -1}
    mem.update(swing=p, part_links=("Art", ("leaf",)), latch_face=face)
    r = {"success": False, "code": "DOOR_SHORT", "instrument": "i", "joint": "j", "value": 0.0, "start": 0.0, "goal": 1.5}

    def f(at):
        ctx = dict(hands=[claw(at)], mem=mem, readout=r, touches=list, body_hits=None, body=NS(door_latch=lt))
        return importlib.import_module("rua.skills.door.reward").phi(None, ctx)
    v = [f([0.2, 0.2, 1.2])["phi"], f([0.5, 0.5, 1.0])["phi"], f([0.6, 0.6, 1.0])["phi"]]
    pos[0, 1] = 0.0006
    v.append(f([0.6, 0.6, 1.0])["phi"])
    assert all(a < b for a, b in zip(v, v[1:])) and f([0.6, 0.6, 1.0])["terms"]["latched"] == 1 and L.BUTTON_DOWN == 0.5


def test_a_part_without_a_description_keeps_the_plain_shape(monkeypatch):
    monkeypatch.setattr(RW, "grip_box", lambda *a: (np.array([0.5, 0.0, 1.0]), E, np.array([0.01, 0.05, 0.01])))
    monkeypatch.setattr(RW, "touches_part", lambda *a: 3.0)
    assert phi(None, 0.0, [0.5, 0.0, 1.0], {})["phi"] == pytest.approx(0.35)


def test_nothing_here_names_a_robot():
    from pathlib import Path
    t = (Path(SW.__file__).read_text() + Path(importlib.import_module("rua.skills.door.reward").__file__).read_text()).lower()
    assert not any(w in t for w in ("unitree", "g1d", "g1-d", "h2plus", "dex3", "franka"))


# ------------------------------------------------------------------------------------------------ valve, press, the feedback line
def test_valve_moment_in_the_asked_sense(monkeypatch):
    m = importlib.import_module("rua.skills.valve.reward")
    monkeypatch.setattr(RW, "link_box", lambda inner, art, joint, ctx: (ctx["mem"].setdefault("turn_link", "wheel") and np.array([0.5, 0.0, 1.0]), E, np.array([0.03, 0.03, 0.01])))
    monkeypatch.setattr(m, "axis_of", lambda *a: (np.array([0.5, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]), 0.3))
    inner = NS(env=NS(scene={"valvehead_c": NS(cfg=NS(prim_path="/World/envs/env_.*/Valve_c"))}))
    mem = {}

    def f(p, deg=0.0, force=None, sense=-1):
        t = [] if force is None else [{"hand": "claw", "prim": "Valve_c/wheel", "n": 9.0, "at": [0.53, 0.0, 1.0], "f": [-x for x in force]}]
        r = {"success": False, "cylinder": "c", "joint": "j", "need_deg": 72.0, "turned_deg": deg * sense, "sense": sense}
        return m.phi(inner, dict(hands=[claw(p)], mem=mem, readout=r, touches=lambda: t))["phi"]
    way = [f([0.1, 0.3, 1.2]), f([0.4, 0.1, 1.0]), f([0.53, 0.0, 1.0])]
    wrong, half, full = f([0.53, 0, 1.0], force=[0.0, 9.0, 0.0]), f([0.53, 0, 1.0], force=[0.0, -5.0, 0.0]), f([0.53, 0, 1.0], force=[0.0, -12.0, 0.0])
    turn = [f([0.1, 0.3, 1.2], d) for d in (2, 10, 40, 70)]
    v = way + [wrong, half, full] + turn
    assert v[0] < 0.05 and all(a < b for a, b in zip(v, v[1:])) and v[-1] < 0.95, v


def test_press_says_which_piece_of_the_panel_was_met():
    from rua.skills.press import facts as PF
    k = lambda y: {"c": np.array([0.42, y, 0.79]), "n": np.array([0, 0, 1.0]), "u": np.array([1.0, 0, 0]), "v": np.array([0, 1.0, 0]), "hu": 0.006, "hv": 0.006}
    F = {"tare": k(0.09), "zero": k(0.05)}
    assert PF.met(F, ["tare"], [0.421, 0.091, 0.79]) == "its key tare, the asked one"
    assert PF.met(F, ["tare"], [0.421, 0.051, 0.79]) == "its key zero, not an asked one"
    assert PF.met(F, ["tare"], [0.42, 0.101, 0.79]) == "its case, 11 mm from the centre of tare"


def test_a_touch_key_says_how_far_the_fingers_end_is_from_its_face():
    from rua.skills.press import facts as PF
    F = {"on": {"c": np.array([0.42, 0.09, 0.79]), "n": np.array([-1.0, 0, 0]), "u": np.array([0, 1.0, 0]), "v": np.array([0, 0, 1.0]), "hu": 0.006, "hv": 0.006, "kind": "zone"}}
    who = "its key on, the asked one"
    assert PF.end_text(F, ["on"], who, [[0.411, 0.09, 0.79], [0.3, 0.2, 0.9]]) == " (the finger's end is 9.0 mm in front of its face)"
    assert PF.end_text(F, ["on"], who, [[0.421, 0.09, 0.79]]) == " (the finger's end is 1.0 mm behind its face)"
    assert PF.end_text(F, ["on"], who, [[0.42, 0.09, 0.826]]).endswith("30 mm beside it)")
    assert PF.end_text(F, ["on"], "its case", [[0.42, 0.09, 0.79]]) == "" and PF.end_text(F, ["on"], who, []) == ""
    F["on"]["kind"] = "joint"
    assert PF.end_text(F, ["on"], who, [[0.411, 0.09, 0.79]]) == ""                    # a key that moves says itself how far it went in


def test_a_leaf_of_every_width_has_a_place_from_which_it_is_pushed_shut():
    """12-22: with 0.42 m kept free for the waiting hands a 0.60 m leaf had none (acids, reagent, glassware cupboards), and the hands began on its inner side."""
    from rua.skills.door import swing as SW
    (_xa, xb), _yw, _z = SW.WAIT_M
    assert 0.31 < xb <= 0.36                                                                    # the waiting fingers end at 0.31


def test_the_facts_say_turned_how_a_hand_has_the_grip_between_its_fingers(monkeypatch):
    """12-22: a bar 27 mm out of the leaf: with the fingers forward no hand has it at its grip point, across it and with the palm to the leaf one has."""
    from types import SimpleNamespace as NS

    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF
    P = NS(boxes=lambda v: [(np.array([0.7, 0.3, 1.0]), np.eye(3), np.array([0.01, 0.3, 0.9])), (np.array([0.66, 0.02, 1.0]), np.eye(3), np.array([0.008, 0.008, 0.1]))], v0=0.0)
    asked = []

    def openings(_bs, hand, poses):
        R = np.asarray(poses["pinch"][1], float)
        f, m = HW.word([R[i][0] for i in range(3)]), HW.word([-R[i][2] for i in range(3)])
        asked.append((hand, f, m))
        if m == "down":
            return {}                                                            # the arm does not get there: not said at all
        return {"pinch": [0.04, 0.055] if m == "forward" and f in ("left", "right") else [], "power": []}
    monkeypatch.setattr(AF, "closing", lambda s: NS(of_hand=lambda g, h: g, grip_from_point=lambda s: [0.0, 0.0, 0.0]))
    monkeypatch.setattr(AF, "shape_points", lambda s: {"pinch": [0.0, 0.0, 0.0], "power": [0.0, 0.0, 0.0]})
    ad = NS(openings=openings, hands=lambda bs: ("left", "right"), to_action=lambda bs, p: p)
    s = NS(ad=ad, bs=None, _o0=lambda: [0.0, 0.0, 0.0])
    (t,) = DF.fits_line(s, P, 0.0)
    assert "fingers left or right, palm forward (left or right hand): pinch open 40 to 55 mm." in t and len(asked) == 14
    assert "Turned so it does touch something, however far open: fingers forward, palm left; fingers forward, palm right; fingers up or down, palm forward" in t and "palm down" not in t
    P1 = NS(boxes=lambda v: P.boxes(v)[:1], v0=0.0)                              # a leaf without a grip of its own
    assert DF.fits_line(s, P1, 0.0) == []
    ad.openings = lambda *_a: {}
    assert DF.fits_line(s, P, 0.0) == []


def test_a_bar_between_thumb_and_fingers_is_not_called_nothing():
    """12-22, 27B at a cupboard: the bar stood between thumb and fingers, the line said "holding nothing", the model let go and began again."""
    from rua.host2 import step_session as SS
    from rua.skills.door import facts as DF
    a = {"control": "hand", "hand": "left", "shape": "pinch", "value": -1}
    o = {"control": "hand", "hand": "left", "status": "stopped", "reason": "contact", "fingers_stopped": {"thumb": True, "index": True, "middle": True}, "measured_opening_m": 0.018,
         "stopped_on": {"thumb": "cup", "index": "cup", "middle": "cup"}, "fingers_on": "its door's grip", "between": "its door's grip", "hands": {"left": {"xyz": [0.6, 0.0, 1.0]}}}
    t = SS.say(a, o)
    assert "its door's grip is between its thumb and its fingers" in t and "holding nothing" not in t and "the fingers touch" not in t
    t = SS.say(a, dict(o, fingers_on="its door's grip (a push on it there moves it toward the asked value); its door, edge, 61 mm from the grip's middle"))
    assert "the fingers touch its door, edge, 61 mm" in t and "moves it toward" not in t
    t = SS.say(a, {k: v for k, v in o.items() if k != "between"})
    assert "holding nothing" in t and "the fingers touch its door's grip" in t
    assert DF.action_closes(o) and not DF.action_closes({"fingers_stopped": {"thumb": True, "index": False}}) and not DF.action_closes({"fingers_stopped": {"thumb": False, "index": True}})


def test_the_feedback_names_the_piece_that_was_met_and_what_the_part_did():
    from rua.host2 import step_session as SS
    a = {"control": "move", "hand": "left", "xyz": [0.4, 0.1, 1.0]}
    o = {"control": "move", "status": "stopped", "reason": "contact", "contact_by": "left", "contact_on": "hand_index_1", "contact_with": "fridge_4c", "contact_at": [0.38, 0.1, 1.0],
         "contact_force_n": 18.0, "contact_limit": 14.0, "contact_part": "its door, outer side, 90 mm from the grip's middle (a push on it there moves it away from the asked value)",
         "part": {"name": "fridge_4c's door", "was": 0.0, "now": 12.4, "unit": "deg"}, "hands": {"left": {"xyz": [0.33, 0.1, 1.0]}}}
    s = SS.say(a, o)
    assert "met fridge_4c (its door, outer side, 90 mm from the grip's middle" in s and "(this motion ends at 14 N)" in s and "in this call fridge_4c's door went from 0 to 12.4 deg" in s
    assert "in this call" not in SS.say(a, dict(o, part={"name": "d", "was": 0.0, "now": 0.2, "unit": "deg"}))
    s = SS.say({"control": "hand", "hand": "left", "shape": "hook", "value": -1}, {"control": "hand", "status": "stopped", "fingers_stopped": {"index": True}, "fingers_on": "its door's grip"})
    assert "the fingers touch its door's grip" in s


def test_the_piece_met_is_named_by_side(monkeypatch):
    from rua.skills.door import facts as DF
    p = opened(cabinet())
    sess = NS(step={"instrument": "i", "gesture": {"joint": "j", "unit": "u"}}, _swing_grip=(np.array([0.565, -0.25, 1.0]), None))
    m = lambda v, goal: (p, "u", "door", v, goal)
    assert DF.met(sess, [0.6, -0.1, 1.0], m(0.0, 1.5)).startswith("its door, outer side, 154 mm from the grip's middle (a push on it there moves it away")
    assert DF.met(sess, [0.6 - RAIL + 0.016, -0.25, 1.0], m(0.0, 1.5)) == "its door's grip (a push on it there moves it toward the asked value)"
    q = p.move([0.62, -0.1, 1.0], 1.0)
    assert "inner side" in DF.met(sess, q, m(1.0, 1.5)) and "toward" in DF.met(sess, q, m(1.0, 1.5)) and "away from" in DF.met(sess, q, m(1.0, 0.0))
    assert DF.met(sess, [0.6, 0.9, 1.0], m(0.0, 1.5)) == "its fixed body, not its door"


# ---- 12-22 17:40: a door that is to be shut is pushed from its outer side: the walk puts the robot there
def _flat_robot(to, b):
    """The walk's own place at the origin of the axes: ahead +x, left +y; the robot `to` to the left and `b` back."""
    import numpy as np
    return lambda p, t, k: np.asarray(p) + np.array([k, -t, 0.0])


def _reach_disc(p):
    import numpy as np
    return (np.hypot(p[:, 0], np.abs(p[:, 1]) - 0.15) < 0.85) & (p[:, 2] > 0.5) & (p[:, 2] < 1.6)


def test_the_robot_stands_where_a_waiting_hand_is_in_front_of_the_side_to_push():
    import numpy as np

    from rua.skills.door import swing as SW

    # a cupboard door 0.55 m wide, hinged on the left at (0.45, 0.33), standing open 90 deg toward the robot; shut it lies along -y at x 0.45
    leaf = (np.array([0.45, 0.33 - 0.275, 1.0]), np.eye(3), np.array([0.01, 0.275, 0.8]))
    part = SW.Part("hinge", np.array([0.45, 0.33, 1.0]), np.array([0.0, 0.0, -1.0]), [leaf], v0=0.0, shut=0.0, friction=6.0)
    v = np.pi / 2
    ready = [(0.22, 0.25, 1.15), (0.22, -0.25, 1.15)]
    tos, backs = [round(0.05 * i, 2) for i in range(-16, 17)], [round(0.05 * i, 2) for i in range(15)]
    c = part.boxes(v)[0][0]
    assert c[0] < 0.25 and abs(c[1] - 0.33) < 0.02                                              # it stands out toward the robot
    got = SW.pushing_side(part, v, 0.0, _flat_robot(0, 0), lambda q: q, ready, _reach_disc, tos, backs)
    assert got
    to, b = got[0]
    y = 0.33 - to                                                                               # where the leaf stands from there, to the robot's left
    assert y < 0.25 - 0.06 + 0.02                                                               # a waiting hand is on its outer side (further left than the leaf)
    assert not SW.pushing_side(part, 0.0, v, _flat_robot(0, 0), lambda q: q, ready, _reach_disc, tos, backs)   # a shut one is pulled: no such place


def test_no_pushing_side_where_no_hand_reaches():
    import numpy as np

    from rua.skills.door import swing as SW

    leaf = (np.array([0.45, 0.33 - 0.275, 1.0]), np.eye(3), np.array([0.01, 0.275, 0.8]))
    part = SW.Part("hinge", np.array([0.45, 0.33, 1.0]), np.array([0.0, 0.0, -1.0]), [leaf], v0=0.0, shut=0.0, friction=6.0)
    ready = [(0.22, 0.25, 1.15), (0.22, -0.25, 1.15)]
    assert SW.pushing_side(part, np.pi / 2, 0.0, _flat_robot(0, 0), lambda q: q, ready, lambda p: np.zeros(len(p), bool), [0.0, 0.3], [0.0, 0.3]) == []


# ---- 12-22 17:45: a turn the joints allow only in part is made as far as they allow
def test_a_turn_is_made_as_far_as_the_joints_allow(monkeypatch):
    from rua.host2 import step_session as SS

    a = {"control": "turn", "hand": "left", "axis": [0, 0, -1], "angle_deg": 90, "push_n": 15}
    no = {"status": "refused", "reason": "IK_UNREACHABLE", "reachable_deg": 23.5}
    assert SS.turn_part(a, no) == 23.0 and SS.turn_part(dict(a, angle_deg=-90), dict(no, reachable_deg=-23.5)) == -23.0
    assert SS.turn_part(a, dict(no, reachable_deg=3.0)) is None                      # next to nothing: refused, as before
    assert SS.turn_part(dict(a, regrip=True), no) is None                            # goes on with the grip of its own accord
    assert SS.turn_part(a, {"status": "reached"}) is None and SS.turn_part(dict(a, control="move"), no) is None
    monkeypatch.setenv("RUA_TURN_PART", "0")
    assert SS.turn_part(a, no) is None
    said = SS.say(a, {"status": "stopped", "reason": "joint_limit", "turned_deg": 22.8, "part_deg": 23.0, "message": ""})
    assert "turned 23 deg of the 90 deg asked" in said and "23 deg of it" in said


# ---- 12-22 17:55: a shut door reads -0.00001 rad as often as +0.00001: its outer side stays its outer side
def test_the_outer_side_of_a_shut_door_does_not_hang_on_the_sign_of_zero():
    import numpy as np

    from rua.skills.door import facts as DF
    from rua.skills.door import swing as SW

    leaf = (np.array([0.45, 0.055, 1.0]), np.eye(3), np.array([0.01, 0.275, 0.8]))
    lining = (np.array([0.47, 0.055, 1.0]), np.eye(3), np.array([0.012, 0.25, 0.75]))                  # as thick a piece behind it: no handle
    for opens in (1.0, 0.0):
        part = SW.Part("hinge", np.array([0.45, 0.33, 1.0]), np.array([0.0, 0.0, -1.0]), [leaf, lining], friction=0.04, opens=opens)
        for v in (-2e-5, 0.0, 2e-5):
            assert DF.outward(part, v)[0] < -0.9                                                          # toward the robot, where it swings to
    part = SW.Part("hinge", np.array([0.45, 0.33, 1.0]), np.array([0.0, 0.0, 1.0]), [leaf, lining], opens=-1.0)   # one whose value falls as it opens
    assert all(DF.outward(part, v)[0] < -0.9 for v in (-1e-5, 1e-5))


def test_two_fingers_on_the_instrument_are_not_a_thing_in_the_hand():
    import types as T

    from rua.host2.labtask import stand_clear as SCL

    inner = T.SimpleNamespace(env=T.SimpleNamespace(scene=T.SimpleNamespace(rigid_objects={"vial_2ml_5": object()})))
    assert SCL.carried(inner, ["agilent_gc8890b"]) == [] and SCL.carried(inner, ["agilent_gc8890b", "vial_2ml_5"]) == ["vial_2ml_5"]
    assert SCL.carried(T.SimpleNamespace(), ["vial_2ml_5"]) == ["vial_2ml_5"]                              # no scene to ask: as before


# ---- 12-22 18:05: a leaf that stands open says from which side a push moves it the right way, and which hands are there
def test_the_target_line_says_the_side_of_an_open_leaf():
    from rua.skills.door import facts as DF

    d = {"goes": [-1.0, 0.0, 0.0], "edge": [0.42, -0.34, 1.1], "gap_mm": 46.2, "hands": [], "touch": [], "side": "inner", "there": []}
    s = DF.now_text(d)
    assert "a push on its inner side moves it toward the asked value, one on its outer side away from it; on its inner side now: no hand" in s
    assert DF.now_text(dict(d, side="outer", there=["left"])).endswith("on its outer side now: the left hand")
    assert "both hands" in DF.now_text(dict(d, there=["left", "right"])) and "push" not in DF.now_text({k: v for k, v in d.items() if k not in ("side", "there")})


def test_the_grip_of_the_door_beside_it_is_named():
    """12-22, acids cupboard: a hand sent to the left door's grip met the right door's, 10 cm beside it, and was told "its fixed body, not its door"."""
    from rua.skills.door import facts as DF

    left, right = opened(cabinet()), cabinet()
    right._b = [(b[0] + np.array([0.0, -0.61, 0.0]), b[1], b[2]) for b in right._b]
    right._b[1:] = [(np.array([b[0][0], -0.36, b[0][2]]), b[1], b[2]) for b in right._b[1:]]
    run = NS(joint_value=lambda iid, j: 0.0)
    sess = NS(step={"instrument": "cup", "gesture": {"joint": "door_left_joint"}}, inner=NS(attach_gestures=lambda: NS(runner=run)), _swing_others=[("door_right", "door_right_joint", right)],
              ad=NS(to_action=lambda bs, p: np.asarray(p, float)), bs=None, _o0=lambda: np.zeros(3), _swing_grip=(np.array([0.565, -0.25, 1.0]), None))
    m = (left, "cup", "door", 0.0, 1.5)
    assert DF.met(sess, [0.556, -0.36, 1.05], m) == "the grip of its other door (door_right), not its door"
    assert DF.met(sess, [0.60, -0.60, 1.5], m) == "its other door (door_right), not its door"
    assert DF.met(sess, [0.80, -0.60, 1.5], m) == "its fixed body, not its door"
    assert DF.met(sess, [0.556, -0.25, 1.05], m).startswith("its door's grip")
    near = DF.near_grips(sess, left, 0.0, "door")
    assert len(near) == 1 and near[0].startswith("110 mm from its grip stands the grip of its other door (door_right), a box of 200 x 16 x 16 mm centred at [0.565, -0.360, 1.000]")
    sess._swing_others = [("detector_cover", "detector_cover_joint", right)]
    assert DF.met(sess, [0.60, -0.60, 1.5], m) == "its detector_cover, not its door" and DF.near_grips(sess, left, 0.0, "door") == []


def test_a_door_to_be_opened_begins_where_a_hand_gets_round_its_edge():
    """12-22: the oven's free edge stood 0.34 m to the robot's right, the hinge 0.05 m: a hand could not take the pose behind the edge; from 0.25-0.35 m further it could."""
    from rua.host2.labtask import stand_clear as ST

    assert ST.round_the_edge(-0.344, -0.051, 0.0)[0] == pytest.approx(-0.244)               # hinge to the left of the edge: the body goes to the right
    assert ST.round_the_edge(0.281, -0.312, 0.0)[0] == pytest.approx(0.181)                 # and the other way round for a door hinged on the right
    assert ST.round_the_edge(-0.03, 0.52, 0.0) == [] and ST.round_the_edge(0.30, 0.90, 0.0) == []      # the edge in front of the robot, or on the hinge's side: it stays
    steps = ST.round_the_edge(-0.344, -0.051, 0.0)
    assert steps == sorted(steps) and all(-0.25 < s < 0.0 for s in steps)                   # nearer to the walk's own place where the floor is not free
