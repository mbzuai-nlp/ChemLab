"""HOST2_FALSE_NO (default 0): first messages that said "it does not go" of what the hand does (rua/skills/_false_no.py)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import first_text as FT
from rua.skills import _clear_turn as CT, _facts as F, _false_no as FN, _low_round as LR
from rua.tests.test_place_turn_1223 import facts, sess_of      # noqa: F401 - hand 0.1 m behind the thing's foot, 0.05 m above it; the place at (0.65, 0.41, 1.0)

# acetanilide k 154 as recorded 12-24 15:19: as held the wrist is in the pump; 30 deg to the right only the funnel "in" the flask it stands in
FUNNEL = [dict(turn=0, free=False, why="goal_inside", part="right_wrist_pitch_link", thing="vacuubrand", mm=23, back_mm=30), dict(turn=30, free=False, why="goal_inside", part="right_wrist_pitch_link", thing="vacuubrand", mm=60),
          dict(turn=-30, free=False, why="goal_inside", part="held buchner_1", thing="filter_flask_1", mm=8), dict(turn=60, free=False, why="IK_UNREACHABLE", mm=90)]


@pytest.fixture
def seat(facts, monkeypatch):                     # noqa: F811
    monkeypatch.setenv("HOST2_FALSE_NO", "1")
    monkeypatch.setenv("HOST2_PLACE_HAND_AT", "1")

    scene = NS(containers={"filter_flask_1": "filter_flask_1", "loose": "vial_cap"}, assets={"filter_flask_1": 1, "ring": 1, "vial_cap": 1}, target=lambda to, cid: NS(key="filter_flask_1:top"))

    def say(free_from=0.003, rows=FUNNEL, free=True):
        def ask(sess, d, h, goal, turns, own):
            u = next((u for u in FN.UP_M if u >= free_from - 1e-9), None)
            return {"turn": -30, "up_m": u, "free": free, "over_m": 0.071, "top_m": 0.061, "in": "filter_flask_1"} if u and set(turns) == {-30} else None
        monkeypatch.setattr(FN, "lowest", ask)
        s = sess_of()
        s.ctx = {"plan": {"to": {"container": "filter_flask_1"}}, "container": "buchner_1"}
        s.inner = NS(scene=scene)
        return facts([dict(r) for r in rows], sess=s, side=0.0), s
    return say


def test_only_turns_at_which_the_held_thing_alone_meets_something_are_asked_again():
    assert FN.held_only(FUNNEL) == [-30] and FN.held_only(None) == [] and FN.held_only([dict(turn=0, why="in_the_way")]) == []
    assert FN.held_only([dict(turn=t, why="goal_inside", part="held x") for t in (60, -15, 0)]) == [0, -15, 60]


def test_only_what_the_place_belongs_to_bears_the_thing(monkeypatch):
    """ICP k 144: a loose cap lies on the bottle's pad; acetanilide k 242: the ring round the ice bath's place."""
    from rua.isaac import checks as CH
    monkeypatch.setattr(CH, "_local_corners", lambda inner, n: [[-0.05, -0.05, 0.0], [0.05, 0.05, 0.06]])
    at = {"ring": (0.6, 0.4, 0.99), "far_ring": (0.8, 0.4, 0.99), "vial_cap": (0.6, 0.4, 0.99), "flask": (0.0, 0.0, 0.0), "beaker": (0.6, 0.4, 0.99)}
    S = NS(containers={"c1": "flask", "c2": "beaker"}, assets=dict.fromkeys(at), target=lambda to, cid: NS(key="c1:top"))
    s = NS(ctx={"plan": {"to": {"container": "c1"}}, "container": "x"}, inner=NS(scene=S, pose=lambda n: (at[n], (0.0, 0.0, 0.0, 1.0))))
    b = FN.bears(s, {"n": "x"}, [0.6, 0.4, 1.0])
    assert b("flask") and b("ring") and not b("far_ring") and not b("vial_cap") and not b("beaker") and not b(None) and not b("x")
    assert FN.held_only([dict(turn=0, why="goal_inside", part="held x", thing="vial_cap"), dict(turn=15, why="goal_inside", part="held x", thing="ring")], b) == [15]


def test_higher_than_it_was_seen_to_come_down_that_is_not_said():
    assert "comes down by itself" in FN.sentence("left", (0, 0, 0), 0.003, "[..]", "[..]") and "comes down" not in FN.sentence("left", (0, 0, 0), 0.008, "[..]", "[..]")


def test_a_thing_at_its_own_seat_is_told_the_turn_and_the_height(seat):
    s, sess = seat()
    assert s.startswith("It stands upright with the right hand at yaw_deg -30, pitch_deg 5, roll_deg 0; turned so, its base centre is 3 mm above its place, at [0.65, 0.41, 1.003], when that hand's xyz is [")
    assert s.endswith("Lower than that a move stops: it counts what holds it there as in the way. Let go 3 mm above its place it comes down by itself.")
    assert sess.ctx["place_turn"]["off"] == [0.0, 0.0, 0.003] and sess.ctx["place_turn"]["ypr"] == [-30.0, 5.0, 0.0] and "not clear either" not in s
    ls = ["- The place filter_flask_1:top: buchner_1's base centre belongs at [0.65, 0.41, 1.0], within 5 mm sideways and 10 mm in height, tilted less than 10 deg.",
          "- buchner_1 is held in the right hand and turns with it. Its base centre is [+0.100, +0.000, -0.050] from that hand's xyz [0.4, -0.2, 1.05] now.", "- " + s]
    t = FT._place(ls, {}, {"right": {"holding": "buchner_1", "quat_xyzw": [0, 0, 0, 1]}})
    assert any(l.startswith("- The place filter_flask_1:top takes the right hand to xyz [") and "yaw_deg -30, pitch_deg 5, roll_deg 0" in l and "3 mm above its place" in l for l in t), t


def test_over_a_loose_seat_a_move_does_not_stop_and_that_is_not_said(seat):
    s, _sess = seat(free=False)
    assert "Lower than" not in s and "3 mm above its place, at" in s and "  " not in s
    assert "filter_flask_1 stands loose and reaches 61 mm above that place: with that hand's xyz at [" in s
    assert s.endswith("] buchner_1 is over it, and from there it goes straight down into it; a move that comes in from beside it meets its rim. Let go 3 mm above its place it comes down by itself.")


def test_the_moves_own_rule(monkeypatch):
    """12-24, 17:35 in the simulator: the look has the funnel 7 mm inside its flask 3 mm over the seat; the flask stands loose ("goes"), and the move "reached".  At -15 deg the hand itself is not clear."""
    from rua.skills import _reward as RW
    from rua.isaac import checks as CH
    monkeypatch.setattr(RW, "base_offset", lambda inner, n: 0.0)
    monkeypatch.setattr(CH, "_local_corners", lambda inner, n: [[-0.05, -0.05, 0.0], [0.05, 0.05, 0.12]])      # the flask: 120 mm tall, its foot at z 0.961
    asked, ways = [], []

    def of(goes=True, free=False, thing="filter_flask_1", part="held buchner_1", way=1.2):
        def would(bs, h, x, R):
            asked.append(round(float(x[2]), 3))
            return {"free": True, "why": None} if free else {"free": False, "why": "goal_inside", "part": part, "thing": thing, "mm": 7, **({"goes": True} if goes else {})}
        inner = NS(env=NS(scene=NS(env_origins=[[0.0, 0.0, 0.0]])), env_index=0, pose=lambda n: ((0.2, -0.2, 1.0), (0.0, 0.0, 0.0, 1.0)) if n == "buchner_1" else ((0.6, -0.2, 0.961), (0.0, 0.0, 0.0, 1.0)))

        def into(bs, h, x, R, to):
            ways.append((round(float(x[2]), 3), round(float(to[2]), 3)))
            return {"free": x[2] >= way}
        s = NS(inner=inner, bs=NS(to_action=lambda p: p, hand_pose=lambda h: (np.array([0.1, -0.2, 1.1]), np.eye(3))), ad=NS(stands_clear=lambda bs, h, x, R, skip: abs(R[1][0]) > 0.4, would=would, would_go_in=into))
        return FN.lowest(s, {"n": "buchner_1"}, "right", [0.6, -0.2, 1.02], [-15, -30], lambda k: k == "filter_flask_1")
    r = of()
    assert (r["turn"], r["up_m"], r["free"], r["in"]) == (-30, 0.003, False, "filter_flask_1") and asked == [1.123]
    assert abs(r["top_m"] - 0.061) < 1e-6 and abs(r["over_m"] - 0.091) < 1e-6 and ways == [(1.191, 1.123), (1.211, 1.123)]      # over the rim by 10 mm the way down is shut, by 30 mm free
    assert of(way=9.9) is None                                                                   # no straight way down: nothing is said of it
    assert of(free=True) == {"turn": -30, "up_m": 0.003, "free": True}
    assert of(goes=False) is None and of(thing="vial_1") is None and of(part="right_wrist") is None


def test_what_the_look_says_of_a_move_that_goes_on(monkeypatch):
    from rua.host2 import bodies as B
    o = lambda goals: {"status": "asked", "way": NS(info={"goal_inside": {"part": "held x", "thing": "flask", "depth_mm": 8}}, goals=goals)}      # noqa: E731
    assert B.G1D._found(o(None)) == {"free": False, "why": "goal_inside", "part": "held x", "thing": "flask", "mm": 8}
    monkeypatch.setenv("HOST2_FALSE_NO", "1")
    assert B.G1D._found(o(None))["goes"] is True and "goes" not in B.G1D._found(o([("right", 0, 0)]))


def test_the_target_line_says_no_stop_where_the_move_goes(monkeypatch):
    from rua.skills import _named_asked as NA
    r = {"free": False, "why": "goal_inside", "part": "held buchner_1", "thing": "filter_flask_1/x", "mm": 8, "goes": True}
    assert FN.goes(r, lambda k: k.startswith("filter_flask_1")) and not FN.goes(dict(r, part="right_wrist"), lambda k: True) and not FN.goes(dict(r, goes=None), lambda k: True) and NA.words(r)


def test_off_or_nothing_found_the_line_is_the_old_one(seat, monkeypatch):
    old = "not clear either"
    assert old in seat(free_from=0.02)[0]
    assert old in seat(rows=[r for r in FUNNEL if r["turn"] != -30])[0]
    monkeypatch.setenv("HOST2_FALSE_NO", "0")
    assert old in seat()[0] and "above its place" not in seat()[0]


def test_the_sentence_says_which_angles_were_asked(monkeypatch):
    s = "Held as now the right hand does not get there: x. From here it does not stand clear at that exact point turned about the upright by any other angle (15 deg apart up to 90, then 30) either, nor 25 mm to any side of it."
    monkeypatch.setenv("HOST2_FALSE_NO", "0")
    assert FN.looked(s) == s
    monkeypatch.setenv("HOST2_FALSE_NO", "1")
    assert FN.looked(s).endswith("Of the other angles about the upright asked at that exact point (15 deg apart up to 90, then 30) it stands clear at none, nor 25 mm to any side of it.")


def glass_lab(monkeypatch, opens):
    Z = 0.945
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: {k: C.grip_from_point(k) for k in ("pinch", "power")})
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    asked = []
    ad = NS(hands=lambda bs: ("left", "right"), openings=lambda bs, h, poses, tried=None: asked.append((h, poses, tried)) or {k: [1e-3 * o for o in opens(h, k) if o in tried[k]] for k in poses})
    d = {"n": "g", "base": np.array([0.506, -0.148, Z]), "top": np.array([0.506, -0.148, Z + 0.008])}
    return NS(ad=ad, bs=None), d, asked


def test_a_low_glass_no_hand_is_clear_of_while_it_closes_is_put_to_the_check_that_refuses(monkeypatch):
    sess, d, asked = glass_lab(monkeypatch, lambda h, k: (65, 70) if h == "right" else ())
    w = FN.low_open(sess, d, [(20.0, "pinch", 0.969, 0.969)], (0, 30), 0.060, LR.PART_M)
    assert w == [("right", 0, 20.0, "pinch", 65), ("right", 30, 20.0, "pinch", 65)] and asked[0][2] == {"pinch": (65, 70, 75)}
    s = FN.low_words(w, {"pinch": 126.0})
    assert "Open only, by the check that refuses a move: left hand: in none; right hand: fingers forward, palm down, pitch_deg 20, pinch open 65 mm (value 0.03): yaw_deg 0, 30." in s
    assert FN.low_open(NS(ad=NS(hands=lambda bs: ("left",)), bs=None), d, [(20.0, "pinch", 0.969, 0.969)], (0,), 0.060, LR.PART_M) == []      # a body that does not say


def test_behind_either_hand_the_line_of_one_hand_is_about_its_other_turns():
    src = open(F.__file__).read()
    assert "hand{_FN.OTHER if _FN.on() else ''}: {said([h], h, rest)}" in src and FN.OTHER == ", in its other turns"
