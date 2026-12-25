"""12-22: what a policy is told and paid for a pick, a place and a pour: the stages of the pick's signal along a made-up pick, what must not
pay, the point the reach and the lowest heights are given for, the [target] line, and what one call did to the verb's own thing.  No simulator."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.skills import _facts as F
from rua.skills import _now
from rua.skills import _reward as RW
from rua.tests.test_rl_reward_1222 import MISS, bottle, boxes, run  # noqa: F401  (boxes: the made-up items' own fixture)

HOLD = dict(container="bottle")
C = np.array([0.5, 0.0, 0.95])                                     # the made-up bottle: 60 mm across, 100 mm tall, its middle


def claw(p, half=0.06, **kw):
    """A hand of a body nobody has: two spikes that close towards each other along y, its mouth midway between them."""
    p = np.asarray(p, float)
    return RW.Hand("claw", p, mouth=p, pairs=[(p + [0.0, half, 0.0], p - [0.0, half, 0.0])], **kw)


def touch(*at):
    return [{"hand": "claw", "item": "bottle", "n": 2.0, "at": list(a)} for a in at]


# ------------------------------------------------------------------------------------------------ the pick's signal
def test_phi_grows_along_a_whole_pick_and_is_one_only_on_success():
    mem, v = {}, []
    for x in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0):                                                    # the way in, from 0.45 m
        v.append(run("pick", bottle(), [claw(np.array([0.1, 0.0, 1.15]) * (1 - x) + C * x)], MISS, mem, **HOLD))
    v.append(run("pick", bottle(), [claw(C)], MISS, mem, touch([0.5, 0.03, 0.95], [0.5, -0.03, 0.95]), **HOLD))             # touched from two sides
    v.append(run("pick", bottle(), [claw(C, gripped="bottle")], MISS, mem, touch([0.5, 0.03, 0.95], [0.5, -0.03, 0.95]), **HOLD))
    v += [run("pick", bottle(by=(0, 0, z)), [claw(C + [0, 0, z], gripped="bottle")], MISS, mem, **HOLD) for z in (0.004, 0.01, 0.02, 0.03)]
    p = [o["phi"] for o in v]
    assert all(b > a for a, b in zip(p, p[1:])), p
    assert p[0] < 0.02 and p[7] == pytest.approx(0.22, abs=0.005) and p[8] == pytest.approx(0.30, abs=0.005) and p[9] == 0.5 and p[-1] == 0.95
    assert [v[i]["stage"] for i in (0, 7, 8, 9)] == ["reach", "between", "touch", "lift"]
    assert run("pick", bottle(by=(0, 0, 0.05)), [claw(C, holding="bottle")], {"success": True}, mem, **HOLD)["phi"] == 1.0
    assert p[7] - p[4] > 0.5 * (p[7] - p[0])                                       # the last 9 cm weigh more than the 36 cm before them


def test_pressing_from_one_side_and_pushing_along_are_worth_the_way_only():
    mem = {}
    run("pick", bottle(), [claw([0.1, 0.0, 1.15])], MISS, mem, **HOLD)
    side = C + [0.0, 0.09, 0.0]                                                    # beside it: a spike's end at its wall, not round it
    a = run("pick", bottle(), [claw(side)], MISS, mem, **HOLD)["phi"]
    b = run("pick", bottle(), [claw(side)], MISS, mem, touch([0.5, 0.03, 0.95]), **HOLD)["phi"]
    c = run("pick", bottle(by=(0, -0.08, 0)), [claw(side + [0, -0.08, 0])], MISS, mem, touch([0.5, -0.05, 0.95]), **HOLD)["phi"]
    assert a == b == pytest.approx(c, abs=1e-4)
    assert run("pick", bottle(), [claw(C)], MISS, mem, **HOLD)["phi"] > a + 0.05


def test_waving_near_the_item_earns_nothing_twice():
    mem, near, far = {}, C + [0, 0, 0.02], [0.1, 0.0, 1.15]
    p = [run("pick", bottle(), [claw(x)], MISS, mem, **HOLD)["phi"] for x in (far, near, far, near, far, near)]
    assert p[1] == p[3] == p[5] and p[0] == p[2] == p[4] and sum(b - a for a, b in zip(p, p[1:])) == pytest.approx(p[-1] - p[0])


def test_knocking_it_over_never_pays():
    mem = {}
    p0 = run("pick", bottle(), [claw([0.1, 0.0, 1.15])], MISS, mem, **HOLD)["phi"]
    for x in (C, C + [0, 0.05, 0], C + [0, 0, 0.1]):
        lying = run("pick", bottle(tilt=90.0), [claw(x)], MISS, mem, touch([0.5, 0.03, 0.95], [0.5, -0.03, 0.95]), **HOLD)["phi"]
        assert 0.0 < lying < p0
    assert run("pick", bottle(by=(0, 0, -0.9), tilt=90.0), [claw(C)], MISS, mem, **HOLD)["phi"] == 0.0
    assert run("pick", bottle(tilt=90.0), [claw(C, gripped="bottle")], MISS, mem, **HOLD)["phi"] >= 0.5     # taken up again it counts as any other
    m2 = {}                                                                                                # one that lay when the verb began is no knock
    run("pick", bottle(tilt=90.0), [claw([0.1, 0.0, 1.15])], MISS, m2, **HOLD)
    assert run("pick", bottle(tilt=90.0), [claw([0.5, 0.0, 0.93])], MISS, m2, **HOLD)["phi"] > 0.15


def test_between_does_not_depend_on_how_the_hand_is_held():
    box = (C, np.eye(3), np.array([0.03, 0.03, 0.05]))
    h = lambda a, b: RW.Hand("x", C, pairs=[(np.array(a), np.array(b))])  # noqa: E731
    for u in ([1, 0, 0], [0, 1, 0], [0.6, 0.8, 0], [0.6, 0, 0.8]):
        u = np.array(u, float)
        assert RW.between(h(C - 0.08 * u, C + 0.08 * u), box) == 1.0, u
    assert RW.between(h(C + [0.09, 0.05, 0], C + [0.09, -0.05, 0]), box) == 0.0                              # in front of the item
    assert 0.0 < RW.between(h(C + [0.05, 0.05, 0], C + [0.05, -0.05, 0]), box) < 1.0                       # nearly
    far = RW.Hand("x", C, mouth=C + np.array([0.047 + 0.0, 0.0, 0.0]), pairs=[(C - [0, 0.08, 0], C + [0, 0.08, 0])])
    assert RW.between(far, box) < 0.4                                                                      # on the line between the open ends, but the mouth, where they come together, is beside it
    assert RW.between(h(C, C + [0.1, 0, 0]), box) == 0.0                                                    # an end inside it: it is hit, not taken round
    assert RW.between(RW.Hand("x", C), box) == 0.0 and RW.between(h(C, C), None) == 0.0


def test_the_last_centimetres_to_a_place_are_worth_as_much_as_the_way_there():
    mem, to = {}, {"at": [0.5, 0.0, 0.9]}
    f = lambda dx, held=True, r=MISS: run("place", bottle(by=(dx, 0, 0)), [claw(C + [dx, 0, 0], holding="bottle" if held else None)], r, mem, container="bottle", plan={"to": to})["phi"]  # noqa: E731
    v = [f(x) for x in (0.6, 0.4, 0.2, 0.12, 0.09, 0.06)]
    assert all(b > a for a, b in zip(v, v[1:])) and v[0] < 0.05
    assert (v[-1] - v[3]) / 0.06 > 2 * (v[2] - v[0]) / 0.4                                                  # per centimetre
    assert v[-1] < f(0.0) < f(0.0, held=False) < 1.0 == f(0.0, held=False, r={"success": True})


def test_a_tilt_counts_near_the_mouth_and_nowhere_else(monkeypatch):
    import sys
    tilt = {"th": 0.0}
    PC = NS(DROP_ML=0.5, profile=lambda a: {"z_lip": 0.1, "r_lip": 0.0}, opening=lambda a: (0.1, 0.01), retained_m3=lambda pr, th: max(0.0, 100e-6 * (1 - th / math.pi)),
            lip_point=lambda pr, p, q, off: ([p[0], p[1], p[2] + 0.1], tilt["th"]))
    pkg = NS(pour_check=PC)
    monkeypatch.setitem(sys.modules, "matterix_tasks", NS(chemlab_embodied=pkg))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    mem = {}

    def f(dx, th=0.0, spilled=0.0):
        from rua.tests.test_rl_reward_1222 import Inner
        tilt["th"] = math.radians(th)
        inner = Inner({"src": [[0.5 + dx, 0.0, 0.97], [0.03, 0.03, 0.05], 0.0], "tgt": [[0.5, 0.0, 0.95], [0.05, 0.05, 0.05], 0.0]})
        inner.scene.assets = {"src": "a", "tgt": "b"}
        r = {"success": False, "want_ml": 50.0, "fill_ml": 50.0, "into_opening_ml": 0.0, "spilled_ml": spilled, "left_in_source_ml": 50.0 - spilled}
        return run("pour", inner, [claw([0.5 + dx, 0, 1.0], holding="src")], r, mem, pour_watch=NS(src="src", tgt="tgt"))["phi"]
    start = f(0.4)
    assert f(0.4, 60) == start and f(0.09, 60) == f(0.09)                                                   # far from the mouth a tilt is nothing
    near = [f(x, 60) - f(x) for x in (0.05, 0.03, 0.015, 0.0)]
    assert near[0] > 0.0 and all(b > a for a, b in zip(near, near[1:]))
    assert f(0.02, 60) > f(0.02, 20) > f(0.02) > start and f(0.02, 60) < f(0.0, 60) < 0.55                  # a lip that has slipped 20 mm off keeps most of it
    assert f(0.02, 60, spilled=20.0) < 0.6 * f(0.02, 60)


# ------------------------------------------------------------------------------------------------ the point the facts speak of
def test_the_grip_points_come_with_the_manual():
    """The host served them, the link dropped them: manual and facts spoke of the grip point while a move still placed the grasp point, 53 .. 81 mm beside it."""
    from rua.host2.step_session import HostLink
    link = HostLink(NS(post=lambda path, body, **k: {"text": "t", "controls": {"move": "m"}, "points": {"power": [1, 2, 3]}}), "ep")
    assert link.manual("pick")["points"] == {"power": [1, 2, 3]}


def test_a_refusal_gives_the_reach_of_the_grip_point():
    from rua.skills import _facts as AF
    tab = {"z_m": [0.8, 1.2], "y_own_side_m": [-0.6, 0.6], "max_x_m": {k: [[0.4, 0.4], [0.8, 0.8]] for k in ("side", "palm_down", "fingers_down")}}
    g = [-0.0145, 0.0, -0.0708]
    import unittest.mock as M
    with M.patch.object(AF, "reach_table", lambda s: tab):
        plain, grip = AF.reach_here(None, "left", [0.9, 0.1, 1.0]), AF.reach_here(None, "left", [0.9, 0.1, 1.0], g)
    assert plain.startswith("x 0.60 palm right") and grip.startswith("x 0.59 palm right")             # 14.5 mm nearer the wrist
    assert "0.66 palm down" in grip and "0.52 fingers down" in grip                                        # the hand stands 71 mm higher; its grip point lies 71 mm behind it


def test_a_move_a_little_too_far_goes_as_near_as_the_hand_gets():
    """60 of run1's 632 refused moves of picks were at most 25 mm short, and nothing moved."""
    a = {"control": "move", "hand": "left", "xyz": [0.68, 0.38, 1.5]}
    r = {"status": "refused", "reason": "IK_UNREACHABLE", "ik_best_mm": 6.0, "ik_best_deg": 0.0, "ik_best_xyz": [0.675, 0.381, 1.498], "reach_x": "x 0.68 palm sideways"}
    assert SS.move_part(a, r) == [0.675, 0.381, 1.498]
    assert SS.move_part(a, dict(r, ik_best_mm=80.0)) is None and SS.move_part(a, dict(r, ik_best_deg=20.0)) is None
    assert SS.move_part(dict(a, control="move_both"), r) is None and SS.move_part(a, dict(r, status="reached")) is None
    t = SS.say(a, {"status": "stopped", "reason": "end_of_reach", "reach_x": r["reach_x"], "hands": {"left": {"xyz": [0.675, 0.381, 1.498]}}})
    assert "stopped (end_of_reach): as near as the hand gets to that pose from here; the left hand is at [0.675, 0.381, 1.498], 5 mm from the goal" in t and "x 0.68 palm sideways" in t


def test_the_bodys_closing_table():
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    from rua.bodies.unitree_g1d_dex3 import spec as S
    t = CL.low_table()
    assert set(t) == {"power", "pinch", "tip", "nip"} and all(set(r) == {"opens_mm"} | {w for w, *_ in CL.WAYS} for r in t.values())
    g = CL.grip_from_point("pinch")
    assert 1e3 * -g[2] == pytest.approx(71, abs=2) and g[1] == 0.0
    # the two contacts measured in the simulator: grasp point above the bench at the touch = the grip point's height plus how far it is below the grasp point
    assert 1e-3 * t["power"]["palm down"] - CL.grip_from_point("power")[2] == pytest.approx(S.MEASURED["clear_palm_down_m"], abs=0.003)          # the fingertips go 2 mm lower while they close
    assert 1e-3 * t["power"]["palm sideways"] == pytest.approx(S.MEASURED["clear_palm_side_m"], abs=0.001)
    assert t["tip"]["palm down"] < 30 < t["pinch"]["pointing down"]


def test_reach_is_of_the_point_between_the_fingers(monkeypatch):
    tab = json.loads((Path(SS.__file__).resolve().parents[1] / "bodies" / "unitree_g1d_dex3" / "reach_table.json").read_text())
    g = [-0.0145, 0.0, -0.0708]
    for y, z in ((0.1, 1.0), (0.25, 1.1)):
        assert F.reach_grip(tab, "fingers_down", y, z, g) == pytest.approx(F.reach_x(tab, "fingers_down", y, z - 0.0145) - 0.0708, abs=0.006)     # palm to the robot: 7 cm nearer
        assert F.reach_grip(tab, "side", y, z, g) == pytest.approx(F.reach_x(tab, "side", y + 0.0708, z) - 0.0145, abs=0.006)
        assert F.reach_grip(tab, "palm_down", y, z, g) == pytest.approx(F.reach_x(tab, "palm_down", y, z + 0.0708) - 0.0145, abs=0.006)
        assert F.reach_grip(tab, "side", y, z) == F.reach_x(tab, "side", y, z)
    monkeypatch.setattr(F, "reach_table", lambda s: tab)
    monkeypatch.setattr(F, "at", lambda s, p: list(p))
    monkeypatch.setattr(F, "front_x", lambda s: 0.28)
    monkeypatch.setattr(F, "grip_point", lambda s: g)
    s = F.reach_line(None, [0.60, 0.10, 0.94], "its middle")
    assert "take the grip point of the left hand to x" in s
    assert "take the left hand to x" in F.reach_line(None, [0.60, 0.10, 0.94], "the key", grip=False)


def test_lowest_heights_beside_the_items_own(monkeypatch):
    monkeypatch.setenv("HOST2_GAP_WHOLE", "0")
    monkeypatch.setenv("HOST2_LOW_OVER", "0")      # this test is of the words before it (test_low_now_1223.py has the new ones)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "ring_top", lambda *a, **k: 0.9)
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    monkeypatch.setattr(F, "closing", lambda s: CL)
    v = dict(n="v", base=np.array([0.5, 0.1, 0.9]), top=np.array([0.5, 0.1, 0.932]), axis=np.array([0, 0, 1.0]), r=0.006, h=0.032, tilt=0.0, held=False,
             cap=dict(on=True, r=0.0055, hi=np.array([0.5, 0.1, 0.937])))
    s = F.low_line(None, "vial_1", v)
    assert s.startswith("vial_1 and the hand's shapes: tip and nip close on a thing 12 mm across any way round; power and pinch only with the palm left or right")
    assert "It reaches from z 0.900 to 0.937" in s and "fingers forward, palm down: nip 0.914, tip 0.930; the same with pitch_deg 15: nip 0.914, tip 0.923" in s
    into, out = s.split(". Not down into it, the hand is on that surface or its top before: ")                     # the policy's usual way with a small vial (fingers down) is in the second list
    assert "fingers forward-down, palm down: nip 0.920" in into and "fingers down" not in into and "fingers down, palm back: tip 0.941, nip 0.9" in out and "palm left or right: pinch 0.946, power 0.946" in out and "All of these" not in s
    from rua.host2.manual import OTHER_BODY_WORDS, body_neutral
    assert body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []                                           # the filter for the old gripper's words lets it through
    b = dict(v, r=0.035, h=0.14, top=np.array([0.5, 0.1, 1.04]), cap=None)
    s = F.low_line(None, "bottle", b)
    assert "power and pinch open wider than its 70 mm, tip (51 mm) and nip (46 mm) not" in s and "palm left or right: pinch 0.946, power 0.946" in s
    s = F.low_line(None, "glass", dict(b, h=0.006, r=0.03, top=np.array([0.5, 0.1, 0.906])))                 # flatter than every lowest height: the finger ends take it, the grip point stays above it
    assert "the same with pitch_deg 15: pinch 0.9" in s and "Not down into it" not in s and "All of these are above its top (0.906): what is beside it then is the finger ends" in s
    assert F.low_line(None, "bottle", dict(b, held=True)) is None and F.low_line(None, "bottle", dict(b, tilt=80.0)) is None
    # palm down, a tall thing's top meets the fingers before the hand comes down to the surface: at 1.498 the fingers slid onto a 250 ml bottle's cap (z 1.541)
    t = F.low_line(None, "tall", dict(b, base=np.array([0.5, 0.1, 1.398]), top=np.array([0.5, 0.1, 1.541])))
    assert 1.495 < float(t.split("fingers forward, palm down: ")[1].split("power ")[1][:5]) < 1.505
    for w in ("should", "must", "try ", "best"):
        assert w not in s


def test_the_target_line_of_a_pick():
    d = dict(kind="pick", name="vial_1", at=[0.5, 0.1, 0.9], mid=[0.5, 0.1, 0.919], top=[0.5, 0.1, 0.937], tilt=0.0, up_mm=0.0, side_mm=39.0, hand=None, held=False, how="up", on="at hood_pad:P3",
             gap_mm=0.0, hands=[dict(hand="left", grip=[0.4, 0.15, 1.0], to=[0.1, -0.05, -0.081], on=[["index 1", 3.2]])], between=0.4)
    s = _now.text(d)
    assert "39 mm from where it stood" in s and "its middle at [0.500, 0.100, 0.919] (z 0.900 to 0.937)" in s and "[+0.100, -0.050, -0.081]" in s and "index 1 (3.2 N)" in s and "between the thumb" not in s
    # where that hand would close: outside the thing (in run1 a bottle 19 mm past the grip point was closed on and pushed over), above its top, inside it
    d["r"] = 0.006
    assert _now.text(d).endswith("the grip point, where the fingers close, is 106 mm outside its wall and 63 mm past its top")
    into = dict(d, hands=[dict(hand="left", grip=[0.5, 0.103, 0.92], to=[0.0, -0.003, -0.001], on=[])])
    assert _now.text(dict(into, between=0.4)).endswith("; the grip point is inside it")
    assert _now.text(dict(into, between=1.0)).endswith("; the grip point is inside it, between the thumb and a finger")
    assert "from the left" not in _now.text(dict(d, hand="left", held=True, up_mm=55.0))


# ------------------------------------------------------------------------------------------------ what one call did to the thing
def test_say_tells_what_the_call_did_to_the_verbs_own_thing():
    hands = {"left": {"xyz": [0.5, 0.1, 1.0]}, "right": {"xyz": [0.4, -0.2, 1.1]}}
    a = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 1.0]}
    out = {"control": "move", "status": "reached", "hands": hands}
    assert "vial_1" not in SS.say(a, out) and "vial_1" not in SS.say(a, dict(out, item={"name": "vial_1", "moved_mm": 0.4, "tilt_deg": 0.0, "tilt0_deg": 0.0}))
    assert "vial_1 was moved 75 mm" in SS.say(a, dict(out, item={"name": "vial_1", "moved_mm": 75.2, "tilt_deg": 1.0, "tilt0_deg": 0.0}))
    s = SS.say(a, dict(out, item={"name": "vial_1", "moved_mm": 31.0, "tilt_deg": 88.0, "tilt0_deg": 2.0}))
    assert "vial_1" in s and "fell over" in s
    assert "vial_1" not in SS.say(a, dict(out, item={"name": "vial_1", "moved_mm": 200.0, "tilt_deg": 1.0, "tilt0_deg": 0.0, "held": True}))


def test_a_closing_shape_without_a_value_closes():
    args, kw = SS.hand_call(("left", "pinch"), {}, {})
    assert kw.get("value") == -1 and SS.hand_call(("left", "open"), {}, {})[1].get("value") is None and SS.hand_call(("left", "power", 1), {}, {}) == (("left", "power", 1), {})
    assert SS.hand_call(("left",), {"shape": "power", "value": 0.2}, {})[1]["value"] == 0.2


assert math and NS


def test_an_angle_beside_the_words_takes_the_place_of_theirs():
    from rua.host2 import hand_words as HW

    q0 = [0.0, 0.0, 0.0, 1.0]
    ypr = lambda **a: [round(v) + 0 for v in HW.angles(HW.orientation(a, q0))]                               # noqa: E731
    assert ypr(fingers="forward", palm="down", pitch_deg=15) == [0, 15, 0] and ypr(fingers="forward", palm="right", pitch_deg=20) == [0, 20, -90]
    assert ypr(fingers="down", palm="back", pitch_deg=90) == [0, 90, 0] and ypr(fingers="left", palm="down", yaw_deg=90) == [90, 0, 0]         # said twice: as it is
    assert ypr(fingers="forward", palm="left") == [0, 0, 90] and ypr(pitch_deg=15) == [0, 15, 0]
    n = lambda **a: HW.angle_note(a, q0)                                                                     # noqa: E731
    assert "ypr [0, 16, 0]" in n(fingers="forward", palm="down", pitch_deg=16) and n(fingers="down", palm="back", pitch_deg=90) is None
    assert n(pitch_deg=15) is None and n(fingers="left", palm="right", yaw_deg=3) is None and n(fingers="forward", palm="left", roll_deg=90) is None


def test_what_a_held_thing_met_is_named_with_its_place():
    from rua.host2 import step_session as SS

    out = dict(status="stopped", reason="contact", contact_by="left", contact_on="held hs_vial_20ml_1", contact_with="esco_efa5uduvw", contact_at=[0.368, 0.367, 0.956], contact_force_n=36.2,
               hands={"left": {"xyz": [0.354, 0.375, 0.983], "quat_xyzw": [0, 0, 0, 1]}})
    s = SS.say({"control": "move", "hand": "left", "xyz": [0.494, -0.055, 1.05]}, out)
    assert "hs_vial_20ml_1 in the left hand met esco_efa5uduvw at [0.368, 0.367, 0.956]" in s and "'s held" not in s


def test_the_target_line_of_a_place_says_how_the_thing_leans():
    d = dict(kind="place", name="vial_1", at=[0.5, 0.0, 1.0], top=[0.53, 0.0, 1.07], tilt=26.0, hand="left", held=True, up_mm=-40.0, side_mm=0.0,
             place=dict(name="hood_pad:P1", at=[0.5, 0.0, 0.945], side_mm=0.0, up_mm=55.0, way=[0.0, 0.0, -0.055], lean_max=15.0))
    s = _now.text(d)
    assert "base centre at [0.500, 0.000, 1.000], its top at [0.530, 0.000, 1.070]" in s and "it leans more than the 15 deg its place allows" in s
    s = _now.text(dict(d, tilt=2.0))
    assert "its top" not in s and "leans" not in s


def test_how_a_held_thing_turns_with_the_hand(monkeypatch):
    from types import SimpleNamespace as NS

    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "hand_of", lambda s, d: "left")
    monkeypatch.setattr(F, "model_xyz", lambda s, h: [0.2, 0.2, 1.05])
    sess = NS(bs=None, ad=NS(observe=lambda bs: {"hands": {"left": {"quat_xyzw": [0, 0, 0, 1]}}}))
    s = F.held_line(sess, "vial_1", dict(n="v", base=[0.2, 0.2, 1.0], tilt=1.0))
    assert "turned now: fingers forward, palm down; at this turn vial_1 stands upright" in s and "[+0.000, +0.000, -0.050]" in s and "names no fingers, palm or angle, or these same words, keeps this turn" in s
    assert "vial_1 leans 40 deg" in F.held_line(sess, "vial_1", dict(n="v", base=[0.2, 0.2, 1.0], tilt=40.0))
    assert "The tip's end is [" in F.held_line(sess, "pipette_1", dict(n="p", base=[0.2, 0.2, 0.8], tilt=0.0), "the tip's end")
    assert "that hand's xyz is [0.6, -0.1, 0.955]" in F.hand_at(sess, dict(n="v", base=[0.2, 0.2, 1.0], tilt=1.0), [0.6, -0.1, 0.905])
    monkeypatch.setattr(F, "hand_of", lambda s, d: None)
    assert F.held_line(sess, "vial_1", dict(n="v", base=[0.2, 0.2, 1.0], tilt=1.0)) is None and F.hand_at(sess, dict(n="v", base=[0.2, 0.2, 1.0]), [0.6, -0.1, 0.905]) is None


def test_the_turn_of_the_hand_that_has_the_held_thing_upright():
    from rua.host2 import hand_words as HW

    q = lambda *a: HW.quat(HW.rot_ypr(*a))                                                                   # noqa: E731
    up = [0.0, 0.0, 1.0]
    assert _now.upright_at(q(0, 16, 0), [0, 0, 0], up) == [0, 16, 0]                                         # it is
    # held with the palm down and 16 deg below level; the palm turned to the right lays it on its side: back by the same turn
    R = HW.mat(HW.rot_ypr(0, 0, -90), HW.rot(HW.quat([[HW.rot_ypr(0, 16, 0)[j][i] for j in range(3)] for i in range(3)])))
    a = HW.mul(R, up)
    y, p, r = _now.upright_at(q(0, 0, -90), [0, 0, 0], a)
    b = HW.mul(HW.mat(HW.rot_ypr(y, p, r), [[HW.rot_ypr(0, 0, -90)[j][i] for j in range(3)] for i in range(3)]), a)
    assert b[2] > 0.999
    assert _now.upright_at(None, [0, 0, 0], up) is None and _now.upright_at(q(0, 0, 0), [0, 0, 0], [0, 0, 0]) is None
    d = dict(kind="place", name="v", at=[0.5, 0.0, 1.0], top=[0.53, 0.0, 1.07], tilt=26.0, hand="left", held=True, up_mm=0.0, side_mm=0.0, upright_at=[0, 16, 0],
             place=dict(name="P1", at=[0.5, 0.0, 0.945], side_mm=0.0, up_mm=55.0, way=[0.0, 0.0, -0.055], lean_max=15.0))
    assert "it is upright with that hand at yaw_deg 0, pitch_deg 16, roll_deg 0" in _now.text(d)


def test_two_fingertips_stop_closing_when_both_touch_and_press_a_free_thing_lightly():
    import math
    from types import SimpleNamespace as NS

    from rua.bodies.unitree_g1d_dex3 import session as SS

    S = SS.S

    def run(shape, thing, wide_m=0.012):
        names = [f"left_hand_{n}_joint" for n in S.FINGER_ORDER]
        J = {n: i for i, n in enumerate(names)}
        start = np.array([S.shape_joint_q("left", shape, 0.0)[n] for n in names])
        goal = S.shape_joint_q("left", shape, 1.0)
        f = NS(J=J, tgt=start.copy(), q=start.copy(), qd=np.zeros(len(names)), dt=1 / 120.0, lo=np.full(len(names), -3.0), hi=np.full(len(names), 3.0), shape={}, n=0)
        f.wide = lambda: S.aperture_at(shape, f.frac()) if hasattr(S, "aperture_at") else np.interp(f.frac(), *zip(*S.SHAPES[shape]["aperture"]))
        f.frac = lambda: float(np.linalg.norm(f.q - start) / np.linalg.norm(np.array([goal[n] for n in names]) - start)) * max(t for t, _ in S.SHAPES[shape]["aperture"])

        def step(n=1):
            for _ in range(n):
                f.n += 1
                was = f.q.copy()
                f.q = f.tgt.copy()
                if f.wide() < wide_m:                          # a stiff thing between the tips: the joints stay where the tips meet it
                    f.q = was
        f._step = step
        f.finger_force = lambda side: {k: (5.0 if k != "middle" and float(np.max(np.abs(f.q - f.tgt))) > 1e-6 else 0.0) for k in ("thumb", "index", "middle")}
        f.opening = lambda side: float(f.wide())
        f.gripped = lambda side: thing
        f.holding = lambda side: thing
        f._outcome = lambda control, status, steps, **k: dict(k, status=status, steps=steps)
        o = SS.Session._run_fingers(f, "hand", "left", goal, close_to_stop=True, shape=shape)
        return o, float(np.max(np.abs(f.tgt - f.q)))

    o, lead = run("nip", "vial_2ml_1")
    assert o["status"] == "stopped" and o["reason"] == "contact" and abs(o["measured_opening_m"] - 0.012) < 0.002 and abs(lead - 0.07) < 1e-6
    o, lead = run("nip", "vial_2ml_1_cap")
    assert o["reason"] == "contact" and abs(lead - S.GRIP_LEAD_RAD) < 1e-6
    o, lead = run("tip", "vial_2ml_1")
    assert o["reason"] == "contact" and abs(lead - 0.04) < 1e-6
    o, _ = run("nip", None, wide_m=0.0)
    assert o["status"] == "reached" and math.isclose(o["measured_opening_m"], S.SHAPES["nip"]["aperture"][-1][1], abs_tol=1e-3)


def test_a_shape_asked_for_without_a_value_closes_only_on_what_is_at_its_own_grip_point():
    from rua.host2 import step_session as SS

    v = lambda **k: SS.hand_call(("left", "nip"), {}, {"hands": {"left": dict({"at_grip": None, "holding": None, "gripped": None}, **k)}})[1]["value"]              # noqa: E731
    assert v(at_grip="vial", at_grip_of={"nip": None, "tip": "vial"}) == 1.0                                 # round the vial with the open hand: nip would close 27 mm beside it
    assert v(at_grip=None, at_grip_of={"nip": "vial"}) == -1.0 and v(at_grip="vial", at_grip_of={}) == -1.0 and v(at_grip=None, at_grip_of={}) == 1.0
    assert v(at_grip=None, at_grip_of={"nip": None}, gripped="vial") == -1.0                                 # already between the fingers


def test_a_blocked_goal_says_how_else_the_empty_hand_stands_clear_there():
    from types import SimpleNamespace as NS

    from rua.bodies.unitree_g1d_dex3 import closing as C
    from rua.host2 import session as HS
    from rua.host2 import step_session as SS

    assert C.ways_of("left")[0] == ("palm sideways", 0.0, -90.0) and C.ways_of("right")[0] == ("palm sideways", 0.0, 90.0)
    asked = []

    def openings(bs, hand, poses):
        asked.append(sorted(poses))
        return {s: ([0.046] if s == "nip" and R[2][0] > -0.8 and abs(R[2][1]) < 0.5 else []) for s, (p, R) in poses.items()}      # nip alone, palm down or forward-down
    me = NS(ctx={"container": "vial_1"}, step={"verb_class": "pick"}, ad=NS(openings=openings), bs=None, _shapes_for=HS.TwoHandSession._shapes_for)
    was, F.item = F.item, lambda s, c: {"r": 0.006, "cap": None}
    try:
        assert abs(HS.TwoHandSession._thing_wide(me) - 0.012) < 1e-9 and HS.TwoHandSession._thing_wide(NS(ctx={"container": "x"}, step={"verb_class": "place"})) == 0.0
    finally:
        F.item = was
    r = HS.TwoHandSession._clear_ways(me, "right", [0.5, -0.2, 0.96], C, lambda s: C.of_hand(C.grip_from_point(s), "right"), 0.012)
    assert [w for w, _s in r] == ["fingers forward, palm down", "fingers forward, palm down with pitch_deg 15", "fingers forward-down, palm down-back"] and all(s == ["nip"] for _w, s in r)
    assert asked[0] == ["nip", "pinch", "power", "tip"] and asked[1] == ["nip", "tip"]                        # palm down: a 12 mm thing goes in between the two fingers of power and pinch
    out = {"control": "move", "status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "right_hand_palm_link", "thing": "pad_hood", "depth_mm": 28}, "clear_open": {"pinch": [], "power": []}, "clear_ways": r}
    s = SS._way(out, {"right": {"opening_m": 0.177}})
    assert "pinch or power, however far open; turned otherwise, its grip point there, it stands clear with fingers forward, palm down: nip; " in s
    assert "nor in any closing shape" in SS._way(dict(out, clear_ways=[]), {}) and "turned otherwise" not in SS._way({k: x for k, x in out.items() if k != "clear_ways"}, {})


def test_words_that_already_say_how_a_full_hand_is_turned_keep_its_turn():
    from rua.host2 import hand_words as HW

    q17 = HW.quat(HW.rot_ypr(0, 17, 0))
    assert abs(HW.as_it_is({"fingers": "forward", "palm": "down"}, q17) - 17) < 0.1 and abs(HW.as_it_is({"fingers": "forward"}, q17) - 17) < 0.1
    assert HW.as_it_is({"fingers": "forward", "palm": "left"}, q17) is None and HW.as_it_is({"fingers": "down", "palm": "back"}, q17) is None      # another turn: as asked
    assert HW.as_it_is({"fingers": "forward", "palm": "down", "pitch_deg": 0}, q17) is None and HW.as_it_is({"xyz": [1, 2, 3]}, q17) is None
    assert HW.as_it_is({"fingers": "sideways"}, q17) is None and HW.as_it_is({"fingers": "forward"}, None) is None


def test_the_helpers_presses_of_a_door_key_open_that_door():
    from rua.host2.labtask import assist as AS

    p = lambda k: {"verb_class": "press", "instrument": "mt_xpr204e", "gesture": {"kind": "press", "key": k}}                                                     # noqa: E731
    N = AS.net([p("key_standby"), p("key_door_left"), p("key_door_right"), p("key_door_right")])
    assert {k: d["gesture"]["presses"] for k, d in N["doors"].items()} == {("mt_xpr204e", "door_left_joint"): 1, ("mt_xpr204e", "door_right_joint"): 2} and N["commit_only"] == 1


def test_a_held_things_lean_is_kept_when_the_words_change_only_the_heading():
    """12-22 19:00, 27B, a 100 ml bottle handed over: the hand at yaw 31, 20 deg below level, the bottle upright; "fingers forward, palm down" also went level and leaned it 19 deg."""
    from rua.host2 import hand_words as HW

    q = HW.quat(HW.rot_ypr(31, 20, -1))
    turn, far, vertical = HW.held_turn({"fingers": "forward", "palm": "down"}, q)
    N, R = HW.rot(q), HW.rot(turn)
    assert vertical and abs(far - 20) < 1.0 and all(abs(a - b) < 1e-4 for a, b in zip(N[2], R[2]))                # the vertical as the hand sees it is the same: the thing leans as before
    assert HW.facing(turn) == HW.facing(HW.turned(q, "forward", "down")) and abs(R[1][0]) < 0.02                     # and the fingers point forward
    assert HW.held_turn({"fingers": "forward-left", "palm": "down"}, q)[0] == list(q) and HW.held_turn({"fingers": "forward-left", "palm": "down"}, q)[2] is False
    for other in ({"fingers": "forward", "palm": "left"}, {"fingers": "down", "palm": "back"}, {"fingers": "forward", "palm": "down", "pitch_deg": 0}, {"xyz": [1, 2, 3]}, {"fingers": "sideways"}):
        assert HW.held_turn(other, q) is None                                                                    # another turn, an angle beside the words, no words: as asked


def test_a_neighbour_knocked_over_is_told_once_in_the_call_that_did_it(monkeypatch):
    from types import SimpleNamespace as NS
    from rua.host2 import session as HS, step_session as SS

    now = [[], ["vial_2ml_3"], ["vial_2ml_3"], ["vial_2ml_3", "vial_2ml_1"]]
    monkeypatch.setattr(HS.CH, "scene_name", lambda inner, c: c)
    monkeypatch.setattr(HS.CH, "collateral", lambda inner, pre, own=(): [{"container": n} for n in now.pop(0)] if own == ["vial_2ml_2", "vial_2ml_2_cap"] else 1 / 0)
    me = NS(ctx={"container": "vial_2ml_2", "collateral": {}}, inner=None)
    assert [HS.TwoHandSession._knocked(me) for _ in range(4)] == [[], ["vial_2ml_3"], ["vial_2ml_3"], ["vial_2ml_3", "vial_2ml_1"]]
    assert HS.TwoHandSession._knocked(NS(ctx=None, inner=None)) == []                          # nothing to compare with: no line
    out = {"control": "move", "status": "reached", "knocked": ["vial_2ml_3"]}
    assert SS.say({"control": "move", "hand": "left", "xyz": [0.6, 0.0, 0.9]}, out).endswith("; in this call vial_2ml_3 was knocked over or moved to another place")
    assert "knocked" not in SS.say({"control": "move", "hand": "left", "xyz": [0.6, 0.0, 0.9]}, {"control": "move", "status": "reached"})
