"""HOST2_PLAIN_FACTS (five wordings of the first message), HOST2_BELOW_MOUTH (the open mouth under a held thing), HOST2_SEAT_AHEAD=2 (the turns the line before names)."""
import sys
from types import SimpleNamespace as NS

import pytest

from rua.host2 import below_it as BI
from rua.host2.vision import quiet as Q
from rua.skills import _facts as F, _plain as PL

LOW = "rbf stands in ring. Lowest height .. while it closes on its 50 mm, before ..: Either hand: fingers down, palm back: pinch 1.046. Not below its top: fingers forward, palm down with pitch_deg 15. Left hand: not below its top: fingers forward-down, palm down."
NECK = " With its grip point on the axis of rbf a hand stands clear (the way there not looked at) and closes with all its digits on its 27 mm part, where its wall is upright, at: yaw_deg 0, pitch_deg 15."
REACH = "- From here the middle of it is 0.3 m ahead: within reach of both hands with the fingers forward (palm down, or the left hand's to the right, the right hand's to the left), not with the fingers down (the arm's joints alone, nothing in the way counted: a grip point gets to x 0.83 .. 0.88 there, with the fingers down to 0.26)."


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv("HOST2_PLAIN_FACTS", "1")


def test_off_every_word_as_before():
    assert PL.body(LOW + NECK) == LOW + NECK and PL.first_the_bracket(REACH) == REACH
    k = PL.kinds(("palm_down",), ["fingers forward, palm down with pitch_deg 15"], F.LOW_WORDS["palm down"])
    assert k == ("palm_down",) and PL.pitched(["palm right", "palm down"], k) == ["palm right", "palm down"]
    assert PL.stands_in(None, "x", "clamp_fume_hood") == ("clamp_fume_hood", "the rack's own parts are")


def test_palm_down_with_the_pitch_that_grips(on):
    got = ["fingers forward, palm down with pitch_deg 15", "fingers forward, palm down with pitch_deg 25"]
    assert F.said_ways(PL.pitched(["palm right", "palm down"], PL.kinds(("side", "palm_down"), got, F.LOW_WORDS["palm down"]))) == "fingers forward with palm right or palm down (pitch_deg 15 to 25)"
    level = PL.kinds(("palm_down",), got + ["fingers forward, palm down"], F.LOW_WORDS["palm down"])
    assert PL.pitched(["palm down"], level) == ["palm down"] and PL.pitched(["palm down"], None) == ["palm down"]


def test_not_below_its_top_is_of_the_body(on):
    s = PL.body(LOW + NECK)
    assert ". On its 50 mm wide body not below its top: fingers forward, palm down with pitch_deg 15" in s and "Left hand: on its 50 mm wide body not below its top: " in s and s.endswith(NECK)
    assert PL.body(LOW) == LOW                                     # no hold on a neck behind it: as before


def test_one_name_and_its_own_parts(on):
    s = NS(inner=NS(where=lambda n: ({}, "hood_clamp:C1", {})))
    assert PL.stands_in(s, "nmr_tube_1", "clamp_fume_hood") == ("clamp_fume_hood (its place: hood_clamp:C1)", "clamp_fume_hood's own parts are")
    assert PL.stands_in(NS(inner=NS(where=lambda n: (None, "on the bench", {}))), "a", "ring")[0] == "ring" and PL.stands_in(NS(inner=None), "a", "ring")[0] == "ring"


def test_the_condition_in_front(on):
    s = PL.first_the_bracket(REACH)
    assert ": by the arm's joints alone, nothing in the way counted, within reach of both hands with the fingers forward (palm down, or" in s
    assert s.endswith("not with the fingers down (a grip point gets to x 0.83 .. 0.88 there, with the fingers down to 0.26).")


def _room(monkeypatch, sides):
    k = iter(sides)
    sq = NS(raycast_closest=lambda o, v, d: {"hit": (h := next(k)) is not None, "collision": h})
    monkeypatch.setitem(sys.modules, "omni.physx", NS(get_physx_scene_query_interface=lambda: sq))
    from rua.isaac import checks as CH
    monkeypatch.setattr(CH, "_local_corners", lambda inner, n: [[0.05, 0.05, 0.25], [-0.05, -0.05, 0.0]])
    return NS(_key_of_path=lambda p: p, inner=NS(scene=NS(assets={"waste": 1}), pose=lambda n: ((0.5, 0.0, 0.8), (0.0, 0.0, 0.0, 1.0))))


def test_the_mouth_of_an_open_vessel(monkeypatch):
    s = _room(monkeypatch, ["waste"] * 4)
    assert BI.mouth(s, (0.5, 0.0, 0.81), "waste") == pytest.approx(1.05)
    assert BI.mouth(_room(monkeypatch, ["waste", "waste", None, "waste"]), (0.5, 0.0, 0.81), "waste") is None      # over its shoulder, not in it
    assert BI.mouth(s, (0.5, 0.0, 1.048), "waste") is None and BI.mouth(s, (0.5, 0.0, 0.81), "bench") is None


def test_the_mouths_words_and_the_quiet_text():
    b = {"air_mm": 236, "then": "waste_org", "mouth_mm": 15, "thing": "vial"}
    assert BI.words(b) == ", below it the open mouth of waste_org: its rim 15 mm lower, its floor inside 236 mm lower"
    assert BI.words({**b, "mouth_mm": -12}) == ", below it the inside of waste_org: it is 12 mm below the rim, 236 mm over the floor inside"
    assert BI.say({"left": b}) == "; under vial in the left hand: the open mouth of waste_org: its rim 15 mm lower, its floor inside 236 mm lower"
    for m in (15, -12):
        assert Q.WORDS.sub("", "shape tip, opening 14 mm, holding vial" + BI.words({**b, "mouth_mm": m}) + "; clear") == "shape tip, opening 14 mm; clear"
    assert BI.words({"air_mm": 9, "then": "the bench"}) == ", below it 9 mm of air, then the bench"


@pytest.mark.parametrize("v, q", [("1", None), ("2", [0.0, 0.0, 0.0, 1.0])])
def test_the_port_place_by_the_turn_the_other_line_names(monkeypatch, v, q):
    from rua.skills import _facts, _seat_ahead as SA, _tube_ways as TW
    monkeypatch.setenv("HOST2_SEAT_AHEAD", v)
    asked = []
    monkeypatch.setattr(TW, "ways", lambda s, h, p, a, q_now=None: asked.append(q_now) or [])
    monkeypatch.setattr(_facts, "closing", lambda s: NS())
    monkeypatch.setattr(_facts, "shape_points", lambda s: {"nip": 1})
    monkeypatch.setattr(_facts, "at", lambda s, p: tuple(p))
    monkeypatch.setattr(_facts, "model_xyz", lambda s, h: (0.0, 0.0, 0.0))
    ad = NS(openings=1, observe=lambda bs: {"hands": {h: {"quat_xyzw": [0, 0, 0, 1], "shape": "open"} for h in ("left", "right")}})
    plug = NS(verb="connect", in_hand=None, ends=["e"], port=lambda e: ((0.5, 0, 1.0), (1, 0, 0)))
    assert SA.line(NS(ad=ad, bs=None), plug, lambda p, n: ((0.4, 0, 0.9), (0, 0, 1), (0.4, 0, 0.95)), ["t"]) is None and asked == [q, q]


def test_the_rooms_name_and_the_double_comma(on, monkeypatch):
    from rua.skills import _now as N, _tool_words as TW
    n = {"home": {"thing": "L6Room_l6_room", "past": [0.1, 0.2, 1.3], "out": None}, "hand_at": [0.1, 0.2, 1.2], "hand_ypr": [0, 0, 0]}
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    assert "past a fixed part of the room (lower" in TW.home_words(n) and ",, " not in N._t_hand_at({"hand": "right"}, n, "8 mm above it,") and "8 mm above it, upright, " in N._t_hand_at({"hand": "right"}, n, "8 mm above it,")
    monkeypatch.setenv("HOST2_PLAIN_FACTS", "0")
    assert "past L6Room_l6_room" in TW.home_words(n) and "it,, upright" in N._t_hand_at({"hand": "right"}, n, "8 mm above it,")


def test_what_the_named_turns_do_to_the_held_vessel(on, monkeypatch):
    from rua.host2 import hand_words as HW
    monkeypatch.setattr(F, "hand_of", lambda s, d: "right")
    monkeypatch.setattr(F, "at", lambda s, p: tuple(float(c) for c in p))
    now = HW.quat(HW.rot_ypr(-35.0, *F.WAY_PR["side"]["right"]))                                      # palm left, turned about the vertical: the tube upright in it
    s = NS(bs=None, ad=NS(observe=lambda bs: {"hands": {"right": {"quat_xyzw": now}}}))
    d = {"n": "tube_15ml_2", "base": (0.5, 0.0, 1.0), "axis": (0.0, 0.0, 1.0)}
    t = PL.leans(s, d)
    assert t == "As tube_15ml_2 sits in the right hand now, it would lean 0 deg with the fingers forward and palm left, 90 deg with the fingers forward and palm down, 90 deg with the fingers down (a turn about the vertical does not change that)."
    monkeypatch.setattr(F, "hand_of", lambda s, d: None)
    assert PL.leans(s, d) is None
    monkeypatch.setenv("HOST2_PLAIN_FACTS", "0")
    monkeypatch.setattr(F, "hand_of", lambda s, d: "right")
    assert PL.leans(s, d) is None


def test_a_tube_end_near_the_limit_of_its_port(monkeypatch):
    from rua.skills import _rare as RA
    T = {"axial_m": 0.002, "lateral_m": 0.0015, "angle_deg": 5.0}
    assert RA._takes(T, 0.2, 1.4, 1.0) == "; the port takes it when the hand opens now"
    monkeypatch.setenv("HOST2_PLAIN_FACTS", "1")
    assert RA._takes(T, 0.2, 1.4, 1.0) == "; the port takes it if it lies so when the hand has opened: only 0.1 mm beside it is left to the limit"
    assert RA._takes(T, 0.2, 0.9, 1.0) == "; the port takes it when the hand opens now"


def test_a_thing_that_may_lie_there_is_not_told_as_a_fault():
    """run6 k 93, a 10 mL syringe lying at prep_pad:P3, paid by the rule."""
    from rua.skills import _now as N
    d = {"kind": "place", "name": "syringe_10ml_1", "at": [0.5, 0.0, 1.0], "tilt": 90.0, "on": "at prep_pad:P3", "how": "lies", "gap_mm": 0.0, "side_mm": 0.0, "up_mm": 0.0,
         "place": {"side_mm": 3.0, "up_mm": 4.0, "lean_max": 15.0, "name": "prep_pad:P3", "at": [0.5, 0.0, 1.0]}}
    was = N._t_place(d)
    assert "it leans more than the 15 deg its place allows" in was
    d["place"]["may_lie"] = True
    now = N._t_place(d)
    assert "leans more" not in now and "it does not stand within 15 deg of upright; lying within 15 deg of one of its stable lying poses counts at its place too" in now
