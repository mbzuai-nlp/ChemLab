"""RUA_FIRST_TEXT - the first message of a step ends with the [target] line of turn 0 (1), its facts in order (2); HOST2_TRUE_WORDS - a press's distance as
the finger's end came to the key, shapes by the name of their thing.  Texts from run3.  No simulator."""
import re

import numpy as np
import pytest

from rua.bodies._twohand import worldcontact as WC
from rua.host2 import first_text as FT
from rua.host2 import hand_words as HW
from rua.skills.press import facts as PF

STATE = ("== THE START (also in the variable start_state) ==\n[state] left hand [0.176, 0.264, 1.057], fingers forward, palm right (ypr [0, 0, -90]), shape pinch, opening 43 mm, holding h2so4_96_100ml\n"
         "[state] right hand [0.186, -0.263, 1.058], fingers forward, palm down (ypr [20, 19, 0]), shape open, opening 177 mm, holding nothing\n[state] robot at acids_cabinet, u_m 0.0; 60 robot calls left")
PLACE = ("== FACTS (measured as the step starts) ==\n"
         "- h2so4_96_100ml: in the left hand, upright. Its base centre is [-0.008, 0.002, -0.057] from that hand's xyz (in the action frame, turned as now).\n"
         "- The place acids_cabinet:A:S2-03: h2so4_96_100ml's base centre belongs at [0.684, 0.125, 0.6], within 50 mm sideways and 25 mm in height, tilted less than 15 deg.{}")
HAND = "\n- With the left hand turned as now it is there when that hand's xyz is [0.692, 0.123, 0.657]."
NO_WAY = "\n- Its base centre at exactly that point, upright in the left hand as it is held now: the hand stands clear, but no way to it was found from where it is now (in the way: std_cu_1000)."
INSIDE = "\n- Its base centre at exactly that point, upright in the left hand as it is held now: the left hand palm would be 21 mm inside std_cu_1000."
NOW = {"kind": "place"}
MARK = "[target] h2so4_96_100ml: in the left hand"
HEAD = ["== THE STEP (place) ==\nInstruction: put it there", PLACE.format(HAND), STATE, "the cameras' note"]


def test_off_is_the_message_as_it_was(monkeypatch):
    for v in (None, "0", "", "x"):
        monkeypatch.delenv("RUA_FIRST_TEXT", raising=False) if v is None else monkeypatch.setenv("RUA_FIRST_TEXT", v)
        assert FT.mode() == 0 and FT.message(HEAD, MARK, NOW) == HEAD


def test_one_adds_the_target_line_only(monkeypatch):
    monkeypatch.setenv("RUA_FIRST_TEXT", "1")
    out = FT.message(HEAD, MARK, NOW)
    assert out[2] == STATE + "\n" + MARK and [out[0], out[1], out[3]] == [HEAD[0], HEAD[1], HEAD[3]]
    assert FT.message(HEAD, "", None) == HEAD                                          # a host that does not say where the thing stands


@pytest.mark.parametrize("line", [HAND, NO_WAY])
def test_two_says_the_place_for_the_hand(monkeypatch, line):
    """run3: 5 of 38 first acts were right where the text gave only the thing's own place, 96 of 96 where it gave the hand's."""
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    out = FT.message([HEAD[0], PLACE.format(line), STATE], MARK, NOW)
    place = [l for l in out[1].split("\n") if l.startswith("- The place ")]
    assert len(place) == 1 and re.search(r"takes the left hand to xyz \[0\.692, 0\.123, 0\.657\], turned as now: h2so4_96_100ml then stands upright in it, its base centre at \[0\.684, 0\.125, 0\.6\]", place[0])
    assert "it is not in its place now: it stands there once the left hand is at [0.692, 0.123, 0.657], turned as now" in out[2]
    said = MARK + "; it is not in its place now: it stands there once the left hand is at [0.692, 0.123, 0.657], turned as now"      # the host's own line has it: once
    assert FT.message([HEAD[0], PLACE.format(line), STATE], said, NOW)[2].startswith(STATE + "\n" + said) and FT.message([HEAD[0], PLACE.format(line), STATE], said, NOW)[2].count("once the left hand") == 1
    assert ("no way to it was found" in place[0]) == (line is NO_WAY) and "that hand's xyz is" not in out[1]


def test_a_place_the_hand_does_not_get_to_is_no_place_to_go(monkeypatch):
    """12-23, balance pan (verb 158, two policies): the hand was sent to its xyz at a place where its wrist would be 45 and 135 mm inside the balance, stopped before it and opened."""
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    held = "; it is not in its place now, and held as now the left hand does not get there: the left hand palm would be 21 mm inside std_cu_1000"
    for mark in (MARK, MARK + held, MARK + "; it is not in its place now: it stands there once the left hand is at [0.692, 0.123, 0.657], turned as now"):
        out = FT.message([HEAD[0], PLACE.format(INSIDE), STATE], mark, NOW)
        place = next(l for l in out[1].split("\n") if l.startswith("- The place "))
        assert "base centre belongs at [0.684, 0.125, 0.6]" in place and "Held as now the left hand does not get there: the left hand palm would be 21 mm inside std_cu_1000." in place
        assert "0.692, 0.123, 0.657" not in out[1] + out[2] and out[2].count("does not get there") == 1 and out[2].endswith("21 mm inside std_cu_1000")


def test_the_clear_place_above_it_stands_in_the_target_line(monkeypatch):
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    up = INSIDE + " With its base centre 20 mm above that point the hand stands clear {}: that hand's xyz is then [0.69, 0.12, 0.677]."
    for way, said in (("as it is turned now", "turned as now"), ("at yaw_deg -20, pitch_deg 13, roll_deg -1", "yaw_deg -20, pitch_deg 13, roll_deg -1")):
        t = FT.message([HEAD[0], PLACE.format(up.format(way)), STATE], MARK, NOW)[2]
        assert t.endswith("does not get there: the left hand palm would be 21 mm inside std_cu_1000; it stands clear with the base centre 20 mm higher: once the left hand is at [0.69, 0.12, 0.677], " + said)


def test_the_line_of_later_turns_says_so_too_until_robot_or_grip_change():
    from rua.skills import _facts, _now
    at_, xyz_ = [0.170, 0.264, 1.000], [0.176, 0.264, 1.057]

    def line(**k):
        s = _sess(xyz_, (0, 0, -90))
        s.ctx = {"place_turn": dict({"hand": "left", "stop": "the left wrist yaw would be 45 mm inside mt", "goal": [0.684, 0.125, 0.6], "from_hand": [-0.006, 0.0, -0.057]}, **k)}
        d = {"kind": "place", "name": "t", "hand": "left", "up_mm": 0.0, "tilt": 0.0, "at": at_, "place": {"name": "pan", "at": [0.684, 0.125, 0.6], "side_mm": 500.0, "up_mm": 400.0, "way": [0.5, -0.1, -0.4]}}
        _now._place_hand_at(s, d)
        return _now.text(d)
    assert line().endswith("(its base centre there: [0.684, 0.125, 0.600]); it is not in its place now, and held as now the left hand does not get there: the left wrist yaw would be 45 mm inside mt")
    assert "once the left hand is at" not in line()
    for other in (dict(hand="right"), dict(goal=[0.684, 0.325, 0.6]), dict(from_hand=[-0.006, 0.03, -0.057])):          # another hand, the robot elsewhere, the thing held elsewhere: not known any more
        assert "does not get there" not in line(**other) and "once the left hand is at" in line(**other)
    s = _sess(xyz_, (0, 0, -90)); s.ctx = {}
    _facts._turn_stopped(s, "left", [0.006, 0.0, 0.057], [0, 0, 0], "the hand stands clear, but no way to it was found from where it is now")
    assert not s.ctx                                                      # only the way is missing: the hand's place is right


def test_a_text_of_an_unknown_form_passes_as_it_is(monkeypatch):
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    odd = "== FACTS (x) ==\n- A line nobody knows.\n- Another: 3 mm."
    out = FT.message([HEAD[0], odd, STATE], "", {"kind": "base"})
    assert out[1] == odd and out[2] == STATE


def test_no_advice():
    src = open(FT.__file__, encoding="utf-8").read().split("def message")[0]
    said = " ".join(re.findall(r'f?"([^"\n]*)"', src)).lower()
    assert not re.search(r"\b(should|must|try|better|first,|make sure|remember)\b", said)


# ------------------------------------------------------------------------------------------------ HOST2_TRUE_WORDS
F = {"key_1": {"c": np.array([0.5, 0.0, 1.0]), "n": np.array([-1.0, 0.0, 0.0]), "u": np.array([0.0, 1.0, 0.0]), "v": np.array([0.0, 0.0, 1.0]), "hu": 0.01, "hv": 0.01, "kind": "zone"}}
WHO = "its key key_1, the asked one"


def test_a_press_says_how_near_the_finger_came():
    """run3: 91 of 91 presses drew back to where they began (29.4 to 29.8 mm) before the end was read."""
    end = [np.array([0.4701, 0.0, 1.0])]
    assert PF.end_text(F, ["key_1"], WHO, end) == " (the finger's end is 29.9 mm in front of its face)"
    assert PF.end_text(F, ["key_1"], WHO, end, 0.0294) == " (the finger's end came to 0.5 mm from its face, and has drawn back since)"
    assert "came to 20.5 mm" in PF.end_text(F, ["key_1"], WHO, [np.array([0.4501, 0.0, 1.0])], 0.0294)      # a finger's side on the key: its end stayed away


def test_the_texts_name_them_and_the_planner_does_not_change(monkeypatch):
    """Things are compared by short_name's result (host2/bodies.py things_in): it stays; only the text says whose the shape is."""
    from rua.host2 import manual as M
    from rua.host2 import step_session as SS

    line = "- the right wrist yaw would be 40 mm inside collision_94/geo; ValveHead_valvehead_cyl_n2_rb, Clamp_clamp_fume_hood/jaw_left"
    monkeypatch.delenv("HOST2_TRUE_WORDS", raising=False)
    monkeypatch.setattr(WC, "OWNER", {})
    assert M.agent_facts(line) == line and SS.thing("ValveHead_valvehead_cyl_n2_rb/x") == "ValveHead_valvehead_cyl_n2_rb"
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    assert "inside a fixed part there;" in M.agent_facts(line)
    assert WC.short_name("/World/envs/env_0/desiccator_a2/collision_94/geo") == "collision_94/geo"
    assert M.agent_facts(line) == "- the right wrist yaw would be 40 mm inside desiccator_a2; the valve head of cyl_n2_rb, clamp_fume_hood/jaw_left"
    WC.short_name("/World/envs/env_0/oven_1/collision_94/geo")                         # two things have a shape of that name: neither is said
    assert "inside a fixed part there;" in M.agent_facts(line)
    assert SS.thing("ValveHead_valvehead_cyl_n2_rb/x") == "the valve head of cyl_n2_rb" and SS.thing("Clamp_clamp_bench/jaw_right") == "clamp_bench"


# ------------------------------------------------------------------------------------------------ HOST2_PLACE_HAND_AT
def _sess(xyz, ypr, hand="left"):
    from types import SimpleNamespace as NS
    return NS(bs=None, ctx={}, ad=NS(observe=lambda bs: {"hands": {hand: {"xyz": xyz, "quat_xyzw": HW.quat(HW.rot_ypr(*ypr))}}}))


def test_the_target_line_says_the_place_of_the_hand(monkeypatch):
    from rua.skills import _facts, _now
    monkeypatch.setattr(_facts, "model_xyz", lambda sess, h: [0.176, 0.264, 1.057])
    d = {"name": "h2so4", "hand": "left", "up_mm": 0.0, "held": True, "at": [0.168, 0.266, 1.0], "tilt": 0.4, "place": {"name": "S2-03", "at": [0.684, 0.125, 0.6], "side_mm": 535.0, "up_mm": 400.0, "way": [0.516, -0.141, -0.4]}}
    _now._place_hand_at(_sess([0.176, 0.264, 1.057], (0, 0, -90)), d)
    assert d["place"]["hand_at"] == [0.692, 0.123, 0.657] and "hand_ypr" not in d["place"]
    assert _now._t_place(d).endswith("; it is not in its place now: it stands there once the left hand is at [0.692, 0.123, 0.657], turned as now")
    near = dict(d, place=dict(d["place"], side_mm=4.0, up_mm=3.0)); near["place"].pop("hand_at")
    _now._place_hand_at(_sess([0.176, 0.264, 1.057], (0, 0, -90)), near)
    assert "hand_at" not in near["place"] and "not in its place" not in _now._t_place(near)      # it is there


def test_a_leaning_thing_has_the_turn_that_sets_it_upright(monkeypatch):
    """The hand turned to hand_ypr at hand_at holds the thing's base centre at the place and its axis upright: reckoned here from the pose alone."""
    from rua.skills import _facts, _now
    H, now = [0.2, -0.2, 1.1], (20.0, 17.0, 5.0)
    A, off_h, ax_h = np.array(HW.rot_ypr(*now)), np.array([0.01, 0.02, -0.09]), None
    up = _now.upright_at(HW.quat(HW.rot_ypr(*now)), [0.0, 0.0, 0.0], [0.03, 0.0, 0.1])
    assert up is not None
    B = np.array(HW.rot_ypr(*up)); ax_h = A.T @ (np.array([0.03, 0.0, 0.1]) / np.linalg.norm([0.03, 0.0, 0.1]))
    assert float((B @ ax_h)[2]) > 0.9999                                               # that turn does set it upright
    monkeypatch.setattr(_facts, "model_xyz", lambda sess, h: list(H))
    at = (np.array(H) + A @ off_h).tolist()
    d = {"name": "tube", "hand": "right", "up_mm": 0.0, "held": True, "at": at, "tilt": 16.7, "upright_at": up, "place": {"name": "Q3", "at": [0.6, 0.0, 0.9], "side_mm": 450.0, "up_mm": 100.0, "lean_max": 15.0}}
    _now._place_hand_at(_sess(H, now, "right"), d)
    assert np.allclose(np.array(d["place"]["hand_at"]) + B @ off_h, [0.6, 0.0, 0.9], atol=1.5e-3)
    s = _now._t_place(d)
    assert "it stands there, upright, once the right hand is at" in s and "turned as now" not in s
    d2 = dict(d, upright_at=None, place={k: v for k, v in d["place"].items() if not k.startswith("hand")})
    _now._place_hand_at(_sess(H, now, "right"), d2)
    assert "hand_at" not in d2["place"]                                                # it leans and no upright turn is known: nothing is said


def test_the_owners_lines_are_not_said_twice(monkeypatch):
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    pour = "== FACTS (x) ==\n- Its mouth: a round one, 30 mm across."
    assert FT.message([HEAD[0], pour, STATE], "", {"kind": "pour", "tilt": 0, "pf": {"facts": 1}, "more": {"runs_deg": 40, "done_deg": 60}})[1] == pour
    assert "tilt of 40 deg" in FT.message([HEAD[0], pour, STATE], "", {"kind": "pour", "tilt": 0, "more": {"runs_deg": 40, "done_deg": 60}})[1]
    held = "== FACTS (x) ==\n- The cap is held in the left hand.{}"
    now = {"kind": "recap", "closing": True, "hand": "left", "to_seat": [0.1, 0, 0], "tilt": 0}
    own = "\n- The cap is not on the thread now: it stands on the thread start once the left hand is at [0.1, 0.2, 0.3], turned as now."
    assert "all the way down" in FT.message([HEAD[0], held.format(""), STATE], "", now)[1]
    assert "all the way down" not in FT.message([HEAD[0], held.format(own), STATE], "", now)[1]


def test_the_turn_the_facts_name_is_the_turn_the_target_line_names(monkeypatch):
    """12-23, sensitiser k 16: the facts said yaw_deg -71 (as it is turned the hand does not stand clear there), the first form of this line "turned as now" with another xyz."""
    from rua.skills import _facts, _now
    H, now = [0.183, -0.188, 1.058], (19.0, 0.0, 90.0)
    monkeypatch.setattr(_facts, "model_xyz", lambda sess, h: list(H))
    d = {"name": "rose_bengal", "hand": "right", "up_mm": 0.0, "held": True, "at": [0.139, -0.182, 1.0], "tilt": 0.3, "top": [0.139, -0.182, 1.105],
         "place": {"name": "hood_pad:P4", "at": [0.482, -0.370, 0.945], "side_mm": 391.0, "up_mm": 55.0, "lean_max": 15.0, "tol_mm": [47.0, 25.0]}}
    sess = _sess(H, now, "right")
    _facts._turn_told(sess, "right", (-71, 0, 90))
    _now._place_hand_at(sess, d)
    assert np.allclose(d["place"]["hand_at"], [0.476, -0.414, 1.003], atol=2e-3)               # the start facts' number: [0.476, -0.414, 1.002]
    assert _now._t_place(d).endswith("yaw_deg -71, pitch_deg 0, roll_deg 90")
    d["place"] = {k: v for k, v in d["place"].items() if not k.startswith("hand")}
    turned = _sess(H, (-71.0, 0.0, 90.0), "right"); turned.ctx = sess.ctx                       # it has been turned so: as now
    _now._place_hand_at(turned, d)
    assert "hand_ypr" not in d["place"] and d["place"]["hand_at"] == [0.526, -0.376, 1.003]
    d["place"] = {k: v for k, v in d["place"].items() if not k.startswith("hand")}
    lying = dict(d, top=[0.239, -0.182, 1.0], tilt=90.0, upright_at=None)                       # it has slipped round in the hand: that turn no longer sets it upright
    _now._place_hand_at(sess, lying)
    assert "hand_at" not in lying["place"]


@pytest.mark.parametrize("body", ["unitree_g1d_dex3", "unitree_h2plus"])
def test_the_manual_says_what_of_the_robot_is_solid_for_itself(monkeypatch, body):
    from rua.host2 import manual as M
    old = "collides with everything except itself"
    for on, collide, wrong in (("0", "1", True), ("1", "1", False), ("1", "0", True)):
        monkeypatch.setenv("HOST2_TRUE_WORDS", on)
        monkeypatch.setenv("HOST2_HANDS_COLLIDE", collide)
        t = M.serve(body, "pick")["text"]
        assert (old in t) == wrong and ("meets the other arm from the elbow down" in t) != wrong


def test_what_whole_messages_from_a_simulator_showed(monkeypatch):
    """12-23, ten first messages of the ICP lab read with every text switch on."""
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    head = "== FACTS (x) ==\n"
    # a line that points at the one before it stays behind it
    f = head + "- Between the robot and the cap (along y 0): the floor.\n- Both hands are in front of that and lower now: at z 0.61.\n- Free space around it: +x 20 mm.\n- It is a cap."
    out = FT.message([HEAD[0], f, STATE], "", {"kind": "x"})[1].split("\n")
    assert out[1] == "- It is a cap." and out[-1].startswith("- Both hands") and out[-2].startswith("- Between the robot")
    # the places of the hand that holds the pipette are said once, first
    t = head + ("- The tool: p.\n- draw: the tip's end in jar, 1 to 6 mm under the surface, that is z 0.950 to 0.956, within 26 mm of its axis at x 0.766, y 0.165; upright.\n"
                "- Where the right hand is, holding p as it does now: in the draw place: [0.1, 0.2, 0.3].")
    hand = {"kind": "tool", "hand": "right", "at": [0.7, 0.1, 1.0], "lean": {"deg": 0}}
    out = FT.message([HEAD[0], t, STATE], "", hand)[1].split("\n")
    assert out[2].startswith("- Where the right hand is") and "with the right hand at xyz" not in out[3]


def test_one_wording_for_the_hands_place(monkeypatch):
    from rua.skills import _now
    d, n = {"hand": "left", "end": "the tip's end"}, {"hand_at": [0.1, 0.2, 0.3], "still": {"in": "jar", "down_mm": 5.0, "hand_at": [0.1, 0.2, 0.4]}}
    monkeypatch.delenv("HOST2_TRUE_WORDS", raising=False)
    assert _now._t_hand_at(d, n, "it comes there") == "; it comes there with the left hand at [0.100, 0.200, 0.300], turned as now" and "with the left hand at [0.100, 0.200, 0.400]" in _now._t_still(d, n)
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    assert _now._t_hand_at(d, n, "it comes there") == "; it comes there once the left hand is at [0.100, 0.200, 0.300], turned as now" and "once the left hand is at [0.100, 0.200, 0.400]" in _now._t_still(d, n)
    assert "with the left hand at" in _now._t_hand_at(d, n, "it stands on the thread start", "with the {} hand at")      # said of now, where it is there


def test_where_the_robot_stands_is_said_once(monkeypatch):
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    st = STATE + "\n[state] robot at standards_cabinet, u_m 0.1, v_m 0.37; 60 robot calls left"
    f = "== FACTS (x) ==\n- It is a door.\n- The robot stands at u_m {}, v_m 0.37 of the station: its front 0.37 m from the station's front line."
    assert "stands at u_m" not in FT.message([HEAD[0], f.format("0.10"), st], "", {"kind": "x"})[1]
    assert "stands at u_m" in FT.message([HEAD[0], f.format("0.20"), st], "", {"kind": "x"})[1]       # not the same: it stays
    assert "stands at u_m" in FT.message([HEAD[0], f.format("0.10"), STATE], "", {"kind": "x"})[1]    # not said elsewhere: it stays


def test_the_reach_line_of_a_thing_only_the_forward_ways_reach():
    six = ". Farthest x of a hand's grip point at that height and side (joints alone, nothing in the way counted, best yaw): left hand 0.93 palm right, 0.89 palm down, {} fingers down; right hand 0.91 palm left, 0.92 palm down, {} fingers down: "
    ways = "within reach of the left hand (fingers forward with palm right or palm down) and of the right hand (fingers forward with palm left or palm down)."
    at, new = "- It is 0.51 m ahead of the chassis front", ("within reach of both hands with the fingers forward (palm down, or the left hand's to the right, the right hand's to the left), not with the fingers down "
                                                            "(the arm's joints alone, nothing in the way counted: a grip point gets to x 0.89 .. 0.93 there, with the fingers down ")
    assert FT._forward(at + six.format("0.71", "0.73") + ways + " More.") == at + ": " + new + "to 0.71 .. 0.73). More."
    assert FT._forward(at + six.format("nowhere", "0.73") + ways) == at + ": " + new + "to 0.73)." and FT._forward(at + six.format("nowhere", "nowhere") + ways).endswith("with the fingers down nowhere).")
    one = at + six.format("0.71", "0.73") + "within reach of the left hand (fingers forward with palm right)."
    assert FT._forward(one) == one


def test_the_reach_line_of_a_thing_every_way_reaches():
    six = ". Farthest x of a hand's grip point at that height and side (joints alone, nothing in the way counted, best yaw): left hand 0.91 palm right, 0.92 palm down, 0.73 fingers down; right hand 0.93 palm left, 0.90 palm down, 0.71 fingers down: within reach of "
    at = "- It is 0.40 m ahead of the chassis front, 0.12 m to the left (x {}, y 0.12)"
    assert FT._no_xy(FT._reach(at.format("0.67") + six + "both hands. More.")) == ("- It is 0.40 m ahead of the chassis front, 0.12 m to the left: within reach of both hands (the arm's joints alone, nothing in the way "
                                                                                "counted: a grip point gets to x 0.71 .. 0.93 there, by how the hand points). More.")
    for l in (at.format("0.67") + six + "the left hand (fingers down).", at.format("0.75") + six + "both hands."):       # one way does not get to x 0.75 (24 of 177 lines said "both hands .. fingers down": false)
        assert FT._reach(l) == l


def test_whose_way_and_what_is_in_front(monkeypatch):
    """read cold."""
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    assert "within reach of the left hand and of the right hand (fingers" in FT._short("within reach of the left hand and of the right hand (fingers forward with palm left)")
    st = "== THE START (x) ==\n[state] left hand [0.2, 0.2, 1.1], fingers forward, palm right (ypr [0, 0, -90]), shape open, opening 177 mm, holding nothing\n[state] right hand [0.2, -0.2, 1.1], fingers forward, palm left (ypr [0, 0, 90]), shape open, opening 177 mm, holding nothing"
    f = ("== FACTS (x) ==\n- The handwheel of c: 60 mm across.\n- With its grip point at the wheel's middle a hand touches nothing else there when it is turned so: fingers right, palm down (left hand): power %s; "
         "fingers left, palm down (right hand): power %s; fingers forward, palm down (left or right hand): pinch %s.")
    import re
    v = FT.VALUE.pattern
    assert v                                                              # (the form of the openings is VALUE's; whole messages are checked with run3's records)
    b = "== FACTS (x) ==\n- Between the robot and the wheel (along y 0.00; heights of what lies there up to its top): from x 0.28 the floor.\n- Both hands are in front of that and lower now: at z 0.61 and 0.61, the surfaces reach up to z 0.90."
    assert "Both hands are in front of what lies there, before the wheel, and lower now: at z 0.61" in FT.message([HEAD[0], b, st], "", {"kind": "x"})[1]


def test_a_thing_out_of_the_arms_reach_is_not_called_within_reach(monkeypatch):
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")
    off = "\n- Its base centre at exactly that point, upright in the left hand as it is held now: out of the arm's reach by 46 mm. That hand turned about the upright axis (from where the robot stands, that exact point only) by 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180 deg: not clear either; nor 25 mm to any side of it."
    r = "\n- From where the robot stands the middle of h2so4_96_100ml standing there is 0.41 m ahead of the chassis front, 0.12 m to the left (x 0.68, y 0.12): within reach of the left hand (fingers down) and of the right hand (fingers down)."
    out = FT.message([HEAD[0], PLACE.format(off) + r, STATE], MARK, NOW)[1]
    assert "does not get there: out of the arm's reach by 46 mm. From here it does not stand clear at that exact point turned about the upright by any other angle (30 deg apart) either, nor 25 mm to any side of it." in out
    assert "within reach, empty and at its best turn, of the left hand" in out


def test_how_far_each_hold_goes_round_stands_behind_the_ways_the_furthest_first():
    line = ("- The grip held so, the arm's joints with column and waist go round with the leaf from here (nothing in the way counted; 90 deg asked): fingers left, palm forward: 53 deg in the left hand, "
            "none in the right hand (the robot's right elbow has no room there); fingers right, palm forward: 88 deg in the right hand.")
    out = FT._round(["- the leaf", "- its grip", "- ways", "- more", line, "- last"], 3)
    assert out[3] == ("- With the hand closed round the grip (value -1) in one of these ways, how far the arm's joints with column and waist go round with the leaf from here, of the 90 deg asked (nothing in the way counted): right hand, fingers right, palm forward: 88 deg; "
                      "left hand, fingers left, palm forward: 53 deg; right hand, fingers left, palm forward: none (the robot's right elbow has no room there).")
    assert out[:3] + out[4:] == ["- the leaf", "- its grip", "- ways", "- more", "- last"] and FT._round(["- a", "- b"], 1) == ["- a", "- b"]


@pytest.mark.parametrize("turns,words", [("", "30, 60 or 90 deg to either side about the upright either"), (", 15, -15, 45, -45, 75, -75", "15, 30, 45, 60, 75 or 90 deg to either side about the upright either"),
                                         (", 120, -120, 150, -150, 180", "about the upright by any other angle (30 deg apart) either"),
                                         (", 15, -15, 45, -45, 75, -75, 120, -120, 150, -150, 180", "about the upright by any other angle (15 deg apart up to 90, then 30) either")])
def test_the_turns_that_were_asked_in_short(turns, words):
    s = f"x. That hand turned about the upright axis (from where the robot stands, that exact point only) by 30, -30, 60, -60, 90, -90{turns} deg: not clear either; nor 20 mm to any side of it."
    assert FT._short(s) == f"x. From here it does not stand clear at that exact point turned {words}, nor 20 mm to any side of it."


def test_the_angles_that_are_not_clear_behind_one_that_is():
    s = "by -75 deg: it stands clear, but no way to it was found from where it is now (by -75 deg: yaw_deg -96); by 30, -30, 60, -60, 90, -90, 15, -15, 45, -45, 75, 120, -120, 150, -150, 180 deg: not clear either."
    assert FT._short(s) == "by -75 deg: it stands clear, but no way to it was found from where it is now (by -75 deg: yaw_deg -96); by no other angle asked (15 or 30 deg apart)."
