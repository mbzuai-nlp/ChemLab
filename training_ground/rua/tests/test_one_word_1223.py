"""HOST2_ONE_WORD (rua/host2/one_word.py): one feedback says one thing once; at 0 word for word as before."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import one_word as OW
from rua.host2 import step_session as SS
from rua.host2.vision import quiet as QU
from rua.skills import _now as N


def sess(share=0.02, grip="b", hold=None, other=None):
    ad = NS(gripped=lambda bs, h: grip if h == "right" else other, holding=lambda bs, h: hold if h == "right" else None, opening=lambda bs, h: 0.046)
    return NS(ad=ad, bs=NS(lifted_share=lambda n: share), step={"verb_class": "uncap"})


@pytest.fixture
def one(monkeypatch):
    monkeypatch.setenv("HOST2_ONE_WORD", "1")


@pytest.mark.parametrize("share, state, target", [
    (0.02, "its fingers grip b, which something else still carries", "gripped by the right hand, something else still carries it"),
    (0.45, "its fingers grip b and carry 45 % of its weight, something else the rest", "gripped by the right hand, which carries 45 % of its weight"),
    (1.3, "its fingers grip b and carry all of its weight, something else presses on it too", "in the right hand"),
    (-3.0, "its fingers grip b, which something else still carries", "gripped by the right hand, something else still carries it")])
def test_state_and_target_go_by_one_measurement(one, share, state, target):
    s = sess(share)
    assert SS.in_hand({"gripped": "b", "grip_share": OW.share(s, "b")}) == state
    d = {"name": "b", "hand": "right", "held": True, "tilt": 0.0, "up_mm": 0.7, **N._carry(s, "b", "right")}
    assert N._stands(d) == target + ", 0.7 mm above where it stood"
    assert not QU.WORDS.sub("", "right hand [0, 0, 0], opening 40 mm, " + state + ", touches the left hand (3 N)").count("weight")


def test_held_alone_a_cap_both_hands_and_off_are_as_before(one, monkeypatch):
    assert N._carry(sess(hold="b"), "b", "right") == {} and OW.share(sess(), "b_cap") is None and OW.share(sess(other="b"), "b") is None and N._carry(sess(), "b", None) == {}
    assert N._stands({"name": "b", "hand": "right", "tilt": 0.0, "up_mm": 0.7}) == "in the right hand, 0.7 mm above where it stood"
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert OW.share(sess(), "b") is None and N._carry(sess(), "b", "right") == {} and OW.begin(sess(), {"control": "move", "hand": "left"}) is None
    assert SS.in_hand({"gripped": "b"}) == "its fingers grip b, which something else still carries"


MOVE = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 1.0]}


def refused(thing="cyl_h2_1", one_word=None, item=None, depth=35, back=None):
    out = {"control": "move", "status": "stopped", "reason": "goal_inside", "goal_inside": {"part": "left_hand_index_1_link", "thing": thing, "depth_mm": depth, **({"back_mm": back} if back else {})},
           "hands": {"left": {"xyz": [0.4, 0.1, 1.0], "shape": "power", "opening_m": 0.177}}, "clear_open": {"pinch": [0.055, 0.126], "power": [0.150, 0.177]},
           "clear_words": ["pinch open 55 to 126 mm (value -0.13 to 1.00)", "power open 150 to 177 mm (value 0.69 to 1.00)"]}
    if one_word is not None:
        out["one_word"] = one_word
    if item:
        out["item"] = item
    return SS.say(MOVE, out)


def test_off_the_refused_move_reads_as_before():
    s = refused()
    assert "(hand open 177 mm) would be 35 mm inside cyl_h2_1: it stopped" in s
    assert "; there the hand stands clear in the shape pinch open 55 to 126 mm (value -0.13 to 1.00) or power open 150 to 177 mm (value 0.69 to 1.00)" in s


def test_the_opening_is_the_one_the_way_was_judged_with(one):
    w = OW.begin(sess(), MOVE)
    assert w == {"open_m": {"left": 0.046}}
    s = refused(one_word=w)
    assert "(hand open 46 mm as the move began, 177 mm now) would be 35 mm inside" in s and "power open 150 to 177 mm" in s


def test_not_inside_and_clear_with_one_opening(one):
    s = refused(one_word={"open_m": {"left": 0.176}}, back=45)
    assert "(hand open 176 mm) would be 35 mm inside cyl_h2_1 (clear of it 45 mm away from there): it stopped" in s
    assert "stands clear in the shape pinch open 55 to 126 mm (value -0.13 to 1.00)" in s and "power open" not in s


def test_the_robot_itself_and_a_thing_that_was_pushed(one):
    w = {"open_m": {"left": 0.176}}
    assert "there, the robot itself not counted, the hand stands clear in the shape pinch" in refused("the robot's torso", w)
    assert "there, as things stand now, the hand stands clear in the shape pinch" in refused("b", w, {"name": "b", "moved_mm": 14.0})


def test_grip_why_says_hangs_only_of_what_the_hand_holds_alone(one, monkeypatch):
    from rua.skills import _reward as RW
    from rua.skills.uncap.scene import grip_why
    hold = [None]
    s = NS(inner=NS(P=lambda n: NS(held=[False]), env_index=0), bs=None, ad=NS(gripped=lambda bs, h: "jar", holding=lambda bs, h: hold[0]))
    monkeypatch.setattr(RW, "touches_of", lambda s: lambda: [{"hand": "left", "item": "jar_cap", "link": "left_hand_index_1_link", "n": 13.0}])
    assert grip_why(s, "jar") == "the left hand's index (13 N) presses on it, and the same hand grips jar too: cap and container are one thing in that hand"
    hold[0] = "jar"
    assert "jar itself hangs in the same hand with nothing else carrying it" in grip_why(s, "jar")
    hold[0] = None
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert "jar itself hangs in the same hand" in grip_why(s, "jar")


def test_a_closing_on_a_valve_head_names_the_piece(one, monkeypatch):
    rows = [{"link": "right_hand_thumb_2_link", "item": "valvehead_cyl_h2_1", "prim": "valvehead_cyl_h2_1/regulator_knob/c", "n": 9.0, "hand": "right"},
            {"link": "right_hand_middle_1_link", "item": "valvehead_cyl_h2_1", "prim": "valvehead_cyl_h2_1/base/c", "n": 5.0, "hand": "right"}]
    on = {"thumb": OW.piece(rows[0]), "middle": OW.piece(rows[1])}
    assert on == {"thumb": "the adjusting knob", "middle": "the valve's fixed body"} and OW.piece({"item": "beaker_1", "prim": "beaker_1/x"}) is None
    a = {"control": "hand", "hand": "right", "shape": "power", "value": -1}
    out = {"control": "hand", "status": "stopped", "reason": "contact", "fingers_stopped": {"thumb": True, "middle": True}, "stopped_on": on, "measured_opening_m": 0.021, "one_word": {},
           "hands": {"right": {"xyz": [0.5, 0.1, 1.0], "one_side": ["thumb", "the adjusting knob"]}}}
    s = SS.say(a, out)
    assert "thumb stopped on the adjusting knob; middle stopped on the valve's fixed body; opening 21 mm; its thumb on the adjusting knob, its fingers not" in s and "holding nothing" not in s
    out["hands"]["right"] = {"xyz": [0.5, 0.1, 1.0], "between": "the adjusting knob"}
    assert "the adjusting knob is between its thumb and its fingers" in SS.say(a, out)
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert OW.piece(rows[0]) is None


class _Inner:
    def __init__(self):
        self.at, self.in_hand = {"b": [0.0, 0.0, 0.9], "b_cap": [0.2, 0.0, 0.92]}, set()

    def pose(self, n):
        return self.at[n], [0.0, 0.0, 0.0, 1.0]

    def tilt_deg(self, q):
        return 0.0

    def held(self, n):
        return n in self.in_hand


def _recap(monkeypatch, verb="recap"):
    from rua.isaac import checks as CH
    monkeypatch.setattr(CH, "scene_name", lambda inner, n: n)
    inner = _Inner()
    return NS(step={"verb_class": verb, "container": "b"}, ctx={"container": "b"}, inner=inner, bs=NS(),
                           ad=NS(gripped=lambda bs, h: None, opening=lambda bs, h: 0.1)), inner


def test_a_loose_cap_that_was_pushed_is_said(one, monkeypatch):
    s, inner = _recap(monkeypatch)
    a, out = {"control": "move", "hand": "left", "xyz": [0.2, 0.0, 0.95]}, {"control": "move", "status": "reached"}
    was = OW.begin(s, a)
    inner.at["b_cap"] = [0.227, 0.0, 0.92]
    OW.end(out, was, s)
    assert out["one_word"]["cap_moved"]["moved_mm"] == 27.0 and "cap" not in out["one_word"]
    assert "in this call b_cap was moved 27 mm" in SS.say(a, out)


def test_a_cap_in_a_hand_or_on_its_container_is_not_said_to_have_been_moved(one, monkeypatch):
    s, inner = _recap(monkeypatch)
    for before, after, held in (([0.2, 0.0, 0.92], [0.3, 0.0, 0.92], True), ([0.2, 0.0, 0.92], [0.201, 0.0, 0.92], False)):
        inner.at["b_cap"], inner.in_hand = before, {"b_cap"} if held else set()
        was, out = OW.begin(s, {"control": "move", "hand": "left"}), {}
        inner.at["b_cap"] = after
        OW.end(out, was, s)
        assert "cap_moved" not in out["one_word"]
    was = OW.begin(s, {"control": "move", "hand": "left"})             # cap and container pushed along together
    inner.at = {n: [p[0] + 0.05, p[1], p[2]] for n, p in inner.at.items()}
    out = {}
    OW.end(out, was, s)
    assert "cap_moved" not in out["one_word"]
    s2, _ = _recap(monkeypatch, "pick")
    assert "cap" not in OW.begin(s2, {"control": "move", "hand": "left"})


def test_a_held_cap_is_not_called_inside_its_own_container(one):
    a = {"control": "move", "hand": "right", "xyz": [0.6, -0.2, 1.06]}
    out = {"control": "move", "status": "stopped", "reason": "contact", "one_word": {}, "goal_inside": {"part": "held bottle_100ml_1_cap", "thing": "bottle_100ml_1", "depth_mm": 10}}
    assert "inside" not in SS.say(a, out)
    assert "would be 10 mm inside bottle_100ml_1" in SS.say(a, dict(out, reason="goal_inside"))
    assert "would be 10 mm inside bottle_100ml_2" in SS.say(a, dict(out, goal_inside=dict(out["goal_inside"], thing="bottle_100ml_2")))
    assert "would be 10 mm inside bottle_100ml_1" in SS.say(a, {k: v for k, v in out.items() if k != "one_word"})


def test_a_container_turned_under_a_standing_cap_costs_the_count(one):
    a = {"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": -450, "regrip": True}
    out = {"control": "turn", "status": "stopped", "reason": "grip_lost", "turned_deg": -62.0, "grips": 6, "cap_count_deg": 277.0, "cap_asked_deg": 450.0, "one_word": {},
           "cap_container_turned_deg": -92.0, "cap_itself_turned_deg": -4.0}
    s = SS.say(a, out)
    assert "the container turned 92 deg that way under the cap, the cap itself 4 deg: on its thread the cap went 88 deg back" in s and "does not count" not in s
    s = SS.say(a, dict(out, cap_container_turned_deg=-50.0, cap_itself_turned_deg=-300.0, turned_deg=-450.0))       # the cap went on: the old words are true
    assert "the cap itself turned 300 deg of it" in s and "the container turned 50 deg along with it, which the thread does not count" in s
    assert "which the thread does not count" in SS.say(a, {k: v for k, v in out.items() if k != "one_word"})
    assert OW.thread_back(180.0, 119.0, 0.0).endswith("119 deg back") and OW.thread_back(180.0, -40.0, 100.0) == ""       # an uncap; the bottle dragged the other way loosens


def test_a_lying_thing_with_fingers_on_it_is_not_said_to_be_lifted(one):
    d = {"name": "b", "hand": "left", "up_mm": 42.0, "tilt": 90.0, "carry": 0.02}
    assert N._stands(d) == "gripped by the left hand, something else still carries it, lying, tilted 90 deg"
    assert "42 mm above where it stood" in N._stands(dict(d, carry=0.6)) and "42 mm above where it stood" in N._stands({k: v for k, v in d.items() if k != "carry"})
    assert "3 mm above where it stood" in N._stands(dict(d, tilt=5.0, up_mm=3.0))


def test_a_bottle_with_its_cap_between_the_fingers_that_stayed_behind_is_said(one, monkeypatch):
    from rua.host2 import cap_and_glass as CG
    from rua.host2 import left_behind as LB

    monkeypatch.setenv(LB.ENV, "1")
    pair = {"left": {"each_on": ["b", "b_cap"], "one_piece": "b"}}
    monkeypatch.setattr(CG, "each_on", lambda sess, side: pair.get(side, {}))
    p = {"left": [0.5, 0.1, 1.0], "right": [0.5, -0.1, 1.0]}
    s = NS(bs=None, ad=NS(gripped=lambda bs, h: None, holding=lambda bs, h: None, grasp_w=lambda bs, h: p[h], hands=lambda bs: ("left", "right")))
    a = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 1.1]}
    was = LB.before(s, a)
    p["left"] = [0.5, 0.1, 1.1]
    assert LB.after(s, a, was) is None                                  # it is between them still
    pair.clear()
    assert LB.after(s, a, was) == "b"
    assert SS.say(a, {"control": "move", "status": "reached", "left_behind": "b", "one_word": {}}).endswith("; b, which the left hand's fingers had between them when this call began, did not come with it")
    pair["left"] = {"one_piece": "b"}
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert LB.before(s, a) is None


def test_what_came_along_is_not_said_to_have_stayed(one, monkeypatch):
    from rua.host2 import left_behind as LB

    monkeypatch.setenv(LB.ENV, "1")
    p, g, thing = {"left": [0.5, 0.1, 0.9]}, {"left": "b_cap"}, {"b_cap": [0.5, 0.1, 0.88]}
    s = NS(bs=None, inner=NS(pose=lambda n: (thing[n], None)), ad=NS(gripped=lambda bs, h: g.get(h), holding=lambda bs, h: None, grasp_w=lambda bs, h: p[h], hands=lambda bs: ("left",)))
    a = {"control": "move", "hand": "left", "xyz": [0.5, 0.1, 1.1]}
    was = LB.before(s, a)
    p["left"], g["left"] = [0.5, 0.1, 1.1], None
    assert LB.after(s, a, was) == "b_cap"                              # the cap stands where it stood
    thing["b_cap"] = [0.5, 0.1, 1.085]
    assert LB.after(s, a, was) is None                                 # it hangs under the hand, gripped by the rule or not


def test_a_stopped_turn_is_not_cut_in_the_middle_of_a_word(one):
    m = "the left arm met b (on: hand_thumb_2): the open bottle of the cap in this hand has gone 3 mm and 0 deg since the motion began, " + "pressed on by that hand itself, with nothing of the other hand on it; the turn was stopped there" * 1
    assert len(m) > 200 and OW.whole({"one_word": {}}, m) == m and OW.whole({}, m) == m[:200]
    assert OW.whole({"one_word": {}}, "a word, " * 60).endswith("word")


# ------------------------------------------------------------------------------------------ 12-23 21:00, after the reading in the simulator (slot 73)
@pytest.mark.parametrize("m, left", [
    ("turned 15.0 deg (commanded 15)", ""), ("24 grips; turned 0 of 8 deg in 24 grips", ""), ("turned 78 of 720 deg in 3 grips", ""),
    ("step cap: 2400 steps used; the hand is 19.1 mm / 2.6 deg from the goal; turned 19.4 of 22 deg", "; step cap: 2400 steps used; the hand is 19.1 mm / 2.6 deg from the goal"),
    ("closing again the right hand grips nothing, not what it held; turned 82 of 360 deg in 3 grips", "; closing again the right hand grips nothing, not what it held")])
def test_a_stopped_turns_degrees_are_said_once(m, left):
    assert OW.stopped_turn({"one_word": {}}, m) == left and OW.stopped_turn({}, m) == f"; {m}"
    a = {"control": "turn", "hand": "left", "axis": [0, 1, 0], "angle_deg": 70}
    out = {"status": "stopped", "reason": "joint_limit", "turned_deg": 15.04, "part_deg": 15, "message": m}
    old, new = SS.say(a, out), SS.say(a, dict(out, one_word={}))
    assert m in old and "turned 15 deg of the 70 deg asked" in new and "; ;" not in new and "commanded" not in new and len(new) < len(old)


def test_a_note_and_a_whole_line_are_said_once_in_a_feedback():
    k = " [the left hand has something in it and is turned so already ({} deg off those exact directions): its turn is kept]"
    y = " [yaw_deg 90 used beside fingers / palm: the hand is turned to ypr [90, -0, 0]]"
    c = ["move(left -> [0.5, 0.0, 1.0]): reached" + k.format(18), "move(left -> [0.6, 0.0, 1.0]): reached" + k.format(17), "turn(left): refused", "turn(left): refused", "turn(left): refused",
         "move(right -> [0.5, 0.0, 1.0]): reached" + y, "move(right -> [0.4, 0.0, 1.0]): reached" + y, "hand(right): reached [an]", "hand(left): reached [an]"]
    assert OW.once(c, False) == c
    o = OW.once(c, True)
    assert o == [c[0], "move(left -> [0.6, 0.0, 1.0]): reached [its turn is kept as in call 1]", c[2], "the same as call 3, word for word", "the same as call 3, word for word",
                 c[5], "move(right -> [0.4, 0.0, 1.0]): reached [turned as in call 6]", c[7], c[8]]                              # (a note shorter than the pointer stays)
    assert OW.once([c[0], c[0].replace("left", "right")], True)[1].endswith("its turn is kept]")                      # the other hand's own note
    p = ["hand(right, value -1): reached; its point is now [0.675, 0.410, 1.048]", "hand(right, value 1): reached; its point is now [0.675, 0.410, 1.048]"]
    assert OW.once(p, True) == p                                                                                       # a place at the end of the line is no note
    assert OW.once(["a", "a", "b", "b"], True) == ["a", "the same as call 1, word for word", "b", "the same as call 3, word for word"]


def test_how_far_the_hand_gets_names_what_does_not_get_there_last():
    r = {"reach_x": "x nowhere palm right, 0.59 palm down (both fingers forward), nowhere fingers down"}
    assert OW.reach(r) == r["reach_x"] and OW.reach(dict(r, one_word={})) == "x 0.59 palm down (both fingers forward); not at all palm right or fingers down"
    assert OW.reach({"one_word": {}, "reach_x": "x nowhere palm right, nowhere fingers down"}) == "no x at all palm right or fingers down"
    assert OW.reach({"one_word": {}, "reach_x": "x 0.70 palm left"}) == "x 0.70 palm left"


def test_a_container_that_lies_is_not_told_how_far_it_may_stand(monkeypatch):
    d = {"tilt": 90.0, "side_mm": 10.0, "how": "lying", "on": "on hood_pad:P1"}
    monkeypatch.delenv("HOST2_ONE_WORD", raising=False)
    assert not OW.fallen(d)
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    assert OW.fallen(d) and not OW.fallen(dict(d, tilt=4.0, how="upright")) and not OW.fallen(dict(d, tilt=20.0, how="tilted"))
    assert "no fault" not in N._stands(dict(d, shift_ok_mm=None)) and "10 mm from where it stood" in N._stands(dict(d, shift_ok_mm=None))


def test_a_held_thing_keeps_its_own_name():
    assert OW.part_name({"one_word": {}}, "held bottle_100ml_1_cap") == "held bottle_100ml_1_cap"
    assert OW.part_name({}, "held bottle_100ml_1_cap") == "held bottle 100ml 1 cap"                       # switch off: as before
    assert OW.part_name({}, "left_hand_index_1_link") == "left hand index 1"


@pytest.mark.parametrize("link, words", [("right_hand_thumb_2_link", "end of the right thumb"), ("right_hand_thumb_1_link", "root of the right thumb"), ("left_hand_index_1_link", "end of the left index finger"),
                                         ("left_hand_middle_0_link", "root of the left middle finger"), ("right_wrist_yaw_link", "right wrist"), ("left_shoulder_yaw_link", "left shoulder"),
                                         ("right_hand_palm_link", "right hand palm"), ("arm", "arm"), ("left_elbow_link", "left elbow")])
def test_a_link_in_a_readers_words(monkeypatch, link, words):
    assert OW.part_name({"one_word": {}}, link) == words
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert OW.part_on_host(link) == link.replace("_link", "").replace("_", " ")
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    assert OW.part_on_host(link) == words


def test_lean_has_its_unit():
    l = "robot at pads_storage, u_m 0.0, v_m 0.06; column 0.14 m, lean 31.69, turn -56.79 deg; 58 robot calls left"
    assert OW.units(l, True) == l.replace("31.69,", "31.69 deg,") and OW.units(l, False) == l and OW.units("the bottle leans", True) == "the bottle leans"


def test_the_room_has_one_name(monkeypatch):
    from rua.host2.first_text import _named
    from rua.host2.manual import agent_facts

    was = "- 60 mm beside its middle stands L6Room_l6_room/L6, as high as its top; -y 12 mm (L6Room_l6_room/L6)"
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert "stands the room's bench, wall or shelf, as high" in _named([agent_facts(was)])[0]
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    assert _named([agent_facts(was)] * 2) == ["- 60 mm beside its middle stands a fixed part of the room, as high as its top; -y 12 mm (a fixed part of the room)"] * 2


@pytest.mark.parametrize("on, part", [("0", "right wrist yaw"), ("1", "right wrist")])
def test_the_tools_end_line_names_the_link(monkeypatch, on, part):
    monkeypatch.setenv("HOST2_ONE_WORD", on)
    monkeypatch.setattr(N, "_t_still", lambda d, n: "")
    monkeypatch.setattr(N, "_down", lambda d, n: None)
    n = {"words": 1, "what": "drawing", "hand_at": [0.5, 0.0, 1.1], "room": {"why": {"why": "goal_inside", "part": "right_wrist_yaw_link", "mm": 26, "thing": "mt_xpr204e"}}}
    assert f"the {part} would be 26 mm inside mt_xpr204e" in N._t_tip_more({"end": "the tip", "hand": "right"}, n)


def test_the_digits_on_a_door_have_names(monkeypatch):
    """[target] of a door: "on it now: the right hand's middle 1 on its vent_handle, edge, 17 mm from the grip's middle (11 N)" (rehearsal of next_g4, k 104)."""
    from rua.skills.door import facts as DF
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    assert DF._digit("right", "middle 1") == "the end of the right middle finger" and DF._digit("left", "thumb 2") == "the end of the left thumb" and DF._digit("left", "palm") == "the left hand's palm"
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert DF._digit("right", "middle 1") == "the right hand's middle 1"


def test_one_name_for_a_cylinders_valve_head(monkeypatch):
    from rua.host2 import manual as MA
    ln = "- Free space around the wheel: -x 51 mm (the valve of cyl_n2_rb); from x 0.42 z 1.582 (the regulator_knob of cyl_n2_rb), from x 0.54 z 1.623 (the handwheel of cyl_n2_rb). Open the valve of cyl_n2_rb."
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    got = MA.agent_facts(ln)
    assert "-x 51 mm (the valve head of cyl_n2_rb)" in got and "(the regulator knob of cyl_n2_rb)" in got and "(the handwheel of cyl_n2_rb). Open the valve of cyl_n2_rb." in got
    monkeypatch.setenv("HOST2_ONE_WORD", "0")
    assert MA.agent_facts(ln) == ln
