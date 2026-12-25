"""HOST2_HAND_THERE and HOST2_TOLD_PLAIN (rua/host2/told_plain.py): the text of run5 read as a stranger."""
import re

import pytest

from rua.host2 import first_text as FT
from rua.host2 import step_session as SS
from rua.host2 import told_plain as TP
from rua.rl_lab import reward as RD
from rua.skills import _early_touch as ET
from rua.skills import _now
from rua.tests.test_first_text_1223 import HEAD, INSIDE, MARK, NOW, PLACE, STATE, _sess

STOP = "the left wrist yaw would be 45 mm inside mt"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("HOST2_HAND_THERE", "HOST2_TOLD_PLAIN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RUA_FIRST_TEXT", "2")


# ---------------------------------------------------------------------------------------------- HOST2_HAND_THERE
def test_the_facts_say_where_the_hand_would_be(monkeypatch):
    head = [HEAD[0], PLACE.format(INSIDE), STATE]
    was = FT.message(head, MARK, NOW)
    monkeypatch.setenv("HOST2_HAND_THERE", "1")
    out = FT.message(head, MARK, NOW)
    say = " With it there the left hand is at xyz [0.692, 0.123, 0.657], turned as now."
    assert say in out[1] and out[1].replace(say, "") == was[1]                                      # one sentence more, nothing else
    more = "; with it there the left hand is at [0.692, 0.123, 0.657], turned as now"
    assert out[2].count(more + "; it is not in its place now, and held as now the left hand does not get there: ") == 1 and out[2].replace(more, "") == was[2]
    assert RD.grip_blocked(was[1]) is RD.grip_blocked(out[1]) is True                               # what the training reads out of that line stays


def test_a_place_the_hand_gets_to_reads_as_before(monkeypatch):
    from rua.tests.test_first_text_1223 import HAND, NO_WAY
    for line in (HAND, NO_WAY):
        a = FT.message([HEAD[0], PLACE.format(line), STATE], MARK, NOW)
        monkeypatch.setenv("HOST2_HAND_THERE", "1")
        assert FT.message([HEAD[0], PLACE.format(line), STATE], MARK, NOW) == a
        monkeypatch.delenv("HOST2_HAND_THERE")


def later(monkeypatch, sw, **k):
    monkeypatch.setenv("HOST2_HAND_THERE", sw)
    s = _sess([0.176, 0.264, 1.057], (0, 0, -90))
    s.ctx = {"place_turn": dict({"hand": "left", "stop": STOP, "goal": [0.684, 0.125, 0.6], "from_hand": [-0.006, 0.0, -0.057]}, **k)}
    d = {"kind": "place", "name": "t", "hand": "left", "up_mm": 0.0, "tilt": 0.0, "at": [0.170, 0.264, 1.000],
         "place": {"name": "pan", "at": [0.684, 0.125, 0.6], "side_mm": 500.0, "up_mm": 400.0, "way": [0.5, -0.1, -0.4]}}
    _now._place_hand_at(s, d)
    return _now.text(d)


def test_the_target_line_of_later_turns(monkeypatch):
    a, b = later(monkeypatch, "0"), later(monkeypatch, "1")
    more = "; with it there the left hand is at [0.690, 0.125, 0.657], turned as now"                # the place, less base centre minus hand
    assert more in b and b.replace(more, "") == a and b.endswith("held as now the left hand does not get there: " + STOP)
    assert later(monkeypatch, "0", hand="right") == later(monkeypatch, "1", hand="right")


# ---------------------------------------------------------------------------------------------- HOST2_TOLD_PLAIN
def met(on, by="right"):
    return SS.say({"control": "move", "hand": "right", "xyz": [0.5, 0.0, 1.0]}, {"control": "move", "status": "stopped", "reason": "contact", "contact_with": "mt_xpr204e", "contact_on": on, "contact_by": by,
                                                                                "contact_force_n": 12.0})


def test_the_contact_line(monkeypatch):
    a, arm, held = met("hand index 0"), met("elbow"), met("held vial_1")
    assert ": the right arm's hand index 0 met mt_xpr204e with 12 N" in a
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    assert met("hand index 0") == a.replace("the right arm's hand index 0", "the root of the right index finger")
    assert met("elbow") == arm and met("held vial_1") == held


@pytest.mark.parametrize("link,said", (("hand index 0", "root of the right index finger"), ("hand_thumb_2_link", "end of the right thumb"), ("hand middle 1", "end of the right middle finger"),
                                       ("hand palm", ""), ("wrist yaw", ""), ("elbow", "")))
def test_a_digit_is_named_as_in_the_other_lines(monkeypatch, link, said):
    assert TP.digit("right", link) == ""
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    assert TP.digit("right", link) == said and TP.digit(None, link) == ""


def test_what_presses_there(monkeypatch):
    d = {"hands": [{"hand": "left", "to": [0.001, 0.0, 0.0], "on": [["index 1", 4.5], ["palm", 2.0]]}]}
    a = _now._t_hands(d, "its middle")
    assert ", pressed on by its index 1 (4.5 N), palm (2" in a
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    assert ", pressed on by the end of its index finger (4.5 N), its palm (2" in _now._t_hands(d, "its middle")


def test_a_place_s_thing_did_not_stand_where_the_step_began(monkeypatch):
    d = {"kind": "place", "name": "v", "tilt": 0.0, "side_mm": 395.0, "up_mm": -80.0, "hand": None, "held": False, "how": "standing", "on": "at agilent_gc8890b:vial", "gap_mm": 0.0}
    assert _now._stands(d) == "stands upright at agilent_gc8890b:vial, 395 mm from where it stood"
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    assert _now._stands(d) == "stands upright at agilent_gc8890b:vial"
    assert _now._stands(dict(d, kind="pick")).endswith("395 mm from where it stood")                 # a pick's thing did


def test_its_ends_are_named(monkeypatch):
    d = {"kind": "pick", "name": "v", "tilt": 90.0, "side_mm": 0.0, "up_mm": 0.0, "hand": None, "held": False, "how": "lying", "on": "", "gap_mm": 0.0, "at": [0.67, 0.365, 0.886], "mid": [0.661, 0.393, 0.929],
         "top": [0.653, 0.422, 0.971]}
    assert "its ends at [0.670, 0.365, 0.886] and [0.653, 0.422, 0.971]" in _now._t_pick(d)
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    assert "its ends at [0.670, 0.365, 0.886] (base) and [0.653, 0.422, 0.971] (top)" in _now._t_pick(d)


def test_the_early_touch_is_true_beside_a_smaller_opening(monkeypatch):
    """lab 2, qtube15_2: "nip open 46 mm" stood clear in the same line that said "only from 50 mm on"."""
    monkeypatch.setenv(ET.SWITCH, "1")
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    s = ET.sentence(["tip open 50 mm (value 1.00)", "nip open 46 mm (value 1.00)"], 0.017, "qtube15_2")
    assert s == "qtube15_2 is 17 mm wide: when a hand closes on it from a clear opening that begins at 50 mm or more, other parts of the hand than its pads meet qtube15_2 or its cap first"
    assert ET.sentence(["nip open 46 mm"], 0.017, "qtube15_2") == ""


def test_a_hand_set_joint_by_joint_has_a_word(monkeypatch):
    st = {"base": {"station": "s", "u_m": 0.0, "v_m": 0.0}, "calls_left": 60, "hands": {h: {"xyz": [0.1, 0.2, 1.0], "quat_xyzw": [0, 0, 0, 1.0], "shape": s, "opening_m": 0.05} for h, s in (("left", "custom"), ("right", "tip"))}}
    a = SS.state_line(st)
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    b = SS.state_line(st)
    assert SS.state_line(dict(st, hands={"left": dict(st["hands"]["left"], shape="tip", holding="v", under={})})) and TP.room("holding v, below it 233 mm of air, then base_link (under a part of it only)").endswith(
        "then the bench or another fixed part of the room (under a part of it only)")
    assert a.count(", shape ") == 1 and ", shape set joint by joint, opening 50 mm" in b and b.replace(", shape set joint by joint", "") == a


def test_no_name_of_a_nameless_shape(monkeypatch):
    now = {"kind": "x"}
    monkeypatch.setitem(_now._TEXT, "x", lambda d: "as held now the left wrist would be 22 mm inside collision_45/geo there; 5 mm inside Colliders/l6flat_cav_drawn_R1_9000_0; clamp_fume_hood/jaw_left")
    monkeypatch.setitem(_now._TEXT, "y", lambda d: "nmr_tube_4: lies (tilt 111 deg) on base_link; its middle at [0.1, 0.2, 0.3]")
    assert "collision_45/geo" in SS.target_line(now) and " on base_link;" in SS.target_line({"kind": "y"})
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    t = SS.target_line(now)
    assert t.count("the bench or another fixed part of the room") == 2 and not re.search(r"collision_|Colliders", t) and "clamp_fume_hood/jaw_left" in t
    assert "lies (tilt 111 deg) on the bench or another fixed part of the room; its middle" in SS.target_line({"kind": "y"})


D = "/World/envs/env_0/L6Room_l6_room/L6/Storage/"


@pytest.mark.parametrize("path,name", ((D + "duran_desiccator_dn250_01/base_link/body/collision_45/geo", "desiccator_a2"), (D + "StaticCarcass_duran_desiccator_dn250_01/base_link/body/collision_45/geo", "desiccator_a2"),
                                       (D + "duran_desiccator_dn250_03/base_link/body/collision_1/geo", "duran_desiccator_dn250_03"), (D + "bench_1/base_link/collision_1/geo", "")))
def test_the_desiccator_has_its_name(monkeypatch, path, name):
    """lab 3: "-x 25 mm (a fixed part of the room), -x+y 28 mm (a fixed part of the room) .." round a crucible in the desiccator, and "the left wrist would be 23 mm inside body"."""
    from rua.bodies._twohand import worldcontact as WC
    from rua.host2 import manual
    from rua.isaac import clearance as CL
    from rua.skills import _facts                                          # noqa: F401 - puts the names in
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    monkeypatch.setenv("HOST2_ONE_WORD", "1")
    say = lambda: manual.agent_facts(f"- Free space: -x 25 mm ({CL.body_label(path)}).")
    parts = [x for x in path.split("/") if x not in ("", "World", "env_0", "envs")]
    assert "a fixed part of the room" in say() and WC.whose(parts) == ""
    monkeypatch.setenv("HOST2_TOLD_PLAIN", "1")
    assert say() == f"- Free space: -x 25 mm ({name or 'a fixed part of the room'})." and WC.whose(parts) == name
    assert CL.body_label(path).startswith("L6Room_l6_room/L6")             # still one of the room's own shapes for whoever asks


def test_a_leaning_thing_has_the_hand_at_the_turn_that_sets_it_upright(monkeypatch):
    """12-24, the policy asked with both wordings: it turned the hand to the angles that set the bottle upright and sent it to the xyz of the leaning one: 72 mm beside the place."""
    from types import SimpleNamespace as NS

    import numpy as np

    from rua.host2 import hand_words as HW
    from rua.skills import _facts, _now
    H, now, goal = [0.2, -0.2, 1.1], (20.0, 17.0, 5.0), [0.6, 0.0, 0.9]
    A, off = np.array(HW.rot_ypr(*now)), np.array([0.03, 0.02, -0.09])
    up = _now.upright_at(HW.quat(HW.rot_ypr(*now)), [0.0, 0.0, 0.0], [0.05, 0.0, 0.1])
    monkeypatch.setattr(_facts, "model_xyz", lambda sess, h: list(H))

    def told(tilt, upright):
        s = NS(bs=None, ad=NS(observe=lambda bs: {"hands": {"right": {"xyz": H, "quat_xyzw": HW.quat(HW.rot_ypr(*now))}}}),
               ctx={"place_turn": {"hand": "right", "stop": "the right wrist would be 26 mm inside mt", "goal": goal, "from_hand": off.tolist()}})
        d = {"kind": "place", "name": "tube", "hand": "right", "up_mm": 0.0, "held": True, "at": (np.array(H) + off).tolist(), "tilt": tilt, "place": {"name": "Q3", "at": goal, "side_mm": 450.0, "up_mm": 100.0, "lean_max": 15.0}}
        if upright:
            d["upright_at"] = up
        _now._place_hand_at(s, d)
        return d["place"], _now.text(d)
    assert "hand_there" not in told(26.6, True)[0]                         # the switch off: as before
    monkeypatch.setenv("HOST2_HAND_THERE", "1")
    p, line = told(26.6, True)
    land = np.array(p["hand_there"]) + np.array(HW.rot_ypr(*up)) @ A.T @ off
    assert np.abs(land - np.array(goal)).max() < 1.5e-3
    assert "; with it there the right hand is at [{:.3f}, {:.3f}, {:.3f}], yaw_deg {}, pitch_deg {}, roll_deg {}; it is not in its place now".format(*p["hand_there"], *up) in line
    assert "hand_there" not in told(26.6, False)[0]                        # it leans and nothing says how it is set upright
    p, line = told(0.5, False)
    assert np.allclose(p["hand_there"], np.array(goal) - off, atol=1e-3) and "], turned as now; it is not in its place now" in line


def test_nothing_stands_before_a_place_at_which_the_hand_does_stand_clear(monkeypatch):
    """12-24, asked with both wordings: with the xyz of the hand that does not get there in front, first moves to the clear place told behind it fell from 81 to 64 of 100."""
    monkeypatch.setenv("HOST2_HAND_THERE", "1")
    why = "the end of the right index finger would be 8 mm inside hach_dr6000 (clear of it 30 mm away from there)."
    assert TP.fact("right", "[0.598, 0.118, 1.013]", "turned as now", why + " From here it does not stand clear at that exact point turned about the upright by any other angle (15 deg apart up to 90, then 30) either.")
    for behind in (" With its base centre 10 mm above that point the hand stands clear as it is turned now: that hand's xyz is then [0.598, 0.118, 1.023]; its base is then 17 mm below the rim of the hole.",
                   " With its base centre 20 mm above that point the hand stands clear at yaw_deg -20, pitch_deg 13, roll_deg -1: that hand's xyz is then [0.69, 0.12, 0.677].",
                   " That hand turned about the upright by 30 deg does: it takes the right hand to xyz [0.61, 0.1, 1.0], yaw_deg 30."):
        assert TP.fact("right", "[0.598, 0.118, 1.013]", "turned as now", why + behind) == ""


@pytest.mark.parametrize("behind", ["; over its place that hand stands clear only where its base centre is still 10 mm above its place", "; that hand stands clear there with yaw_deg 30, pitch_deg 0, roll_deg 0"])
def test_nor_in_the_lines_of_later_turns(monkeypatch, behind):
    from types import SimpleNamespace as NS

    from rua.host2 import hand_words as HW
    from rua.skills import _facts, _now
    monkeypatch.setenv("HOST2_HAND_THERE", "1")
    monkeypatch.setattr(_facts, "model_xyz", lambda sess, h: [0.2, -0.2, 1.1])

    def place(stop):
        s = NS(bs=None, ad=NS(observe=lambda bs: {"hands": {"right": {"xyz": [0.2, -0.2, 1.1], "quat_xyzw": HW.quat(HW.rot_ypr(0, 0, 0))}}}), ctx={"place_turn": {"hand": "right", "stop": stop, "goal": [0.6, 0.0, 0.9], "from_hand": [0.0, 0.0, -0.06]}})
        d = {"kind": "place", "name": "t", "hand": "right", "up_mm": 0.0, "at": [0.2, -0.2, 1.04], "tilt": 0.0, "place": {"name": "Q3", "at": [0.6, 0.0, 0.9], "side_mm": 450.0, "up_mm": 100.0}}
        _now._place_hand_at(s, d)
        return d["place"]
    assert "hand_there" in place("the right wrist would be 26 mm inside mt") and "hand_there" not in place("the right wrist would be 26 mm inside mt" + behind)
