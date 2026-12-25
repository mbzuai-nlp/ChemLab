"""two sentences of the [target] line that said something else than the thing they were about."""
import pytest

from rua.host2 import xrd_stage as XG
from rua.skills import _now

from .test_target_line_1222 import JAR, NS, World, capped, thing


def test_a_cap_in_the_air_does_not_lie_on_the_pad_under_it(monkeypatch):
    """run3, slot 34 k 43: the cap hung on the shut finger tips 221 mm over the pad, "off, lies on hood_pad:P1"."""
    import rua.skills.recap.reward as RC
    monkeypatch.setattr(RC, "seat", lambda inner, n: ([1.41, 0.1, 1.2], NS(cfg=NS(thread_start_m=0.005))))
    air = {"mm": 0.4}
    monkeypatch.setattr(_now, "_on", lambda sess, n, where: ("on hood_pad:P1", air["mm"]))
    w = World(monkeypatch, "uncap", thing([1.41, 0.10, 1.0], cap=capped()))
    w.item["cap"].update(p=[1.9, 0.1, 0.95], c=[1.9, 0.1, 0.95])
    say = lambda: w.line({"cap_on": False}, twist_deg=451.0, need_deg=450.0)  # noqa: E731
    assert "off, lies on hood_pad:P1; centred" in say()
    air["mm"] = 221.0
    assert "off, in no hand, 221 mm of air between it and what is under it; centred" in say() and "lies on hood" not in say()
    monkeypatch.setenv("HOST2_AIR_SAYS", "1")
    monkeypatch.setattr(_now, "_kept_by", lambda sess, n: ["holder_quant_r15"] if n == f"{JAR}_cap" else [])
    assert "off, in no hand, lying on or hanging in holder_quant_r15, 221 mm of air under its lowest point" in say()


def test_the_line_says_how_the_plate_lies_to_the_clip_that_judges_it(monkeypatch):
    """run3: 4 of 4 plates let go 19.6 mm short of the back stop, "20 mm sideways .. its place" (40 mm allowed by the same facts), MISPLACED."""
    to = {"instrument": "rigaku_miniflex600_external_cooling", "slot": "sample"}
    q0 = (0.0, 0.0, 0.0, 1.0)
    at = {"p": (0.0, -0.0191, -0.002)}
    monkeypatch.setattr(XG, "in_clip", lambda inner, n, want: XG.clip_numbers((0, 0, 0), q0, at["p"], q0, 0.0) if XG.on() and XG.is_stage(want) else None)
    w = World(monkeypatch, "place", thing([1.6, 0.104, 0.9], where=(0.9, "tray:slot_3")), ctx={"plan": {"to": to}})
    say = lambda side=0.0196: w.line({}, across_m=side, above_m=0.0, tilt_deg=0.0)  # noqa: E731
    monkeypatch.setenv("HOST2_XRD_STAGE", "0")
    assert "clip" not in say()
    monkeypatch.setenv("HOST2_XRD_STAGE", "1")
    assert "; it does not sit in the clip there: its far end is 19.6 mm short of the back stop (3 at most); from its base" in say() + "; from its base"
    assert "clip" not in say(0.3)                                             # on its way there: the clip is not spoken of
    at["p"] = (0.0008, 0.0002, -0.002)
    assert "; it sits in the clip there" in say(0.001)
    (rule,) = XG.rule_lines("xrd_holder_1", to)
    assert "read-out" not in rule and "[target]" in rule


@pytest.mark.parametrize("c, says", [
    ({"in_clip": False, "short_mm": 0.3, "across_mm": 2.0, "up_mm": 0.0, "tilt_deg": 0.0}, "it lies 2.0 mm beside the middle between the two lips (1.5 at most)"),
    ({"in_clip": False, "short_mm": 4.4, "across_mm": 0.0, "up_mm": 4.0, "tilt_deg": 9.7}, "4.4 mm short of the back stop (3 at most), its base is 4.0 mm over the clip's floor (1 at most), it is 9.7 deg off the clip's plane (3 at most)"),
    ({"in_clip": False, "short_mm": -2.0, "across_mm": 0.0, "up_mm": 0.0, "tilt_deg": 0.0}, "2.0 mm past the back stop")])
def test_every_part_of_the_clip_rule_has_its_words(c, says):
    assert says in XG.clip_words(c)


@pytest.mark.parametrize("on,word", [("0", "robot_twohand"), ("1", "the robot itself")])
def test_a_thing_that_fell_onto_the_robot(monkeypatch, on, word):
    """run3, slots 1 to 9: 232 lines "lies .. on robot_twohand"; the model took it for the bench."""
    from rua.skills import _now

    monkeypatch.setenv("HOST2_TRUE_WORDS", on)
    assert _now._called("robot_twohand") == word and _now._called("L6/Room/x") == "the bench or a shelf"


def test_a_wall_leaves_the_simulator_by_the_name_of_its_furniture(monkeypatch):
    """run3: "20 mm inside the bench or another fixed part of the room" at the fridge, 221 calls; the shape's short name stays what things are compared by."""
    import json

    from rua.bodies._twohand import worldcontact as WC
    from rua.host2.step_session import thing

    wall, bench = "/World/envs/env_0/StaticCarcass_Articulations_Storage_fridge_4c/base_link/carcass/collision_3/geo", "/World/envs/env_0/L6Room_l6_room/L6/Colliders/cav_drawn_W1"
    inst = "/World/envs/env_0/L6Room_l6_room/L6/Instruments/binder_kbf115_02/Geometry/base_link"
    monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    assert type(WC.short_name(wall)) is str and thing(WC.short_name(wall)) == "the bench or another fixed part of the room"
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    n = WC.short_name(wall)
    assert n == "collision_3/geo" and {n: 1}["collision_3/geo"] == 1                                     # compared as before
    out = {"goal_inside": {"part": "left_thumb", "thing": n, "depth_mm": 20}, "in_the_way": [n, WC.short_name(bench)], "status": "stopped", "t": (1.5, None)}
    s = json.loads(json.dumps(WC.said(out)))
    assert s["goal_inside"]["thing"] == "fridge_4c" == thing(s["goal_inside"]["thing"]) and thing(WC.said(WC.short_name(inst))) == "binder_kbf115_02"
    assert thing(s["in_the_way"][1]) == "the bench or another fixed part of the room" and out["goal_inside"]["thing"] == "collision_3/geo"


@pytest.mark.parametrize("ypr,words", [((-18, -1, 121), None), ((-28, 1, -43), None), ((27, 2, 39), None), ((0, 0, 90), None), ((-20, 18, 0), None)])
def test_the_words_the_state_has_for_a_hand_keep_its_turn(monkeypatch, ypr, words):
    """lab 1 k 14: "palm left-up" told and named, the hand went from ypr [-18, -1, 121] to [0, 0, 135] and the pipette was gone; 81 of 632 starts of run3."""
    from rua.host2 import hand_words as HW

    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    q = HW.quat(HW.rot_ypr(*ypr))
    f, p = (x.split()[1] for x in HW.facing(q).split(", "))
    turned_round = "-".join(reversed(p.split("-")))
    for a in (dict(fingers=f, palm=p), dict(fingers=f), dict(palm=p), dict(fingers=f, palm=turned_round), dict(fingers=f.upper(), palm=p)):
        k = HW.held_turn(a, q)
        assert k is not None and k[2] is False and k[0] == list(q), a
    other = {"left": "right", "right": "left"}.get(p.split("-")[0], "left")
    assert HW.as_it_is(dict(fingers=f, palm=other if other not in f else "up"), q) is None
    monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    assert HW.as_it_is(dict(fingers="forward", palm="down"), HW.quat(HW.rot_ypr(-20, 18, 0))) is not None                    # as before with the switch off


def test_a_reading_near_the_place_says_measured_and_asked_in_one_form(monkeypatch):
    from rua.skills import _now as N

    monkeypatch.setenv("HOST2_TRUE_WORDS", "1"), monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")
    d = lambda side, up: dict(kind="place", name="vial", hand="right", at=[0.5, 0.1, 1.0], tilt=0.0, up_mm=3.0, place=dict(name="rack:A1", at=[0.5, 0.1, 1.0], side_mm=side, up_mm=up, tol_mm=[24.0, 25.0]))      # noqa: E731
    assert "that is 24.3 mm (asked" not in N._t_place(d(24.3, -2.0)) and "that is 24.3 mm sideways (asked: at most 24) and 2 mm (asked: at most 25) below its place rack:A1" in N._t_place(d(24.3, -2.0))
    assert "that is 24 mm sideways (asked: at most 24) and" in N._t_place(d(23.8, 0.0))
    assert "asked" not in N._t_place(d(500.0, 3.0))                                     # far away: the facts say what the place allows
    monkeypatch.setenv("HOST2_TRUE_WORDS", "0")
    assert "asked" not in N._t_place(d(24.3, -2.0))


def test_a_thing_set_down_is_not_told_as_lost():
    from rua.host2 import step_session as SS

    o = dict(control="move", status="reached", left_hand={"right": "crucible_2"})
    say = lambda out: SS.say({"control": "move", "hand": "right", "xyz": [0.6, 0.4, 1.0]}, out)      # noqa: E731
    assert "the right hand no longer holds crucible 2, which it held when this call began" in say(o) or "the right hand no longer holds crucible_2, which it held when this call began" in say(o)
    s = say(dict(o, left_on={"crucible_2": "on mt_xpr204e:pan"}))
    assert "stands on mt_xpr204e:pan now, the right hand, which this call did not open, carries nothing of it" in s and "no longer holds" not in s


def test_the_xrd_stage_has_one_limit_for_the_lean(monkeypatch):
    """"leans more than the 15 deg its place allows" beside the clip's own 3 deg."""
    from rua.host2 import first_text as FT
    from rua.skills import _now as N

    monkeypatch.setenv("HOST2_TRUE_WORDS", "1"), monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")
    p = dict(name="xrd:sample", at=[0.6, -0.3, 1.3], side_mm=9.5, up_mm=1.0, tol_mm=[40.0, 25.0], lean_max=3.0, clip="it does not sit in the clip there: it is 19.0 deg off the clip's plane (3 at most)")
    s = N._t_place(dict(kind="place", name="plate", hand=None, on="on xrd:sample", at=[0.6, -0.3, 1.3], tilt=19.0, up_mm=3.0, place=p))
    assert "19.0 deg off the clip's plane (3 at most)" in s and "leans more" not in s and "asked" not in s
    m = FT.PLACE.match("- The place xrd:sample: plate's base centre belongs at [0.638, -0.295, 1.325], as the stage's clip takes it (its rule below).")
    assert m and "as the stage's clip takes it (its rule below)" in m.groups()
    assert FT.PLACE.match("- The place a:b: x's base centre belongs at [0.638, -0.295, 1.325], within 40 mm sideways and 25 mm in height, tilted less than 15 deg.")


def test_a_cap_in_the_grip_is_on_what_is_right_under_it_only(monkeypatch):
    """an earlier version's trip slot84 k 9 after turn 1 (and 8 readings of run3): a cap that leaned on its bottle's rim, 90 mm over the bench, "still on the bench or a shelf"."""
    from types import SimpleNamespace as NS

    from rua.skills import _now as NW
    from rua.skills.uncap import judge as J
    v = {"right": {"opening_m": 0.022, "holding": None}}
    s = NS(ad=NS(observe=lambda bs: {"hands": v}), bs=None, inner=None)
    asked = []

    def on(words, air, mouth):
        monkeypatch.setattr(NW, "_on", lambda s_, n, w: (words, air))
        monkeypatch.setattr(J, "cap_on_mouth", mouth)
        return NW._laid(s, "bottle_100ml_1_cap", "right", 58.0)["on"]

    assert on("on the bench or a shelf", 0.4, None) == "on the bench or a shelf"                       # it is there: said as before, the mouth is not asked
    assert on("on the bench or a shelf", 80.0, lambda i, n: asked.append(n) or True) == "on the mouth" and asked == ["bottle_100ml_1"]
    assert on("on the bench or a shelf", 80.0, lambda i, n: False) == "" and on("on the bench or a shelf", 80.0, lambda i, n: None) == ""
    assert on("on the bench or a shelf", 80.0, lambda i, n: 1 / 0) == ""
    v["right"]["holding"] = "bottle_100ml_1_cap"
    assert on("on the bench or a shelf", 80.0, lambda i, n: True) == ""                                # the hand carries it
