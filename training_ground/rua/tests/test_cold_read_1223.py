"""HOST2_COLD_READ=1 (rua/skills/_cold.py): places of the first message at odds with another line of it, found by the cold reading of an earlier version."""
from types import SimpleNamespace as NS

import numpy as np

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _cold as CR
from rua.skills import _facts as F
from rua.skills import _levels as LV
from rua.skills import _near_ways as NW
from rua.skills import _top_ways as TW
from rua.tests.test_doors6_1223 import ses  # noqa: F401
from rua.tests.test_near_ways_1223 import near
from rua.tests.test_top_ways_turned_1223 import vial  # noqa: F401


def test_the_gap_beside_it_is_told_once_and_why_the_heights_are_lower(monkeypatch):
    by = [("-y", 18.0, "x")]
    monkeypatch.setenv(CR.ENV, "0")
    old, _ = near(monkeypatch, lambda h, a, k, z: h == "right" and a == (0, 15, 0) and k == "pinch", by)
    monkeypatch.setenv(CR.ENV, "1")
    s, _ = near(monkeypatch, lambda h, a, k, z: h == "right" and a == (0, 15, 0) and k == "pinch", by)
    assert "18 mm" in old and "18 mm" not in s and "up to 4 mm inside a thing counts as clear here, not above: some heights are lower than those" in s
    assert s.split("the middle of std_zn, ")[1] == old.split("the middle of std_zn, ")[1]                    # what is told of the hands is the same


def test_directions_with_one_thing_at_one_distance_are_one_entry(monkeypatch):
    rack = [(n, (0.0, "rack")) for n in ("+x", "+x+y", "+y", "-x+y", "-x", "-x-y", "-y", "+x-y")]
    some = [("+x", None), ("+y", (12.0, "vial_2")), ("-x+y", (12.0, "vial_2")), ("-y", (40.0, "b"))]
    monkeypatch.setenv(CR.ENV, "1")
    assert F._say(rack, 0.4) == "all round 0 mm (rack)"
    assert F._say(some, 0.4) == "+y, -x+y 12 mm (vial_2), -y 40 mm (b); the other directions more than 400 mm"
    monkeypatch.setenv(CR.ENV, "0")
    assert F._say(some, 0.4) == "+y 12 mm (vial_2), -x+y 12 mm (vial_2), -y 40 mm (b); the other directions more than 400 mm"


def test_at_a_cap_only_turns_in_which_the_digits_meet_its_side(monkeypatch, vial):  # noqa: F811
    s, d = vial
    s.step = {"verb_class": "uncap"}
    monkeypatch.setenv(TW.ENV, "3")
    monkeypatch.setattr(LV, "_scene", lambda *a: {"lo": 0, "hi": 1})
    told = {"w": [(LV._words_of("pitch 15"), [("nip", 1.349, 1.352)])]}
    monkeypatch.setattr(LV, "ways", lambda c, k: (told["w"], []))
    monkeypatch.setenv(CR.ENV, "0")
    old = TW.line(s, "v", d)
    assert "nip at z 1.346" in old and "meets the cap" not in old
    monkeypatch.setenv(CR.ENV, "1")
    t = TW.line(s, "v", d)
    turned = t.split("Turned about the vertical")[1]
    assert "a hand whose digits press on the cap's side stands clear lower" in turned and "pitch_deg 0" not in turned and "nip at z 1.349" in turned        # not under the height at which the digits meet it
    told["w"] = []                                                                                            # they meet it in no way: no way is named
    t = TW.line(s, "v", d)
    assert "no hand whose digits press on the cap's side stands clear either" in t and "yaw_deg" not in t
    s.step = {"verb_class": "pick"}
    assert TW.line(s, "v", d).replace("the 12 mm of its cap", "the 12 mm") == old


def test_the_heights_over_the_bench_are_not_told_far_over_it(monkeypatch):
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "at", lambda s, p: p)
    line = "b with its cap and the hand's shapes: .. before the hand itself touches the surface it stands on (z 0.900)"
    monkeypatch.setattr(F, "low_line", lambda *a: line)
    d = lambda h: {"base": np.array([0, 0, 0.9]), "cap": {"lo": np.array([0, 0, 0.9 + h]), "on": True}}         # noqa: E731
    monkeypatch.setenv(CR.ENV, "1")
    assert CR.at_cap(None, "b", d(0.16)) is None and CR.at_cap(None, "b", d(0.025)) == line
    monkeypatch.setattr(F, "low_line", lambda *a: line.replace("the surface it stands on", "what stands round it"))
    assert CR.at_cap(None, "b", d(0.16))
    monkeypatch.setenv(CR.ENV, "0")
    monkeypatch.setattr(F, "low_line", lambda *a: line)
    assert CR.at_cap(None, "b", d(0.16)) == line


def test_wider_says_how_much(monkeypatch):
    monkeypatch.setenv(CR.ENV, "1")
    assert CR.wider() == "open 3 mm or more wider than its"
    monkeypatch.setenv(CR.ENV, "0")
    assert CR.wider() == "open wider than its"


def test_the_small_words(monkeypatch):
    from rua.host2 import cap_true as CT
    k = {"wide": 0.046, "lo": 0.9, "hi": 0.917, "on": False}
    rows = [("w", [("pinch", 0.928, 0.935)])]
    monkeypatch.setenv(CR.ENV, "0")
    assert "clear of what is under it" in LV.line_text("the loose cap", k, rows, []) and "container while a hand grips it: clockwise" in CT.words()
    monkeypatch.setenv(CR.ENV, "1")
    assert "at most 6 mm lower than what it lies on" in LV.line_text("the loose cap", k, rows, [])
    assert "clear of what is under it" in LV.line_text("the cap", dict(k, on=True), rows, [])
    assert "against the container: clockwise" in CT.words()
    monkeypatch.setattr(F, "holder", lambda *a: None)
    d = {"n": "b", "cap": {"axis": np.array([0, 0, 1.0]), "on": False}}
    monkeypatch.delenv("HOST2_CAP_UP_SAID", raising=False)
    assert F._cap_where(NS(), d) == " It lies free. Its top is up."
    monkeypatch.setenv(CR.ENV, "0")
    assert F._cap_where(NS(), d) == " It lies free."


def test_the_rooms_short_name_and_the_keys_two_directions(monkeypatch):
    from rua.host2 import first_text as FT
    from rua.skills.press import facts as PF
    ls = [f"- x: +y 20 mm ({FT.ROOM}), -y 30 mm ({FT.ROOM})", f"- on its left {FT.ROOM} from y 0.1 on"]
    monkeypatch.setenv(CR.ENV, "0")
    assert FT._named(ls)[0].endswith("-y 30 mm (the room)")
    monkeypatch.setenv(CR.ENV, "1")
    assert FT._named(ls) == [f"- x: +y 20 mm ({FT.ROOM}), -y 30 mm (bench or wall)", "- on its left bench or wall from y 0.1 on"]
    f = {"c": [0, 0, 0], "n": [1.0, 0, 0], "u": [0, 1.0, 0], "v": [0, 0, 1.0], "hu": 0.008, "hv": 0.00565}
    monkeypatch.setattr(PF, "_frames", lambda s, c, n=None: (c, c) if n is None else (c, c, n, n))
    text = "\n".join(PF_lines(PF, monkeypatch, f))
    assert "Its face is 16.0 mm along y x 11.3 mm along z; " in text
    monkeypatch.setenv(CR.ENV, "0")
    assert "Its face is 16.0 x 11.3 mm; " in "\n".join(PF_lines(PF, monkeypatch, f))


def PF_lines(PF, monkeypatch, f):
    from rua.host2.vision import names as N
    monkeypatch.setattr(N, "key_faces", lambda sess, iid: {"START": f})
    return PF.key_place_lines(None, "gc", ["START"])


def test_at_a_pick_only_turns_in_which_thumb_and_finger_press_on_its_side(monkeypatch):
    from rua.skills import _band as GB
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    s = NS(step={"verb_class": "pick"})
    d = {"n": "t", "base": [0.5, 0.2, 0.90], "top": [0.5, 0.2, 1.00], "r": 0.0125, "h": 0.1, "cap": None, "held": None, "tilt": 0.0}
    monkeypatch.setenv(CR.ENV, "1")
    monkeypatch.setenv(GB.ENV, "0")
    assert CR.windows(s, d) is None and CR.who(None) == ""                                       # without the highest heights in the line nothing is asked
    monkeypatch.setenv(GB.ENV, "1")
    w = CR.windows(s, d)
    assert CR.who(w) == " whose digits press on its side"
    for (way, shape), (_a, hi) in w.items():
        if shape in GB.SHAPES:
            u = GB.high(C, shape, dict((x, C.up_in_hand(p, r)) for x, p, r in C.WAYS)[way], 25.0, 100.0)
            assert abs(hi - (1.0 - 1e-3 * u)) < 1e-9 and CR.meets(w, way, shape, hi - 0.002) and not CR.meets(w, way, shape, hi + 0.002)
    assert not CR.meets(w, "palm down", "power", 0.95) and CR.meets(w, "palm sideways", "power", 0.99)       # power too, which the line of the highest heights does not tell
    s.step["verb_class"] = "place"
    assert CR.windows(s, d) is None


def test_what_both_hands_have_alike_is_said_once(monkeypatch):
    a, b, c = ["yaw_deg 0, pitch_deg 0, roll_deg 0", ["pinch at z 0.412"]], ["yaw_deg 0, pitch_deg 90, roll_deg 0", ["power at z 0.453"]], ["yaw_deg 30, pitch_deg 0, roll_deg 0", ["pinch at z 0.439"]]
    assert CR.by_hand({"left": [a, b], "right": [a, b]}) == "Either hand: yaw_deg 0, pitch_deg 0, roll_deg 0: pinch at z 0.412; yaw_deg 0, pitch_deg 90, roll_deg 0: power at z 0.453"
    assert CR.by_hand({"left": [a, c], "right": [a]}) == "Either hand: yaw_deg 0, pitch_deg 0, roll_deg 0: pinch at z 0.412. Left hand also: yaw_deg 30, pitch_deg 0, roll_deg 0: pinch at z 0.439"
    assert CR.by_hand({"left": [a], "right": []}).endswith(". Right hand: at none (fingers forward, or 30, 60, 90 deg to either side)")
    monkeypatch.setenv(CR.ENV, "1")
    s, _ = near(monkeypatch, lambda h, a_, k, z: a_ == (0, 15, 0) and k == "pinch", [("-y", 18.0, "x")])
    assert "stands clear at: Either hand: yaw_deg 0, pitch_deg 15, roll_deg 0: pinch at z 1.0" in s and "Left hand" not in s


def test_places_with_the_same_reach_are_one_entry(monkeypatch):
    both = {"left": ["a", "b"], "right": ["a"]}
    monkeypatch.setattr(F, "at", lambda s, p: p)
    monkeypatch.setattr(F, "said_ways", lambda w: " or ".join(w))
    monkeypatch.setattr(F, "reach_ways", lambda s, p: (both if p != [3] else {"left": [], "right": ["a"]}, 0.9))
    rows = [("A", [1]), ("B", [2]), ("C", [3]), ("D", [4])]
    monkeypatch.setenv(CR.ENV, "0")
    old = F.reach_rows(None, rows)
    assert old.endswith("to A [1]: left hand (a or b), right hand (a) | B [2]: left hand (a or b), right hand (a) | C [3]: right hand (a) | D [4]: left hand (a or b), right hand (a).")
    monkeypatch.setenv(CR.ENV, "1")
    assert F.reach_rows(None, rows).endswith("to A [1]; B [2]; D [4]: left hand (a or b), right hand (a) | C [3]: right hand (a).")


def test_the_ends_of_the_digits_are_told_for_the_turns_that_are_named(monkeypatch):
    k = {"wide": 0.046, "lo": 0.9, "hi": 0.917, "on": False}
    rows, low = [(LV._words_of("pitch 15"), [("power", 0.945, 0.947), ("pinch", 0.928, 0.935)]), (LV._words_of("pitch 25"), [("pinch", 0.928, 0.933)])], {"power": 66, "pinch": 45}
    T = C.low_table()
    assert CR.end_under(C, "power", 15.0, 0.0) == T["power"]["pitch 15"] and CR.end_under(C, "pinch", 0.0, 0.0) == T["pinch"]["palm down"]      # the body's own reckoning
    monkeypatch.setenv(CR.ENV, "1")
    s = LV.line_text("the loose cap", k, rows, [], low=low, C=C)
    assert f"palm down with pitch_deg 15: power {T['power']['pitch 15']}, pinch {T['pinch']['pitch 15']}; " in s and "with pitch_deg 25: pinch 35." in s and "66 mm" not in s
    assert "66 mm (power, open)" in LV.line_text("the loose cap", k, [], [], low=low, C=C)                    # no turn is named: as before
    monkeypatch.setenv(CR.ENV, "0")
    assert "66 mm (power, open)" in LV.line_text("the loose cap", k, rows, [], low=low, C=C)


def test_what_a_hand_closes_on_and_the_tools_name(monkeypatch):
    from rua.host2 import manual as M
    t = {"r": 0.015, "cap": {"on": True, "r": 0.017}}
    between = "- Between the robot and it (..): from x 0.28 the floor, from x 0.66 z 0.908 (holder), from x 0.69 z 0.908 (holder), from x 0.70 z 0.950 (holder)."
    monkeypatch.setenv(CR.ENV, "0")
    assert CR.across(t, 34.0) == "the 34 mm" and CR.one_height(between) == between and M.agent_facts("- 5 mm (tool_pipette200_bench/tip_16_ngon)").endswith("/tip_16_ngon)")
    monkeypatch.setenv(CR.ENV, "1")
    assert CR.across(t, 34.0) == "the 34 mm of its cap" and CR.across(dict(t, cap=None), 30.0) == "its 30 mm"
    assert CR.one_height(between) == "- Between the robot and it (..): from x 0.28 the floor, from x 0.66 z 0.908 (holder), from x 0.70 z 0.950 (holder)."
    assert CR.one_height("- a hinged part, now at -0 deg (its range -0 mm to 110 deg), -10 deg, [-0 mm]") == "- a hinged part, now at 0 deg (its range 0 mm to 110 deg), -10 deg, [0 mm]"
    head = "- Between the robot and it (..): from x 0.28 the floor, "
    assert CR.one_height(head + "from x 0.66 z 0.908, from x 0.69 z 0.908 (holder ..), from x 0.8 z 0.95 (b).") == head + "from x 0.66 z 0.908 (holder ..), from x 0.8 z 0.95 (b)."
    for same in ("from x 0.36 z 0.956, from x 0.38 z 0.915, from x 0.44 z 0.946 (hood).", "from x 0.36 z 0.956 (a), from x 0.38 z 0.956 (b).", "from x 0.36 z 0.95, from x 0.38 z 0.956 (b)."):
        assert CR.one_height(head + same) == head + same
    assert CR.one_height("- The way in: on its left x from y 0.1 on (at x 0.50 to 0.50)") == "- The way in: on its left x from y 0.1 on (at x 0.50)"
    assert M.agent_facts("- 5 mm (tool_pipette200_bench/tip_16_ngon)") == "- 5 mm (tool_pipette200_bench)"


def test_whose_the_boxes_round_a_wheel_are(monkeypatch):
    from rua.host2 import manual as M
    cells, names = {(0, 0): 1.2, (0, 1): 1.3, (5, 5): 1.1}, {(0, 0): "a/base_link", (0, 1): "Prop_gauge_2/x", (5, 5): "c/base_link"}
    monkeypatch.setenv(CR.ENV, "0")
    assert CR.whose_box((0, 0, 0, 1, 1.3), cells, names) == ""
    monkeypatch.setenv(CR.ENV, "1")
    assert CR.whose_box((0, 0, 0, 1, 1.3), cells, names) == " (gauge_2)" and CR.whose_box((5, 5, 5, 5, 1.1), cells, names) == " (c)"
    assert M.agent_facts("- one meets Dressing/notebook_planner_03") == "- one meets notebook_planner_03"
    assert M.agent_facts("- +y 68 mm (reflux_tube_1/phys1214cav), -y 1 mm") == "- +y 68 mm (reflux_tube_1), -y 1 mm"


def test_a_shut_roof_over_a_vessel_is_told_with_the_tool_that_would_go_through_it(monkeypatch):
    import numpy as np
    from rua.isaac import clearance as CL, observe as OB
    from rua.skills import _facts as F
    pipette = NS(spec={"parts": {"shaft": ("cyl", (0, 0, 0.2275), (0.010, 0.105)), "handle": ("box", (0, 0, 0.3375), (0.030, 0.026, 0.115))}})
    spatula = NS(spec={"parts": {"rod": ("box", (-0.043, 0.0, 0.0015), (0.146, 0.003, 0.003)), "blade": ("box", (0.0525, 0.0, 0.0003), (0.045, 0.005, 0.0006))}, "spoon_m": (-0.1205, 0.0, 0.0)})
    assert abs(CR.tool_top(pipette, 0.323) - 0.395) < 1e-9 and abs(CR.tool_top(spatula, 0.151) - 0.1955) < 1e-9 and CR.tool_top(NS(spec=None), 0.3) == 0.3
    sess = NS(inner=NS(scene=NS(containers={"vial": "Prop_vial", "far": "Prop_far"})))
    seen = []
    monkeypatch.setattr(OB, "env_origin", lambda inner: [10.0, 0.0, 0.0])
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(CL, "_skip", lambda inner, names: ["/w/" + n for n in names])

    def rays(o, d, length):
        seen.append((tuple(np.round(o, 3)), tuple(d), round(length, 4)))
        return [(0.004, "/w/tool_p", "/w/tool_p/x")] + ([(0.01, "/w/Prop_vial_cap", "/w/Prop_vial_cap/c"), (0.136, "/World/envs/env_0/mt_xpr204e/door_top", "/World/envs/env_0/mt_xpr204e/door_top/c1")] if o[0] < 10.55 else [])
    monkeypatch.setattr(CL, "_rays", rays)
    over = [("vial", np.array([0.5, 0.0, 0.947])), ("vial", np.array([0.5, 0.0, 0.947])), ("far", np.array([0.6, 0.0, 0.9]))]
    monkeypatch.setenv(CR.ENV, "0")
    assert CR.roofs(sess, "tool_p", pipette, 0.323, over) == (set(), None) and not seen
    monkeypatch.setenv(CR.ENV, "1")
    who, line = CR.roofs(sess, "tool_p", pipette, 0.323, over)
    assert who == {"vial"} and len(seen) == 2 and seen[0] == ((10.5, 0.0, 0.947), (0.0, 0.0, 1.0), 0.395)
    assert line.endswith(" is over vial now, at z 1.083: tool_p upright with its end 10 mm above the rim goes up to z 1.342, through that.") and line.startswith("door_top of mt_xpr204e is over"), line


def test_a_scrape_says_at_which_station_a_far_vessel_stands(monkeypatch):
    from rua.skills import _tool_words as TW
    from rua.skills.scrape import facts as SF
    monkeypatch.setattr(TW, "far_of", lambda s, p: {"m": 5.2, "at": "pads_fume_hood"} if p[0] < -1 else None)
    monkeypatch.setattr(TW.FU, "words", lambda f: "")
    tu = NS(name="tool_spatula", tool_now=lambda: ([0.8, 0.0, 1.0], None, None, None))
    places = [{"cid": "buchner_1", "c": [0.6, 0.0, 1.1]}, {"cid": "erlenmeyer", "c": [-4.9, 1.7, 1.0]}, {"cid": "erlenmeyer", "c": [-4.9, 1.7, 1.0]}]
    monkeypatch.setenv(CR.ENV, "0")
    assert SF._far_line(None, tu, places, None) is None
    monkeypatch.setenv(CR.ENV, "1")
    assert SF._far_line(None, tu, places, None) == "erlenmeyer is 5.2 m from the robot, at the station pads_fume_hood: a move goes no farther than 1.5 m from where the robot stands."
    assert SF._far_line(None, tu, places[:1], None) is None


def test_free_space_is_told_from_the_wall_itself():
    assert CR.from_the_wall([("+x", (16.0, "a")), ("-x", None), ("+y", (0.0, "b"))], (136.0, "roof"), 2.0) == ([("+x", (18.0, "a")), ("-x", None), ("+y", (0.0, "b"))], (138.0, "roof"))
    assert CR.from_the_wall([], None, 2.0) == ([], None)


# the vent handle of parr_4591 in the rehearsal of next_g4 (k 85, 98, 103): no way touches, so "(tried: ..)" stands at the end of the last way
_VENT = ("- With its grip point at the middle of its grip a hand touches nothing else there when it is turned so: fingers forward, palm left (left or right hand): pinch open 40 to 75 mm (value -0.37 to 0.19)"
         " or power open 60 mm (value -0.32); fingers forward, palm right (left or right hand): pinch open 40 to 126 mm (value -0.37 to 1.00) or power open 60 to 177 mm (value -0.32 to 1.00); fingers down, palm"
         " forward (left or right hand): pinch open 40 to 126 mm (value -0.37 to 1.00) or power open 60 to 90 mm (value -0.32 to 0.02) (tried: pinch open 40 to 126 mm, power open 60 to 177 mm).")


def test_the_openings_tried_are_no_opening_of_the_last_way(monkeypatch):
    from rua.host2 import first_text as FT
    monkeypatch.delenv("HOST2_START_OPENING", raising=False)
    hands = {h: {"opening_mm": 176.7, "shape": "open"} for h in ("left", "right")}
    monkeypatch.setenv("HOST2_COLD_READ", "0")
    assert "stands clear only with fingers forward, palm right; fingers down, palm forward." in "".join(FT._clear([_VENT], hands))          # what was told
    monkeypatch.setenv("HOST2_COLD_READ", "1")
    got = "".join(FT._clear([_VENT], hands))
    assert "(177 mm) a hand stands clear only with fingers forward, palm right. Tried: pinch open 40 to 126 mm, power open 60 to 177 mm." in got
    assert "shape power at value -0.32 to 0.02 (60 to 90 mm open). As open as" in got and "(tried" not in got


def test_a_swirl_over_its_tilt_limit_is_told_as_passed(monkeypatch):
    from rua.skills import _now as N
    d = {"kind": "swirl", "name": "b", "rounds": 0.0, "rounds_asked": 2.0, "span_mm": 207.0, "span_asked_mm": 10.0, "max_tilt": 179.0, "tilt_limit": 20.0, "hand": "right", "held": True, "tilt": 19.0, "up_mm": 10.0}
    monkeypatch.setenv("HOST2_COLD_READ", "1")
    assert "largest tilt 179 deg (limit 20, passed: the largest tilt of the step counts, it cannot be made good); " in N._t_swirl(d)
    assert "passed" not in N._t_swirl(dict(d, max_tilt=7.2)) and "passed" not in N._t_swirl(dict(d, max_tilt=19.99))
    monkeypatch.setenv("HOST2_COLD_READ", "0")
    assert "(limit 20); " in N._t_swirl(d)


_HANDLE = """- The vent_handle of parr_4591: a hinged part, now at 0 deg (its range 0 deg to 90 deg). Asked: 90 deg (tolerance 3 deg): it has to turn 90 deg, right-handed about the axis [-1.0, 0.0, 0.0] through the hinge point [0.467, -0.234, 1.302].
- Its grip: a box of 40 x 10 x 10 mm centred at [0.467, -0.234, 1.302], its long side along [0.0, -1.0, 0.0]; it faces [-1.0, 0.0, 0.0].
- At the asked opening the grip is at [0.467, -0.234, 1.302].
- The leaf: 40 mm along [0.0, -1.0, 0.0], 10 mm along [1.0, 0.0, 0.0], centred at [0.467, -0.234, 1.302] now.
- From where the robot stands its grip is 0.19 m ahead of the chassis front, 0.23 m to the right: within reach of both hands.
- From where the robot stands its grip at the asked opening is 0.19 m ahead of the chassis front, 0.23 m to the right: within reach of both hands.
- Toward the asked value the end of the grip at [0.467, -0.254, 1.302] starts to move along [0.0, 0.0, 1.0] and arrives moving along [0.0, 1.0, 0.0]. Its other end goes the opposite way.
- The leaf's outer side looks along [1.0, 0.0, 0.0] now, its inner side the other way. Now on its inner side: the left hand, the right hand and the robot's body.
- On its way there the leaf does not meet the robot's body where it stands now. Nor does it meet the arms and hands where they are now.""".split("\n")


def test_a_handle_about_its_own_middle_is_no_door():
    from rua.host2 import first_text as FT
    got = "\n".join(FT._own_middle(_HANDLE))
    assert "leaf" not in got.lower() and "outer side" not in got and got.count("0.19 m ahead") == 1
    assert "- It turns about its own middle: the grip's middle stays at [0.467, -0.234, 1.302], its two ends go round it." in got
    assert "On its way there the handle does not meet the robot's body" in got and "Its other end goes the opposite way." in got


def test_a_door_keeps_every_line():
    from rua.host2 import first_text as FT
    door = [x.replace("- At the asked opening the grip is at [0.467, -0.234, 1.302].", "- At the asked opening the grip is at [0.300, -0.100, 1.302]; it stands 400 mm from the hinge line.") for x in _HANDLE]
    assert FT._own_middle(door) == door



def test_a_height_without_a_name_says_whose_it_is(monkeypatch):
    from rua.host2 import first_text as FT
    l = "- Between the robot and the place (along y 0.04; heights of what lies there up to its top): from x 0.28 the floor, from x 0.33 z 0.900 (a fixed part of the room), from x 0.39 z 0.927 (mt_x), from x 0.55 z 0.954 (mt_x)."
    monkeypatch.setenv("HOST2_COLD_READ", "0")
    a = FT._once(l)
    monkeypatch.setenv("HOST2_COLD_READ", "1")
    assert "from x 0.39 z 0.927, from x 0.55 z 0.954 (mt_x)" in a and FT._once(l) == a.replace("up to its top)", "up to its top; a name in brackets also for the unnamed heights before it)")
    assert FT._once(l.replace(", from x 0.55 z 0.954 (mt_x)", "")) == l.replace(", from x 0.55 z 0.954 (mt_x)", "")
