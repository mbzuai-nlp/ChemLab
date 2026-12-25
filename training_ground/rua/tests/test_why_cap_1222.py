"""12-22: the cap verbs' hand stage (rua/skills/uncap/reward.py cap_hand), the [target] line's vector from a hand's grip to the cap
(rua/skills/_now.py), and the calls the driver reads without doubt (rua/host2/step_session.py).  No simulator."""
import importlib

import numpy as np
import pytest

from rua.skills import _now as NW
from rua.skills import _reward as RW
from rua.tests.test_rl_reward_1222 import BOTTLE, Inner, boxes, run  # noqa: F401 - boxes: its scene of boxes

CAP = [0.5, 0.0, 1.0]                      # the middle of the cap's base; its middle is 13.5 mm higher
WIDE = [0.029, 0.029, 0.0135]              # a 58 mm cap, 27 mm tall
MID = [0.5, 0.0, 1.0135]


def hand(p, opening, gripped=None, ends=True, holding=None):
    """A hand with its mouth at p, two digits across it along y (ends=False: a body that does not say where they are)."""
    p, half = np.asarray(p, float), 0.5 * opening
    return RW.Hand("claw", p, gripped=gripped, holding=holding, opening=opening, mouth=p, pairs=[(p + [0.0, half, 0.0], p - [0.0, half, 0.0])] if ends else ())


def world(half=WIDE):
    return Inner({"bottle": BOTTLE[1], "bottle_cap": [list(CAP), list(half), 0.0]})


def uncap(h, mem, tw=0.0, on=True, touches=(), half=WIDE, **k):
    r = dict({"success": False, "cap_on": on, "cap_body": "bottle_cap", "cap_xyz": list(CAP), "cap_twist_deg": tw, "container_tilt_deg": 0.0,
              "thread_model": {"unscrew_deg": 450.0}}, **k)
    return run("uncap", world(half), [h], r, mem, touches, container="bottle")


def begun(half=WIDE, ends=True):
    mem = {}
    p0 = uncap(hand([0.1, 0.4, 1.1], 0.177, ends=ends), mem, half=half)["phi"]
    assert 0.0 < p0 < 0.03
    return mem


@pytest.mark.parametrize("ends", [True, False])
def test_every_step_to_the_grip_pays_there_between_closing_gripped(ends):
    mem = begun(ends=ends)
    far = uncap(hand([0.3, 0.2, 1.05], 0.177, ends=ends), mem)["phi"]
    v = [uncap(hand(MID, w, ends=ends), mem)["phi"] for w in (0.177, 0.126, 0.10, 0.08, 0.058)]
    g = uncap(hand(MID, 0.058, gripped="bottle_cap", ends=ends), mem)["phi"]
    assert far < v[0] and all(a < b for a, b in zip(v, v[1:])) and abs(v[0] - 0.152) < 1e-9 and abs(v[-1] - 0.20) < 1e-9 and v[-1] < g == 0.35


def test_the_last_centimetres_are_worth_as_much_as_the_way():
    mem = begun()
    at = lambda d: uncap(hand([0.5, 0.0, 1.0135 + d], 0.177), mem)["phi"]  # noqa: E731
    assert at(0.12) - at(0.4) < 1.2 * (at(0.05) - at(0.12))


def test_a_finger_against_the_cap_is_worth_no_more_than_being_there():
    mem = begun()
    one = [{"hand": "claw", "item": "bottle_cap", "n": 20.0, "at": [0.471, 0.0, 1.01]}]
    away = hand([0.40, 0.0, 1.0135], 0.177)
    a, b = uncap(away, mem, touches=one), uncap(away, mem)
    assert a["phi"] == b["phi"] < 0.12 and a["terms"]["touch_n"] == 20.0


@pytest.mark.parametrize("at, wide", [(MID, 0.027), ([0.5, 0.12, 1.0135], 0.058), ([0.5, 0.0, 1.09], 0.058), ([0.42, 0.0, 1.0135], 0.058)])
def test_closed_on_nothing_or_beside_it_is_not_round_it(at, wide):
    mem = begun()
    o = uncap(hand(at, wide), mem)
    assert o["terms"]["closed_round"] == o["terms"]["between"] == 0.0 and o["phi"] <= 0.12


def test_a_small_cap_wants_a_small_opening():
    small = [0.006, 0.006, 0.0035]
    mem = begun(small)
    at = [0.5, 0.0, 1.0035]
    f = lambda p, w: uncap(hand(p, w), mem, half=small)["terms"]["closed_round"]  # noqa: E731
    assert f(at, 0.046) < f(at, 0.022) < f(at, 0.013) and f(at, 0.013) > 0.95 and f(at, 0.006) == 0.0 and f([0.53, 0.0, 1.0035], 0.013) == 0.0


def test_the_stages_after_the_grip_are_as_before_and_letting_go_keeps_the_turn():
    mem = begun()
    far = hand([0.1, 0.4, 1.1], 0.177)
    grip = hand(MID, 0.058, gripped="bottle_cap")
    v = [uncap(grip, mem, tw=t)["phi"] for t in (0.0, 45.0, 225.0, 449.0)]
    assert v == sorted(v) and v[0] == 0.35 and abs(v[1] - 0.39) < 1e-9 and v[-1] < 0.75
    assert abs(uncap(far, mem, tw=225.0)["phi"] - v[2]) < 1e-9                                   # the hand open, on its way to a new grip
    assert uncap(far, mem, tw=451.0, on=False, cap_in_hand=False)["phi"] == 0.9
    assert uncap(grip, mem, tw=45.0, container_tilt_deg=80.0)["phi"] < 0.2                       # the container knocked over


def test_recap_closing_round_the_loose_cap_then_the_way_to_the_mouth(monkeypatch):
    m = importlib.import_module("rua.skills.recap.reward")
    seat = [0.5, 0.0, 1.1]
    monkeypatch.setattr(m, "seat", lambda inner, n: (seat, type("P", (), {"cfg": type("C", (), {"screw_rad": 7.854, "thread_start_m": 0.005})()})()))
    mem = {}

    def f(p, w, cap=(0.5, 0.1, 0.9), grip=False):
        inner = Inner({"bottle": BOTTLE[1], "bottle_cap": [list(cap), list(WIDE), 0.0]})
        r = {"success": False, "cap_on": False, "cap_body": "bottle_cap", "cap_xyz": list(cap), "cap_twist_deg": 0.0, "container_tilt_deg": 0.0}
        return run("recap", inner, [hand(p, w, gripped="bottle_cap" if grip else None)], r, mem, container="bottle")["phi"]
    mid = [0.5, 0.1, 0.9135]
    v = [f([0.1, 0.4, 1.1], 0.177), f(mid, 0.177), f(mid, 0.1), f(mid, 0.058), f(mid, 0.058, grip=True), f([0.5, 0.05, 1.0], 0.058, (0.5, 0.05, 0.99), True)]
    assert all(a < b for a, b in zip(v, v[1:])) and abs(v[4] - 0.26) < 1e-9


# ------------------------------------------------------------------------------------------------ what the model is told after a turn
def test_the_target_line_says_where_the_cap_is_from_where_a_hand_holds():
    d = {"name": "jar", "on": True, "turned": 0.0, "asked": 450.0, "closing": False, "at": [0.518, 0.155, 1.036], "hand": None,
         "of": {"name": "jar", "at": [0.518, 0.155, 0.945], "tilt": 0.0, "up_mm": 0.0, "side_mm": 0.0, "hand": None, "held": False, "how": "up", "on": "at pad:P4", "gap_mm": 0.0},
         "hands": [{"hand": "left", "grip": [0.421, 0.19, 1.052], "to": [0.097, -0.035, -0.016], "on": [["thumb 2", 12.4]]}]}
    s = NW._t_cap(d)
    assert "; from the left hand's grip point the cap's centre is [+0.097, -0.035, -0.016] (97 mm ahead, 35 mm right, 16 mm lower), pressed on by its thumb 2 (12 N); the container: " in s
    assert "grip point" not in NW._t_cap(dict(d, hand="left")) and "grip point" not in NW._t_cap({k: v for k, v in d.items() if k != "hands"})


def test_hands_from_near_first_far_left_out(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.skills import _facts as F
    monkeypatch.setattr(F, "at", lambda sess, p: [float(x) for x in p])
    pts = {"a": [1.5, 0.2, 1.0], "b": [1.5, 0.05, 1.0], "c": [2.5, 0.0, 1.0]}
    sess = NS(bs=None, ad=NS(hands=lambda bs: tuple(pts), grasp_w=lambda bs, h: pts[h]), _o0=lambda: [1.0, 0.0, 0.0])
    monkeypatch.setattr(RW, "touches_of", lambda s: lambda: [{"hand": "b", "item": "x_cap", "n": 3.0, "link": "left_hand_index_1_link"}, {"hand": "b", "item": "y", "n": 9.0, "link": "l"}])
    r = NW.hands_from(sess, [0.5, 0.0, 1.0], "x_cap")
    assert [d["hand"] for d in r] == ["b", "a"] and r[0]["on"] == [["index 1", 3.0]] and r[1]["on"] == [] and [round(x, 3) for x in r[0]["to"]] == [0.0, -0.05, 0.0]
    assert NW.hands_from(NS(), [0, 0, 0]) == []


# ------------------------------------------------------------------------------------------------ calls that leave no doubt
def test_hand_without_a_shape_takes_the_one_it_has():
    from rua.host2 import step_session as SS
    st = {"hands": {"left": {"shape": "pinch"}, "right": {"shape": "custom"}}}
    assert SS.hand_call(("left", -1), {}, st) == (("left",), {"value": -1, "shape": "pinch"})
    assert SS.hand_call(("right",), {"value": -1}, st) == (("right",), {"value": -1, "shape": "power"})
    assert SS.hand_call((), {"hand": "left", "value": 0.5}, st)[1]["shape"] == "pinch"
    for a in (("left", "open"), ("left", "nip", -1), ("left",)):
        assert SS.hand_call(a, {}, st) == (a, {})
    assert SS.hand_call(("left", "nip"), {}, st) == (("left", "nip"), {"value": -1})                 # a closing shape without a value closes


def test_move_both_from_one_dict_and_base_by_short_names():
    from rua.host2 import step_session as SS
    L, R = {"xyz": [0.4, 0.1, 1.0], "yaw_deg": 0}, {"xyz": [0.4, -0.1, 1.0]}
    want = ((), {"left": L, "right": R, "speed_m_s": 0.1})
    assert SS.unpack_poses("move_both", ({"left": L, "right": R},), {"speed_m_s": 0.1}) == want
    assert SS.unpack_poses("move_both", ({"left": L}, {"right": R}), {"speed_m_s": 0.1}) == want
    assert SS.unpack_poses("move_both", (L, R), {}) == ((L, R), {}) and SS.unpack_poses("move_both", (), {"left": [0.4, 0.1, 1.0]})[1] == {"left": {"xyz": [0.4, 0.1, 1.0]}}
    st = {"base": {"station": "a", "u_m": 0.1, "v_m": 0.06}}
    assert SS.base_call((), {"u": 0.3}, st)[1] == {"u_m": 0.3, "v_m": 0.06, "station": "a"}


def test_a_number_out_of_range_says_what_it_stands_for():
    from rua.bodies._twohand import contract as C
    with pytest.raises(C.ContractError, match=r"\[0.02, 1\], got -0.3: it is where the robot stands"):
        C._num("v_m", -0.3, 0.02, 1.0)
    with pytest.raises(C.ContractError, match=r"got 200$"):
        C._num("turn_deg", 200, -155, 155)


def test_a_move_that_is_plainly_another_control():
    from rua.bodies._twohand import contract as TC
    from rua.host2 import hand_words as HW
    f = lambda *a, **k: HW.loose("move", a, k, TC.FIELDS["move"] | set(HW.FACING), [])  # noqa: E731
    assert f("base", u_m=0.4, v_m=0.1) == ("base", (), {"u_m": 0.4, "v_m": 0.1}) and f(u_m=0.4)[0] == "base"
    assert f("left", shape="pinch", value=-1) == ("hand", ("left",), {"shape": "pinch", "value": -1})
    L, R = {"xyz": [0.4, 0.1, 1.0]}, {"xyz": [0.4, -0.1, 1.0]}
    assert f("both", {"left": L, "right": R})[:2] == ("move_both", ({"left": L, "right": R},)) and f("both", [L, R])[:2] == ("move_both", (L, R))
    assert f("left", [0.4, 0.1, 1.0], yaw_deg=0)[0] == "move" and f(hand="left", xyz=[0.4, 0.1, 1.0])[0] == "move"


def test_things_met_have_the_names_of_the_facts():
    from rua.host2 import step_session as SS
    assert SS.thing("pad_analysis_pad_P3") == "analysis_pad:P3" and SS.thing("pad_agilent_gc8890b_vial/c0") == "agilent_gc8890b:vial"
    assert SS.thing("bottle_100ml_1_cap") == "bottle_100ml_1_cap" and SS.thing("tool_stand_storage/base") == "tool_stand_storage"
    assert all(SS.thing(n) == "the bench or another fixed part of the room" for n in ("Geometry/Cylinder_4", "Dressing/x", "L6Room/Colliders/cav_3"))


@pytest.mark.parametrize("on, deg, calls", [(True, 450.0, 124), (False, 360.0, 108), (True, 90.0, 76)])
def test_the_robot_calls_grow_with_the_turn_the_thread_asks_for(monkeypatch, on, deg, calls):
    import math
    from types import SimpleNamespace as NS

    from rua.isaac import checks as CH
    from rua.skills.uncap import scene as SC
    pr = NS(on=[on], twist=[0.0], held=[False], opened=[0], closed=[0], cfg=NS(unscrew_rad=math.radians(deg), screw_rad=math.radians(deg)))
    inner = NS(env_index=0, P=lambda k: pr if k.endswith("/ScrewCap") else NS(_suspend_start=False), where=lambda n: ("pad:P1", ""))
    monkeypatch.setattr(CH, "scene_name", lambda i, c: c)
    monkeypatch.setattr(CH, "snapshot", lambda i, skip=(): {})
    sess = NS(inner=inner, max_prims=60, wall_s=900.0, _clamp_auto=lambda *a: None)
    SC._begin("uncap" if on else "recap", sess, {}, "v", "v", None, ("v",))
    assert sess.max_prims == calls and sess.wall_s > 900.0


def test_a_shape_without_a_value_closes_on_a_thing_and_opens_on_nothing():
    from rua.host2 import step_session as SS
    st = lambda **v: {"hands": {"left": dict({"shape": "open", "holding": None}, **v)}}  # noqa: E731
    f = lambda s, *a, **k: SS.hand_call(a, k, s)[1].get("value")  # noqa: E731
    assert f(st(at_grip="jar_cap"), "left", "pinch") == -1.0 and f(st(at_grip=None), "left", "pinch") == 1.0
    assert f(st(at_grip=None, holding="jar"), "left", shape="pinch") == -1.0 and f(st(), "left", "pinch") == -1.0      # a host that does not say: as before
    assert f(st(at_grip=None), "left", "pinch", value=-1) == -1 and f(st(at_grip=None), "left", "open") is None
    assert SS.in_hand({"holding": None, "at_grip": "jar_cap"}) == "holding nothing, at its grip point: jar_cap" and SS.in_hand({"holding": "jar", "at_grip": "jar"}) == "holding jar"


def test_directions_by_place_and_a_shape_in_their_place():
    from rua.bodies._twohand import contract as TC
    from rua.host2 import hand_words as HW

    def f(*a, **k):
        notes = []
        c, a, k = HW.loose("move", a, k, TC.FIELDS["move"] | set(HW.FACING), notes)
        return c, a, k, notes
    x = [0.5, 0.0, 1.0]
    assert f("left", x, "down", pitch_deg=90)[1:3] == (("left", x), {"fingers": "down", "pitch_deg": 90})
    assert f("left", x, "down", "left")[2] == {"fingers": "down", "palm": "left"} and f("left", x, 90, 0)[1:3] == (("left", x, 90, 0), {})
    c, a, k, notes = f("left", x, fingers="pinch", palm="down", pitch_deg=90)
    assert k == {"palm": "down", "pitch_deg": 90} and "'pinch' left out" in notes[0]
    assert f("left", x, "pinch", "down")[2] == {"palm": "down"}


def test_code_written_as_a_tool_call_is_read():
    from rua.host2 import sandbox as SB
    t = "```\n\n<tool_call>\n<function=computer_use>\n<parameter=action>\nexecute_code\n</parameter>\n<parameter=code>\nimport math\nr = locate('cap of a')\nprint(r)\n</parameter>\n</function>\n</tool_call>"
    assert SB.extract_code(t) == "import math\nr = locate('cap of a')\nprint(r)"
    assert SB.extract_code("<parameter=code>\n```python\ndone()\n```\n</parameter>") == "done()" and SB.extract_code("a\n```python\ntuck()\n```") == "tuck()"


def test_a_cap_grip_the_thread_rule_does_not_count_says_what_was_measured(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.host2 import step_session as SS
    from rua.skills.uncap.scene import grip_why
    ch = NS(p=[0.50, 0.03, 1.00], _g=[0.50, 0.00, 1.01], _in=(None, None, [0.0, 0.0, 1.0], None))
    pr = NS(held=[False], cfg=NS(grasp_radius_m=0.019, grasp_radial_m=0.025), _ee=NS(data=NS(ch=ch)))
    g, rows = [None], []
    sess = NS(inner=NS(P=lambda n: pr, env_index=0), bs=None, ad=NS(gripped=lambda bs, h: g[0]))
    monkeypatch.setattr(RW, "touches_of", lambda s: lambda: rows)
    on = lambda *ls: rows.__setitem__(slice(None), [{"hand": "left", "item": "jar_cap", "link": f"left_hand_{x}_link", "n": n} for x, n in ls])  # noqa: E731
    assert grip_why(sess, "jar") == "nothing of a hand presses on it"
    on(("thumb_2", 24.0)); assert grip_why(sess, "jar") == "the left hand's thumb (24 N) presses on it"                                      # noqa: E702
    on(("thumb_2", 20.0), ("thumb_1", 4.0), ("index_1", 15.0))
    g[0] = "jar"
    w = grip_why(sess, "jar")
    assert w == "the left hand's thumb (24 N) and index (15 N) press on it, and jar itself hangs in the same hand with nothing else carrying it: cap and container are one thing in that hand"
    g[0] = "jar_cap"
    assert "the grip point is 10 mm along and 30 mm across the cap's axis" in grip_why(sess, "jar") and grip_why(sess, "jar").endswith("begins within 19 and 25 mm")
    pr.held = [True]
    assert grip_why(sess, "jar") == ""
    a = {"control": "hand", "hand": "left", "shape": "power", "value": -1}
    line = SS.say(a, {"control": "hand", "status": "contact", "cap_count_deg": 0.0, "cap_needed_deg": 450.0, "cap_gripped": False, "cap_grip_why": w})
    assert f"cap turned 0 of 450 deg (not gripped: {w})" in line


def test_the_top_of_what_was_met_is_not_the_thing_that_hangs_above_it(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    from rua.skills import _facts as F
    monkeypatch.setattr(OB, "T_world_base", lambda i: np.eye(4)); monkeypatch.setattr(OB, "env_origin", lambda i: np.zeros(3)); monkeypatch.setattr(CL, "_skip", lambda i, n: [])     # noqa: E702
    boxes = []                                                          # (x0, x1, z0, z1): solid, as PhysX answers for one: the entry, or 0 from inside

    def rays(o, d, length):
        return sorted((max(0.0, float(o[2]) - z1), n, n) for n, (x0, x1, z0, z1) in enumerate_names(boxes) if x0 <= o[0] <= x1 and z0 <= o[2] and float(o[2]) - z1 <= length)

    enumerate_names = lambda bs: [(f"b{i}", b) for i, b in enumerate(bs)]                        # noqa: E731
    monkeypatch.setattr(CL, "_rays", rays)
    sess = NS(inner=None, bs=None, ad=NS(holding=lambda b, h: None, gripped=lambda b, h: None, hands=lambda b: ()))
    boxes[:] = [(0.424, 0.564, 0.90, 0.945), (0.40, 0.44, 1.40, 1.90)]                         # the pad on the hood's bench, the raised sash over its front edge
    assert F.contact_top(sess, [0.429, -0.267, 0.945]) is None                                   # was "goes on more than 0.45 m up from there"
    boxes[:] = [(0.404, 0.90, 0.80, 1.26)]                                                       # an instrument's front face: its top
    assert F.contact_top(sess, [0.404, -0.142, 1.122]) == 1.26
    boxes[:] = [(0.404, 0.90, 0.80, 1.90)]
    assert F.contact_top(sess, [0.404, -0.142, 1.122]) == pytest.approx(1.622, abs=1e-3)         # higher than the look goes


def test_a_cap_off_its_mouth_says_which_way_its_seat_is():
    d = {"name": "jar", "on": False, "turned": 0.0, "asked": 450.0, "closing": True, "at": [0.471, 0.256, 1.046], "hand": "left", "seat_mm": 48.1, "to_seat": [0.047, -0.001, -0.010], "tilt": 12.3,
         "of": {"name": "jar", "at": [0.518, 0.255, 0.945], "tilt": 0.0, "up_mm": 0.0, "side_mm": 0.0, "hand": None, "held": False, "how": "up", "on": "at pad:P4", "gap_mm": 0.0}}
    s = NW._t_cap(d)
    assert "off, in the left hand, tilted 12 deg, 48 mm from its seat on the mouth, which is [+0.047, -0.001, -0.010] from where it is (47 mm ahead, 10 mm lower); centred at [0.471, 0.256, 1.046]" in s
    assert NW._t_cap({k: v for k, v in d.items() if k not in ("to_seat", "tilt")}).startswith("cap of jar: off, in the left hand, 48 mm from its seat on the mouth; centred at")


def test_done_before_anything_has_been_read_does_not_end_the_step():
    """12-22: 19 of the 20 steps of run1 that ended in their first turn failed, and 2 of 14 tries of the 27B: done() was written to end the block."""
    from rua.tests import test_why_pipette_1222 as TP
    look = TP.code("print(state()['base'])", "done()")
    s, host = TP.session([TP.code("r = move('left', [0.5, 0.1, 1.2], fingers='down', palm='back')", "done()"), look.replace("done()", "tuck()"), TP.code("done()")])
    s.run()
    assert s.done_called and s.calls == 3 and [a["control"] for a in host.acts][:2] == ["move", "tuck"]
    assert "done(): left out: it ends the whole step, not the block, and no outcome of a robot call has been read yet in this step; 11 more turn(s) are left" in TP.fed(s)
    s, host = TP.session([look] * 3 + [TP.code("tuck()"), look])                                                                        # nothing done with the robot yet: goes on
    s.run()
    assert s.calls == 5 and s.done_called


def test_a_hand_closed_to_its_end_on_a_thin_thing_is_not_empty():
    from rua.host2 import step_session as SS
    a, o = {"control": "hand", "hand": "left", "shape": "nip", "value": -1}, {"control": "hand", "status": "reached", "measured_opening_m": 0.002, "fingers_stopped": {"thumb": False}}
    assert "closed to its end, nothing between its fingers" in SS.say(a, dict(o, hands={"left": {"holding": None, "gripped": None}}))
    s = SS.say(a, dict(o, hands={"left": {"holding": None, "gripped": "vial_cap"}}))
    assert "nothing between" not in s and "closed to its end; opening 2 mm; its fingers grip vial_cap, which something else still carries" in s


@pytest.mark.parametrize("contact", [False, True])
def test_a_cap_wrapped_against_the_palm_is_gripped_where_it_is(monkeypatch, contact):
    """HOST2_CAP_GRIP=contact: the pads' middle lies 57 mm beside a cap that thumb, finger and palm press on; the rule's position is the cap's place in the hand from the closing on."""
    import math

    from rua.host2 import session as SES
    S = {"n": 0, "a": 0.0, "up": 0.0, "shut": False, "F": {"palm": [37.0, 0, 0], "thumb": [-20.0, 13.0, 2.0], "index": [-10.0, -10.0, 1.0], "middle": [0, 0, 0]}}
    axis, pads = np.array([0.5, 0.2, 1.0]), np.array([0.057, 0.0, 0.004])                       # the hand turns about the cap's axis; its pads' middle is 57 mm beside it
    rz = lambda a: np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])                                # noqa: E731
    at = lambda: axis + [0.0, 0.0, S["up"]] + rz(S["a"]) @ pads                                  # noqa: E731

    class Ad:
        physics_dt = 0.01
        hands = lambda self, bs: ["right"]                                                       # noqa: E731
        grasp_w = lambda self, bs, h: at()                                                       # noqa: E731
        grasp_pose_w = lambda self, bs, h: (at(), rz(S["a"]), None)                              # noqa: E731
        gripped = lambda self, bs, h: "cap" if S["shut"] else None                               # noqa: E731
        part_forces_w = lambda self, bs, h, name: S["F"]                                         # noqa: E731

        def turn_angle(self, bs, h, k, R_last):
            D = rz(S["a"]) @ R_last.T
            return math.atan2(D[1, 0], D[0, 0])
    monkeypatch.setattr(SES.CapHand, "AT_CONTACT", contact); monkeypatch.setattr(SES.CapHand, "HAND_MEMO", False)       # noqa: E702
    ch = SES.CapHand(Ad(), object(), "cap", 0.0, lambda: (axis + [0.0, 0.0, S["up"]], np.eye(3)), lambda: (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])), lambda: S["n"], 0.01)

    def step(**kw):
        S.update(kw, n=S["n"] + 1)
        return ch.update()
    step(); step(shut=True)                                                                      # noqa: E702
    off = lambda: float(np.linalg.norm(ch.p - axis - [0.0, 0.0, S["up"]]))                       # noqa: E731
    assert ch.closed and np.linalg.norm(ch.v) < 1e-9 and (off() < 1e-9 if contact else off() > 0.05)
    step(a=0.2); step(a=0.4)                                                                     # noqa: E702
    assert (off() < 1e-9) == contact and abs(ch.turn_rad - 0.4) < 1e-9 and (np.linalg.norm(ch.v) < 1e-9) == contact        # turning about the axis: the grip point stays on it
    step(up=0.01)
    assert (off() < 1e-9) == contact and abs(ch.v[2] - 1.0) < 1e-6
    step(shut=False)
    assert not ch.closed and off() > 0.05                                                        # open again: the pads' middle, as before
    if contact:                                                                                  # digits on one side of the cap, or on its top, do not turn it; a grip that has begun keeps to 60 deg
        d = lambda deg, n=10.0: [n * math.cos(math.radians(deg)), n * math.sin(math.radians(deg)), 0.0]                                    # noqa: E731
        assert not step(shut=True, F={"palm": [0, 0, 0], "thumb": d(0), "index": d(50)}).closed and off() > 0.05
        assert not step(F={"palm": [0, 0, 0], "thumb": [0.1, 0.0, -20.0], "index": [-0.1, 0.0, -20.0]}).closed
        assert step(F={"thumb": d(0), "index": d(95)}).closed and step(F={"thumb": d(0), "index": d(70)}).closed and not step(F={"thumb": d(0), "index": d(50)}).closed
        assert not step(F={"thumb": d(0), "index": d(70)}).closed


def test_a_body_that_does_not_feel_its_parts_keeps_the_window(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.host2 import bodies as B
    from rua.host2 import session as SES
    from rua.skills import _facts as F
    assert F.feels_parts(NS(ad=B.get("unitree_g1d_dex3"))) and F.feels_parts(NS(ad=B.get("unitree_h2plus"))) and not F.feels_parts(NS(ad=B.HandBody.__new__(B.HandBody)))
    f = {"thumb": np.array([1.0, 0, 0]), "index": np.array([-1.0, 0.1, 0.5]), "palm": np.zeros(3)}
    assert SES.opposed_deg(f, [0, 0, 1.0]) > 170 and SES.opposed_deg({"thumb": f["thumb"]}, [0, 0, 1]) is None and SES.opposed_deg(None, [0, 0, 1]) is None


def test_two_digits_on_the_top_of_a_cap_are_no_grip():
    """friction on the top is no press from the side, however wide the two frictions point apart."""
    from rua.host2.session import opposed_deg
    k = [0.0, 0.0, 1.0]
    assert opposed_deg({"thumb": [0, -7.5, -15.0], "index": [0, 7.5, -15.0]}, k) is None and opposed_deg({"thumb": [0, -0.5, -1.0], "index": [0, 0.5, -1.0]}, k) is None
    assert opposed_deg({"thumb": [0, -10.3, 0.0], "index": [0, 7.5, -15.0]}, k) is None                                                                     # one on the rim, one on the top
    a = np.radians(94.7)
    assert abs(opposed_deg({"thumb": [10.28, 0, 0.0], "middle": [11.82 * np.cos(a), 11.82 * np.sin(a), 0.16], "index": [0.41, 0, -29.4]}, k) - 94.7) < 0.1        # the honest rim pair stays
    assert opposed_deg({"palm": [37.0, 0, 3.0], "thumb": [-20.0, 13.0, 2.0], "index": [-10.0, -10.0, 1.0]}, k) > 140                                       # wrapped against the palm too


def test_a_grip_from_one_side_says_how_far_apart_its_parts_press(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.skills.uncap.scene import grip_why
    monkeypatch.setattr(RW, "touches_of", lambda s: lambda: [{"hand": "left", "item": "jar_cap", "link": f"left_hand_{x}_link", "n": n} for x, n in (("thumb_2", 9.0), ("index_1", 8.0))])
    ch = NS(p=[0.5, 0.03, 1.0], _g=[0.5, 0.0, 1.0], _in=(None, None, [0.0, 0.0, 1.0], None), AT_CONTACT=True)
    pr = NS(held=[False], cfg=NS(grasp_radius_m=0.019, grasp_radial_m=0.025), _ee=NS(data=NS(ch=ch)))
    sess = NS(inner=NS(P=lambda n: pr, env_index=0), bs=None, ad=NS(gripped=lambda bs, h: "jar_cap", part_forces_w=lambda bs, h, n: {"thumb": [9.0, 0, 0], "index": [6.0, 6.0, 0]}))
    w = grip_why(sess, "jar")
    assert w == "the left hand's thumb (9 N) and index (8 N) press on it; round its axis they press from directions at most 45 deg apart (90 or more is a grip)"
    sess.ad.part_forces_w = lambda bs, h, n: {"thumb": [9.0, 0, 0], "index": [-6.0, 1.0, 0]}                                                  # by now it is one: the lab's rule has not run since
    assert grip_why(sess, "jar") is None


def _closing_hand(monkeypatch, blocks, at_touch=True, shape="power", pressed=()):
    """Session._run_fingers on a fake left hand: a digit meets its thing at a share of its way to the shape's end (blocks: {digit: (share, thing)}) and is stopped there."""
    from types import SimpleNamespace as NS

    from rua.bodies.unitree_g1d_dex3 import session as SS
    S = SS.S
    names = [f"left_hand_{n}_joint" for n in S.FINGER_ORDER]; J = {n: i for i, n in enumerate(names)}                                          # noqa: E702
    a = np.array([S.shape_joint_q("left", shape, 0.0)[n] for n in names]); goal = S.shape_joint_q("left", shape, 1.0); b = np.array([goal[n] for n in names])      # noqa: E702
    rows = {f: [J[f"left_hand_{x}_joint"] for x in js] for f, js in S.FINGERS.items()}
    f = NS(J=J, tgt=a.copy(), q=a.copy(), qd=np.zeros(7), dt=1 / 120.0, lo=np.full(7, -3.0), hi=np.full(7, 3.0), shape={}, push={k: 0.0 for k in rows},
           AT_TOUCH=at_touch, _both_sides=SS.Session._both_sides)

    def step(n=1):
        for _ in range(n):
            f.q = f.tgt.copy()
            for k, (share, _thing) in blocks.items():
                lim = a[rows[k]] + share * (b - a)[rows[k]]
                over = np.abs(f.tgt[rows[k]] - a[rows[k]]) - np.abs(lim - a[rows[k]])
                if float(over.max()) > 0:
                    f.q[rows[k]] = lim; f.push[k] = max(f.push[k], float(over.max()))                                                                     # noqa: E702
    f._step = step
    on = lambda: {k: t for k, (_s, t) in blocks.items() if f.push[k] > 0 or k in pressed}                                                                    # noqa: E731
    f._digits_on = lambda side: on()
    f.finger_force = lambda side: {k: 5.0 if k in on() else 0.0 for k in rows}
    f.opening = lambda side: 0.05
    f.gripped = f.holding = lambda side: None
    f._outcome = lambda control, status, steps, **k: dict(k, status=status, steps=steps)
    o = SS.Session._run_fingers(f, "hand", "left", goal, close_to_stop=True, shape=shape)
    return o, f, {k: float(np.max(np.abs(f.tgt[r] - f.q[r]))) for k, r in rows.items()}, S


def test_a_closing_hand_waits_where_a_digit_touches_and_tightens_when_both_sides_do(monkeypatch):
    way = {"thumb": (0.3, "jar_cap"), "index": (0.45, "jar_cap"), "middle": (0.42, "jar")}
    o, f, lead, S = _closing_hand(monkeypatch, way, at_touch=False)
    assert f.push["thumb"] > 0.9                                                                 # as before: the thumb pushes with the joint error of the whole way left
    o, f, lead, S = _closing_hand(monkeypatch, way)
    assert o["status"] == "stopped" and o["reason"] == "contact" and all(o["fingers_stopped"].values())
    assert max(f.push.values()) < S.GRIP_LEAD_RAD + 0.03 and all(abs(v - S.GRIP_LEAD_RAD) < 0.02 for k, v in lead.items())            # nothing pushed before; then the grip of today


def test_a_digit_alone_on_a_thing_rests_and_a_carried_thing_stays_held(monkeypatch):
    o, f, lead, S = _closing_hand(monkeypatch, {"thumb": (0.3, "jar")})
    assert o["status"] == "stopped" and o["fingers_stopped"] == {"thumb": True, "index": False, "middle": False} and f.push["thumb"] < 0.03 and lead["thumb"] < 0.03
    o, f, lead, S = _closing_hand(monkeypatch, {"thumb": (0.3, "jar"), "index": (0.45, "rack")})   # the two digits on two things: no grip, no force
    assert max(f.push.values()) < 0.03
    from rua.bodies.unitree_g1d_dex3.session import Session
    assert Session._both_sides("power", {"thumb": "jar", "middle": "jar_cap"}) == "jar_cap" and Session._both_sides("power", {"thumb": "jar", "index": "vial"}) is None
    assert Session._both_sides("power", {"index": "jar", "middle": "jar"}) is None
    o, f, lead, S = _closing_hand(monkeypatch, {"thumb": (0.5, "vial"), "index": (0.5, "vial")}, shape="tip")       # one rule for all shapes: the middle finger has no way to go in tip
    assert all(o["fingers_stopped"][k] for k in ("thumb", "index")) and not o["fingers_stopped"]["middle"] and abs(lead["thumb"] - S.GRIP_LEAD_OF["tip"]) < 0.02 and o["steps"] < 60


def test_a_low_cap_between_the_two_fingers_is_told(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.host2.manual import OTHER_BODY_WORDS, body_neutral
    from rua.skills import _facts as F
    monkeypatch.setattr(F, "closing", lambda s: NS(FINGER_GAP_M=0.031))
    s = F.two_fingers_line(None, 0.027)
    assert "31 mm of free space" in s and "27 mm tall" in s and "2 mm to each, so neither finger is on it there" in s and body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []
    assert "11 mm to each" in F.two_fingers_line(None, 0.009) and F.two_fingers_line(None, 0.04) is None
    monkeypatch.setattr(F, "closing", lambda s: None)
    assert F.two_fingers_line(None, 0.027) is None


def test_where_the_digits_end_below_the_grip_point_is_told(monkeypatch):
    from rua.bodies.unitree_g1d_dex3 import closing as CL
    from rua.host2.manual import OTHER_BODY_WORDS, body_neutral
    from rua.skills import _facts as F
    monkeypatch.setattr(F, "closing", lambda s: CL)
    th, fi = CL.ends_below("pinch", 58)
    assert 30 < th < 42 and 8 < fi < 20 and CL.ends_below("power", 58)[0] > th
    s = F.digit_ends_line(None, 0.027, 0.058)
    assert f"power 45 mm" in s and f"pinch {th} mm" in s and "14 mm below its middle" in s and body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []
    v = F.digit_ends_line(None, 0.0065, 0.011)
    assert "tip" in v and "nip" in v and "pinch" not in v and "power" not in v                    # a vial's cap goes between the two fingers of pinch and power


def test_state_by_hand_and_a_thing_in_the_gap_between_the_two_fingers():
    from rua.host2 import step_session as SST
    st = SST.State(hands={"right": {"xyz": [1, 2, 3]}}, station="x")
    assert st["right"]["xyz"] == [1, 2, 3] and st["station"] == "x"
    with pytest.raises(KeyError):
        st["nose"]
    act = {"control": "hand", "hand": "right", "shape": "pinch", "value": -1}
    out = {"control": "hand", "status": "reached", "fingers_stopped": {"thumb": False, "index": False, "middle": False}, "measured_opening_m": 0.027}
    a = SST.say(act, dict(out, hands={"right": {}}))
    b = SST.say(act, dict(out, hands={"right": {}}, in_gap={"thing": "vial_2ml_4_cap", "gap_mm": 31}))
    assert "nothing between its fingers" in a and "vial_2ml_4_cap was at the point where it closes, narrower than the 31 mm between its two fingers" in b and "nothing between" not in b


def test_the_target_line_does_not_call_an_uncounted_hold_a_grip():
    from rua.skills import _now as N
    d = {"name": "b", "on": True, "turned": 0.0, "asked": 450.0, "closing": False, "at": [0.7, -0.2, 1.0], "hand": "right", "of": {"stands": True},
         "hands": [{"hand": "right", "grip": [0.7, -0.2, 1.0], "to": [-0.011, 0.008, 0.001], "on": [("thumb 2", 11.0)]}]}
    a, b = N._t_cap(dict(d)), N._t_cap(dict(d, uncounted=True))
    assert "in the right hand's grip" in a and "pressed on by" not in a and "the container goes where that hand goes" in a and "the container goes where that hand goes" in b
    off = N._t_cap(dict(d, on=False, seat_mm=0.0, tilt=0.0))
    assert "in the right hand" in off and "goes where that hand goes" not in off
    assert "in the right hand, but not gripped as the thread counts it" in b and "right hand's grip point the cap's centre is" in b and "thumb 2 (11 N)" in b


def test_a_turn_with_the_cap_in_the_grip_says_which_way_the_thread_went():
    from rua.host2 import step_session as SST
    out = {"control": "turn", "status": "stopped", "reason": "joint_limit", "turned_deg": -22.7, "part_deg": -24, "cap_count_deg": 0.1, "cap_needed_deg": 450.0, "cap_gripped": True, "hands": {"right": {}}}
    act = {"control": "turn", "hand": "right", "axis": [0, 0, 1], "angle_deg": -200}
    assert "seen from above clockwise, the way the thread closes" in SST.say(act, dict(out))
    assert "counter-clockwise, the way the thread opens" in SST.say(dict(act, axis=[0, 0, -1]), dict(out)) and "the way the thread opens" in SST.say(act, dict(out, turned_deg=30.0))
    assert "the way the thread" not in SST.say(act, dict(out, cap_gripped=False)) and "the way the thread" not in SST.say(dict(act, axis=[0, 1, 0]), dict(out)) and "the way the thread" not in SST.say(act, dict(out, turned_deg=1.0))


def test_a_turn_that_ends_at_the_joints_says_it_was_asked_in_one_grip():
    from rua.host2 import step_session as SST
    act = {"control": "turn", "hand": "right", "axis": [0, 0, 1], "angle_deg": 200}
    out = {"control": "turn", "status": "stopped", "reason": "joint_limit", "turned_deg": 22.7, "part_deg": 24, "hands": {"right": {}}}
    ref = {"control": "turn", "status": "refused", "reason": "IK_UNREACHABLE", "message": "the right arm's joints allow 4 deg of that turn from this pose, not 200 deg", "reachable_deg": 4.0, "hands": {"right": {}}}
    assert "in one grip (regrip was False)" in SST.say(act, dict(out)) and "in one grip: regrip was False" in SST.say(act, dict(ref))
    assert "regrip was False" not in SST.say(dict(act, regrip=True), dict(out)) and "regrip was False" not in SST.say(dict(act, regrip=True), dict(ref))


def test_code_in_tags_inside_the_fence_is_the_same_code():
    from rua.host2.sandbox import extract_code
    q = "`" * 3
    for t in ("code", "block"):
        assert extract_code(f"I look first.\n{q}\n<{t}>\nr = locate('vial')\nprint(r)\n</{t}>\n{q}") == "r = locate('vial')\nprint(r)"
        assert extract_code(f"{q}python\n<{t}>\nx = 1 < 2\n{q}") == "x = 1 < 2"
    assert extract_code(f"{q}python\nif a <b> c:\n    pass\n{q}") == "if a <b> c:\n    pass"
