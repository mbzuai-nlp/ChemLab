"""12-22: the feedback's [target] line - after every turn, where the thing the verb works on stands now - for every class, from the
judges' read-outs and the recorded reward terms (rua/skills/_now.py), its place in the session (rua/host2/step_session.py), and the name of
the pictures' geometry file (rua/host2/vision/route.py: geometry_key).  No simulator."""
import json
import math
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.skills import _facts as F
from rua.skills import _now
from rua.skills import _reward as RW

CLASSES = ("base", "connect", "disconnect", "door", "knob", "part", "pick", "pipette", "place", "pour", "press", "recap", "regulator", "scrape", "swirl", "uncap", "valve")
BANNED = re.compile(r"\bphi\b|\breward|\bstage\b|success|\bprogress|\bscore|\bfail|\bshould\b|\bmust\b|\btry\b|\bneed", re.I)
JAR = "duran_1l_a"


def thing(p, held=None, tilt=0.0, where=(0.9, "bench_1:pad_2"), cap=None):
    """What F.item gives of a container."""
    return dict(n=JAR, p=list(p), base=list(p), axis=[0, 0, 1], top=0.2, tilt=tilt, held=held, where=where, cap=cap)


class World:
    """The host's side as _now.measure asks it: the action frame stands 1 m to the left of the world's."""

    def __init__(self, monkeypatch, cls, item=None, ctx=None, gesture=None, plan=None, holder=None, how="up", tooluse=None):
        self.item, self.holder = item, holder
        self.sess = NS(step={"verb_class": cls, "gesture": gesture or {}, "plan": plan or {}}, reward_mem={}, tooluse=tooluse, ctx=dict({"container": JAR}, **(ctx or {})),
                       inner=NS(env=NS(scene={"valvehead_he_1": None}), scene=NS(target=lambda to, cid: NS(key="tray:slot_3", rest_w=[1.6, 0.1, 0.9])), pose=lambda n: ([0, 0, 0], [0, 0, 0, 1])))
        monkeypatch.setattr(F, "at", lambda sess, p: [round(float(p[0]) - 1.0, 3), round(float(p[1]), 3), round(float(p[2]), 3)])
        monkeypatch.setattr(F, "item", lambda sess, cid: self.item)
        monkeypatch.setattr(F, "hand_of", lambda sess, d: d["held"])
        monkeypatch.setattr(F, "holder", lambda sess, n: self.holder)
        monkeypatch.setattr(RW, "standing", lambda inner, n: how)

    def line(self, r, **terms):
        now = _now.measure(self.sess, r, terms)
        now = json.loads(json.dumps(now))                     # as it comes over the wire
        s = SS.target_line(now)
        assert not s or (s.startswith("[target] ") and "\n" not in s and not BANNED.search(s)), s
        return s[9:]


# ------------------------------------------------------------------------------------------------ one line per class
def test_every_class_has_a_line():
    assert {("joint" if c in _now.JOINT else "turn" if c in _now.TURN else "tool" if c in ("pipette", "scrape") else c) for c in CLASSES} == set(_now._MEASURE) == set(_now._TEXT)


@pytest.mark.parametrize("cls", ["door", "part", "knob"])
def test_joint_says_the_value_the_instrument_reports(cls, monkeypatch):
    geo = {"type": "revolute", "grip": None, "edge": [1], "at": lambda v: [1.5, 0.2 * v, 1.0]}
    monkeypatch.setattr(F, "part_geometry", lambda sess, iid, j, unit=None: geo)
    w = World(monkeypatch, cls, gesture={"joint": "oven_door_joint", "unit": "agilent_gc8890b"})
    r = {"instrument": "agilent_gc8890b", "joint": "oven_door_joint", "goal": 0.0, "tol": 0.0523599}
    # smoke1, slot 47, verb 306: turn 9 -> 10
    a = w.line(dict(r, value=1.9199), hand_m=0.0, value=1.9199, goal=0.0)
    b = w.line(dict(r, value=1.7802), hand_m=0.0, value=1.7802, goal=0.0)
    assert a == "oven_door of agilent_gc8890b: now at 110 deg (asked 0 deg, tolerance 3 deg); its edge away from the hinge centred at [0.500, 0.384, 1.000]"
    assert b == "oven_door of agilent_gc8890b: now at 102 deg (asked 0 deg, tolerance 3 deg); its edge away from the hinge centred at [0.500, 0.356, 1.000]"
    geo.update(type="prismatic", grip=[1])
    w.sess.reward_mem.clear()
    s = w.line(dict(r, joint="drawer_joint", value=0.0315, goal=0.21, tol=0.02))
    assert "now at 32 mm (asked 210 mm, tolerance 20 mm); its grip centred at" in s
    assert w.line({"instrument": "x", "joint": "j", "value": None, "goal": 1.0}) == ""


@pytest.mark.parametrize("cls, sense, part", [("valve", -1, "handwheel"), ("regulator", 1, "regulator_knob")])
def test_turning(cls, sense, part, monkeypatch):
    w = World(monkeypatch, cls)
    r = {"cylinder": "he_1", "part": part, "joint": "j", "sense": sense, "need_deg": 72.0}
    # 12-22: the knob's axis lies: positive = clockwise seen from its front, as the regulator's facts say it
    name, way, seen, back = ("handwheel", "clockwise", "from above", "counter-clockwise") if cls == "valve" else ("adjusting knob", "clockwise", "from its front", "counter-clockwise")
    assert w.line(dict(r, turned_deg=0.0), hand_m=0.6673) == f"{name} of he_1: turned 0 of 72 deg {way} (seen {seen}) in this step"
    assert w.line(dict(r, turned_deg=31.4 * sense)) == f"{name} of he_1: turned 31 of 72 deg {way} (seen {seen}) in this step"
    assert f"turned 4.4 deg {back} in this step (asked: 72 deg {way}, seen {seen})" in w.line(dict(r, turned_deg=-4.4 * sense))
    assert " counter-clockwise (seen from above)" in w.line(dict(r, part="handwheel", sense=1, turned_deg=3.0)) and " counter-clockwise (seen from its front)" in w.line(dict(r, part="regulator_knob", sense=-1, turned_deg=-3.0))


def test_pick(monkeypatch):
    w = World(monkeypatch, "pick", thing([1.41, 0.10, 0.912]))
    assert w.line({}, hand_m=0.3) == f"{JAR}: stands upright at bench_1:pad_2; base centre at [0.410, 0.100, 0.912]"
    w.item = thing([1.42, 0.10, 0.974], held="left", tilt=6.0)
    assert w.line({}) == f"{JAR}: in the left hand, 62 mm above where it stood, tilted 6 deg; base centre at [0.420, 0.100, 0.974]"
    w.item = thing([1.50, 0.10, 0.914])                                                       # pushed 90 mm along the bench
    assert ", 90 mm from where it stood;" in w.line({})
    w2 = World(monkeypatch, "pick", thing([1.41, 0.10, 0.912], tilt=88.0), how="lying")
    assert "lies (tilt 88 deg) at bench_1:pad_2" in w2.line({})
    w3 = World(monkeypatch, "pick", thing([1.41, 0.10, 0.03], tilt=88.0, where=(None, "")), how="floor")
    assert "lies on the floor" in w3.line({})


def test_place(monkeypatch):
    w = World(monkeypatch, "place", thing([1.41, 0.10, 0.974], held="right"), ctx={"plan": {"to": {"x": 1}}})
    s = w.line({}, across_m=0.19, above_m=0.074, tilt_deg=0.0)
    assert s == f"{JAR}: in the right hand, 0 mm above where it stood; base centre at [0.410, 0.100, 0.974]; that is 190 mm sideways and 74 mm above its place tray:slot_3, [0.600, 0.100, 0.900]; from its base centre to the place: [+0.190, +0.000, -0.074]"
    w.item = thing([1.6, 0.104, 0.9], where=(0.9, "tray:slot_3"))
    assert "stands upright at tray:slot_3" in w.line({}, across_m=0.004, above_m=-0.0004) and "4 mm sideways and 0.4 mm below its place" in w.line({}, across_m=0.004, above_m=-0.0004)


def test_beside_a_place_and_in_the_air(monkeypatch):
    """Seen live, 12-22 14:00 (verb 91): the bottle hung from its gripped cap 78 mm up; set down 105 mm beside its pad the lab still names the nearest place."""
    from rua.isaac import checks as CH
    low = {"z": 0.9001}
    monkeypatch.setattr(CH, "_local_corners", lambda inner, n: None)
    monkeypatch.setattr(CH, "lowest_z", lambda c, p, q: low["z"])
    monkeypatch.setattr(CH, "support_under", lambda inner, n, p, z: (0.9, "/World/envs/env_0/L6Room_l6_room/bench/col_3"))
    near = ({"place": "bench_1", "position": "pad_2"}, "bench_1:pad_2", {"tilt_deg": 0.3, "off_centre_mm": 105.1, "nearest": True})
    w = World(monkeypatch, "pick", thing([1.41, 0.10, 0.9], where=near))
    assert w.line({}) == f"{JAR}: stands upright beside bench_1:pad_2 (105 mm from its centre); base centre at [0.410, 0.100, 0.900]"
    w = World(monkeypatch, "pick", thing([1.41, 0.10, 0.9], where=(None, "elsewhere"), cap=capped()), holder="right")
    assert f"{JAR}: stands upright on the bench or a shelf;" in w.line({})                                                    # its cap gripped, the container standing
    low["z"], w.item["base"] = 0.978, [1.41, 0.10, 0.978]
    assert w.line({}) == f"{JAR}: held by its cap in the right hand, 78 mm above where it stood; base centre at [0.410, 0.100, 0.978]"
    w.holder = None
    assert "in no hand, 78 mm of air between it and what is under it, tilt 0 deg;" in w.line({})
    assert F.at_place((1, "a:b", {"off_centre_mm": 3.0})) == "at a:b" == F.at_place((1, "a:b"))


def capped(on=True):
    return {"c": [1.41, 0.1, 1.2], "p": [1.41, 0.1, 1.2], "on": on, "lo": 0, "hi": 1, "axis": [0, 0, 1]}


def test_uncap_and_recap(monkeypatch):
    import rua.skills.recap.reward as RC
    monkeypatch.setattr(RC, "seat", lambda inner, n: ([1.41, 0.1, 1.2], NS(cfg=NS(thread_start_m=0.005))))
    monkeypatch.setattr(_now, "_on", lambda sess, n, where: (("at " + where[1]) if where else "on the bench or a shelf", 0.0))
    w = World(monkeypatch, "uncap", thing([1.41, 0.10, 1.0], held="left", cap=capped()), holder="right")
    s = w.line({"cap_on": True}, twist_deg=120.0, need_deg=450.0, cap_on=1)
    assert s == f"cap of {JAR}: on, turned 120 of 450 deg open, in the right hand's grip (on its thread the container goes where that hand goes); centred at [0.410, 0.100, 1.200]; the container: in the left hand, 0 mm above where it stood"
    assert "off the thread, on the mouth, in the right hand; centred" in w.line({"cap_on": False}, twist_deg=451.0, need_deg=450.0, cap_on=0)
    w.item["cap"].update(p=[1.9, 0.1, 0.95], c=[1.9, 0.1, 0.95])
    assert "cap of duran_1l_a: off, in the right hand; centred at [0.900, 0.100, 0.950]" in w.line({"cap_on": False}, twist_deg=451.0, need_deg=450.0)
    w.holder = None
    assert "off, lies on the bench or a shelf; centred" in w.line({"cap_on": False}, twist_deg=451.0, need_deg=450.0)
    w = World(monkeypatch, "recap", thing([1.41, 0.10, 1.0], cap=capped(False)), holder="right")
    w.item["cap"].update(p=[1.41, 0.1, 1.3324])
    assert ": off, in the right hand, 132 mm from its seat on the mouth, which is [+0.000, +0.000, -0.132] from where it is (132 mm lower);" in w.line({"cap_on": False}, twist_deg=-0.0, need_deg=450.0)                   # smoke1, slot 43, verb 99
    w.item["cap"].update(p=[1.41, 0.1, 1.202])
    assert ": on the thread start, turned 122 of 450 deg closed, in the right hand's grip;" in w.line({"cap_on": False}, twist_deg=122.0, need_deg=450.0)
    w.holder = None
    assert w.line({"cap_on": True}, twist_deg=450.0, need_deg=450.0).startswith(f"cap of {JAR}: on; centred at ")


def test_press(monkeypatch):
    from rua.host2.vision import names as N
    monkeypatch.setattr(N, "key_faces", lambda sess, iid: {k: {"c": [1.427, 0.073, 0.79]} for k in ("zero", "tare", "a", "b")})
    w = World(monkeypatch, "press")
    r = {"instrument": "mt_xpr204e", "keys": ["zero"], "keys_pressed": [], "other_keys_pressed": []}
    assert w.line(r, tip_m=0.0756) == "keys of mt_xpr204e pressed so far in this step: none; still asked: zero, its face centred at [0.427, 0.073, 0.790]"
    assert "pressed so far in this step: tare (not asked); still asked: zero" in w.line(dict(r, other_keys_pressed=["tare"]))
    assert w.line(dict(r, keys_pressed=["zero"])) == "keys of mt_xpr204e pressed so far in this step: zero; still asked: none"
    s = w.line(dict(r, keys=["a", "b"], keys_pressed=["a"], hold_s={"b": 3.0}, held_s={"b": 1.2}))
    assert "step: a; still asked: b (held 1.2 of 3 s), its face centred at" in s


def test_pour(monkeypatch):
    w = World(monkeypatch, "pour", thing([1.4, 0.1, 1.1], held="left", tilt=72.0), ctx={"receiver": "flask_1l"})
    s = w.line({"fill_ml": 260.0, "want_ml": 250.0, "into_opening_ml": 61.4, "spilled_ml": 0.0}, across_m=0.004, above_rim_m=0.023, want_ml=250.0)
    assert s == f"61.4 of 250 mL poured from {JAR} into flask_1l so far, 0 mL spilled; now in the left hand, tilted 72 deg, its lip 4 mm sideways from the mouth's axis, 23 mm above the rim"
    assert "3.2 mL spilled; now not in a hand" in (setattr(w, "item", thing([1.4, 0.1, 0.9])) or w.line({"fill_ml": 260.0, "want_ml": 250.0, "into_opening_ml": 61.4, "spilled_ml": 3.2}))


@pytest.mark.parametrize("cls", ["pipette", "scrape"])
def test_tools(cls, monkeypatch):
    tu = NS(name="tool_1", verb=cls, src="beaker_a", dst="vial_1", strokes=3, done_strokes=1, loaded=True, spilled=0, error=None, tool="t", T=NS(tool_key=lambda t: "none"))
    tu.tool_now = lambda: ([1.4, 0.1, 1.2], [1.41, 0.1, 1.05], [0, 0, 1], None)
    w = World(monkeypatch, cls, tooluse=tu, plan={"volume_ml": 3.0} if cls == "pipette" else {}, holder="right")
    s = w.line({"tool_held": True, "tool_docked": False, "tool_off_dock_mm": 230.0})
    assert s.startswith("1 of 3 loads " + ("(1 of 3 mL) " if cls == "pipette" else "") + "moved from beaker_a to vial_1; tool_1 in the right hand, loaded, ") and s.endswith(" at [0.410, 0.100, 1.050]" + ", leaning 0 deg")
    if cls == "pipette":                                                    # the lab task's step: the amount stands in the instruction only
        for text, ml in (("Pipette 5 mL from a into b.", 5.0), ("Pipette 250 uL from a into b.", 0.25), ("Pipette 1 L from a into b.", 1000.0), ("Pipette from a into b.", None)):
            assert _now.asked_ml(NS(step={"plan": {}, "instruction": text}, ctx={})) == ml
    w.holder = None
    tu.loaded = False
    assert "tool_1 in its stand, empty" in w.line({"tool_held": False, "tool_docked": True, "tool_off_dock_mm": 0.0})
    assert "tool_1 out of its stand (412 mm), empty," in w.line({"tool_held": False, "tool_docked": False, "tool_off_dock_mm": 412.0})


def test_syringe(monkeypatch):
    w = World(monkeypatch, "pipette", tooluse=NS(error=None))
    assert w.line({"syringe": "syringe_10ml", "travel_planned_mm": 32.0, "progress": 0.25}) == "plunger of syringe_10ml: 8 of 32 mm drawn so far"


def test_tubes(monkeypatch):
    w = World(monkeypatch, "connect")
    stubs = {"tube_a": {"seated": None, "held": True, "home_off_mm": 100.0, "nut_face": [1.41, 0.1, 1.2]}}
    s = w.line({"ends": ["gc_inlet", "he_line"], "stubs": stubs, "seated": {"gc_inlet": [], "he_line": ["tube_b"]}, "wrong_port": []}, to_port_m=0.212)
    assert s == "ports: gc_inlet open, he_line connected; tube_a in the hand, its nut's face at [0.410, 0.100, 1.200], 212 mm from the port"
    w = World(monkeypatch, "disconnect")
    assert w.line({"unseated": {"tube_a": {"port": "p", "seated_now": True, "out_mm": 3.0, "held": True, "home_off_mm": 212.0}}}) == \
        "tube_a: on its port, drawn out 3 mm, in the hand, 212 mm from its rest place"


def test_swirl_and_base(monkeypatch):
    w = World(monkeypatch, "swirl", thing([1.4, 0.1, 1.0], held="left"), ctx={"swirl_watch": NS(REVS_MIN=5.0, SPAN_MIN_MM=20.0, TILT_MAX_DEG=25.0)})
    s = w.line({"revolutions": 2.4, "span_mm": 18.0, "max_tilt_deg": 4.0})
    assert s.startswith(f"{JAR}: 2.4 of 5 rounds so far, path 18 mm wide (at least 20), largest tilt 4 deg (limit 25); in the left hand")
    w = World(monkeypatch, "base")
    assert w.line({"station": "gc", "want": "balance"}, to_station_m=2.31) == "robot: at gc (asked balance), 2.31 m from its line"
    assert w.line({"station": "gc", "want": "gc"}, to_station_m=0.33) == "robot: at gc (asked gc)"


def test_no_line_without_a_reading_and_a_bad_one_breaks_nothing(monkeypatch):
    w = World(monkeypatch, "pour", thing([1.4, 0.1, 1.1]))
    assert w.line({"code": "NO_LIQUID_MODEL"}) == "" and _now.measure(NS(step={"verb_class": "other"}), {}, {}) is None
    for now in (None, {}, {"kind": "joint"}, {"kind": "??"}, "x"):
        assert SS.target_line(now) == ""


def test_the_signal_keeps_its_values_when_the_line_cannot_be_measured(monkeypatch):
    import rua.skills.door.reward as DR
    monkeypatch.setattr(DR, "phi", lambda inner, ctx: {"phi": 0.4, "stage": "move", "terms": {"value": 1.0}})
    monkeypatch.setattr(RW, "hands_of", lambda sess: [])
    monkeypatch.setattr(RW, "events_of", lambda sess, r: [])
    monkeypatch.setattr(_now, "measure", lambda *a: 1 / 0)
    s = RW._signal(NS(step={"verb_class": "door", "n": 3}, inner=NS(), ctx={}, reward_mem={}), {"success": False, "code": "DOOR_SHORT"})
    assert (s["phi"], s["stage"], s["terms"]) == (0.4, "move", {"value": 1.0}) and "now" not in s and s["now_error"].startswith("ZeroDivisionError")


# ------------------------------------------------------------------------------------------------ recorded live, 12-22 13:50 - 14:05
# What the host measured after a turn (POST /rua/x/reward, "now") and the line it gives; beside each run the simulator's own values were read:
# oven door 97.11 / 2.24 / 1.35 deg (the last after the base moved 0.15 m), bottle base z 0.949 / 0.948 (stood at 0.905), thread 87 / 355 deg.
LIVE = [
    ('door', {'name': 'oven_door of agilent_gc8890b', 'slides': False, 'value': 1.6949, 'asked': 0.0, 'tol': 0.06, 'at': [0.119, 0.187, 1.098], 'what': 'its edge away from the hinge', 'kind': 'joint'},
     'oven_door of agilent_gc8890b: now at 97 deg (asked 0 deg, tolerance 3 deg); its edge away from the hinge centred at [0.119, 0.187, 1.098]'),
    ('door', {'name': 'oven_door of agilent_gc8890b', 'slides': False, 'value': 0.039, 'asked': 0.0, 'tol': 0.06, 'at': [0.401, -0.149, 1.098], 'what': 'its edge away from the hinge', 'kind': 'joint'},
     'oven_door of agilent_gc8890b: now at 2.2 deg (asked 0 deg, tolerance 3 deg); its edge away from the hinge centred at [0.401, -0.149, 1.098]'),
    ('door', {'name': 'oven_door of agilent_gc8890b', 'slides': False, 'value': 0.0237, 'asked': 0.0, 'tol': 0.06, 'at': [0.408, 0.002, 1.098], 'what': 'its edge away from the hinge', 'kind': 'joint'},
     'oven_door of agilent_gc8890b: now at 1.4 deg (asked 0 deg, tolerance 3 deg); its edge away from the hinge centred at [0.408, 0.002, 1.098]'),
    ('press', {'name': 'mt_xpr204e', 'keys': ['key_standby'], 'down': [], 'wrong': ['key_tare'], 'hold_s': {}, 'held_s': {}, 'at': [0.423, 0.074, 0.791], 'kind': 'press'},
     'keys of mt_xpr204e pressed so far in this step: key_tare (not asked); still asked: key_standby, its face centred at [0.423, 0.074, 0.791]'),
    ('press', {'name': 'mt_xpr204e', 'keys': ['key_standby'], 'down': ['key_standby'], 'wrong': ['key_tare'], 'hold_s': {}, 'held_s': {}, 'kind': 'press'},
     'keys of mt_xpr204e pressed so far in this step: key_standby, key_tare (not asked); still asked: none'),
    ('pick', {'name': 'dodecane_100ml', 'at': [0.553, -0.271, 0.949], 'tilt': 1.3755, 'up_mm': 44.4845, 'side_mm': 1.3237, 'hand': 'right', 'held': False, 'how': 'up', 'on': 'on pad_analysis_pad_P6', 'gap_mm': 43.5463, 'by_cap': True, 'kind': 'pick'},
     'dodecane_100ml: held by its cap in the right hand, 44 mm above where it stood; base centre at [0.553, -0.271, 0.949]'),
    ('pick', {'name': 'dodecane_100ml', 'at': [0.484, -0.292, 0.948], 'tilt': 0.7801, 'up_mm': 42.8241, 'side_mm': 71.7912, 'hand': 'right', 'held': False, 'how': 'up', 'on': 'on bottle_100ml_1_cap', 'gap_mm': 15.3386, 'by_cap': True, 'kind': 'pick'},
     'dodecane_100ml: held by its cap in the right hand, 43 mm above where it stood; base centre at [0.484, -0.292, 0.948]'),
    ('uncap', {'name': 'bottle_100ml_1', 'on': True, 'turned': 87.3, 'asked': 450.0, 'closing': False, 'at': [0.558, -0.269, 0.997], 'hand': 'right', 'of': {'name': 'bottle_100ml_1', 'at': [0.557, -0.271, 0.906], 'tilt': 1.561, 'up_mm': 0.636, 'side_mm': 4.3795, 'hand': None, 'held': False, 'how': 'up', 'on': 'at analysis_pad:P6', 'gap_mm': 0.0}, 'kind': 'uncap'},
     "cap of bottle_100ml_1: on, turned 87 of 450 deg open, in the right hand's grip (on its thread the container goes where that hand goes); centred at [0.558, -0.269, 0.997]; the container: stands upright at analysis_pad:P6, 4.4 mm from where it stood"),
    ('uncap', {'name': 'bottle_100ml_1', 'on': True, 'turned': 355.1, 'asked': 450.0, 'closing': False, 'at': [0.565, -0.283, 0.997], 'hand': 'right', 'of': {'name': 'bottle_100ml_1', 'at': [0.564, -0.284, 0.905], 'tilt': 1.1641, 'up_mm': 0.4679, 'side_mm': 17.4627, 'hand': None, 'held': False, 'how': 'up', 'on': 'at analysis_pad:P6', 'gap_mm': 0.0}, 'kind': 'uncap'},
     "cap of bottle_100ml_1: on, turned 355 of 450 deg open, in the right hand's grip (on its thread the container goes where that hand goes); centred at [0.565, -0.283, 0.997]; the container: stands upright at analysis_pad:P6, 17 mm from where it stood"),
]


@pytest.mark.parametrize("cls, now, want", LIVE)
def test_the_lines_of_the_live_check(cls, now, want):
    s = SS.target_line(now)
    assert s == "[target] " + want and len(s) <= 260 and not BANNED.search(s)


# ------------------------------------------------------------------------------------------------ in the session
class Model:
    provider, model = "local", "test"

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def generate(self, contents, system=None, purpose=None):
        self.seen.append({"contents": contents, "system": system})
        return NS(text=self.replies[min(len(self.seen), len(self.replies)) - 1])


class Link:
    def __init__(self, tells=True, route=True):
        self.k, self.tells = 0, tells
        if not route:
            self.reward = None

    def info(self):
        return {"controls": ["move"]}

    def manual(self, cls):
        return "MANUAL"

    def state(self):
        return {"hands": {"left": {"xyz": [0.4, 0.2, 1.0], "ypr_deg": [0, 0, 0]}}, "note": "s" * 300}

    def act(self, action):
        self.k += 1
        return {"status": "reached", "hand": "left", "steps": 5, "state": self.state()}

    def reward(self):
        now = {"kind": "joint", "name": "oven_door of gc", "slides": False, "value": math.radians(110 - 8 * self.k), "asked": 0.0, "tol": 0.05236}
        return {"phi": 0.1, "stage": "move", "terms": {}, "success": False, "code": "DOOR_SHORT", "events": [], **({"now": now} if self.tells else {})}

    def end(self):
        return {}


def play(link, turns=6):
    m = Model(["Push.\n```python\nprint('x' * 900)\nmove(left, [0.4, 0.2, 1.0])\n```", "no block here"] * 6)
    s = SS.StepSession(link, {"verb_class": "door", "instruction": "Close the oven_door.", "facts": "F", "state": link.state()}, m, turns=turns, manual="MANUAL")
    return s, m, s.run()


def texts(contents):
    return "\n".join(p if isinstance(p, str) else str(p.get("text", "")) if isinstance(p, dict) else "" for p in (contents if isinstance(contents, list) else [contents]))


def test_every_turn_ends_with_the_line_and_the_history_stays(monkeypatch):
    monkeypatch.setenv("RUA_OLD_TURNS", "cut")                                    # also where the older feedback is shortened
    s, m, rec = play(Link())
    fb = [x["text"] for x in s.items if x["kind"] == "result"]
    assert len(fb) == 6 and all(x.split("\n")[-1].startswith("[target] oven_door of gc: now at ") for x in fb)                 # a refused reply's turn too
    assert "[refused, nothing ran]" in fb[1] and fb[1].endswith(fb[0].split("\n")[-1])
    assert "The line [target] says" in m.seen[0]["system"] and all(x["system"] == m.seen[0]["system"] for x in m.seen)
    last = json.dumps(m.seen[-1]["contents"])
    said = re.findall(r"now at (\d+) deg", last)
    assert len(said) == 5 and "older feedback shortened" in last                                                               # five turns so far, each with its line
    assert [r["now"]["kind"] for r in rec["reward"]] == ["joint"] * 7 and not BANNED.search(" ".join(x.split("\n")[-1] for x in fb))


def test_a_host_that_does_not_measure_it():
    for link in (Link(tells=False), Link(route=False)):
        s, m, _rec = play(link, 3)
        assert "[target]" not in json.dumps([x["text"] for x in s.items]) and "[target]" not in m.seen[0]["system"]


def test_older_feedback_loses_its_state_first():
    long = "\n".join(["[robot calls] move left: reached", "[state] " + "s" * 500, "[target] oven_door of gc: now at 102 deg"])
    assert SS.shortened(long) == "[robot calls] move left: reached ...[older feedback shortened]\n[target] oven_door of gc: now at 102 deg"
    assert SS.shortened("short\n[state] x") == "short\n[state] x"
    t = SS.shortened("p" * 1000 + "\n[state] s\n[target] t")
    assert t == "p" * SS.OLD_CHARS + " ...[older feedback shortened]\n[target] t"


# ------------------------------------------------------------------------------------------------ the pictures' geometry file
def stage(**kw):
    g = {"bodies": np.array(["/a/pad", "/a/jar"]), "pts": np.array([[0.0, 0, 0], [1.0, 0.0125, 0.5], [0.1, 0.1, 0.1]], np.float32), "vbody": np.array([-1, -1, 1]), "tris": np.array([[0, 1, 2]]),
         "pose0": np.array([[1.0, 2.0, 0.9, 0, 0, 0, 1], [1.0, 2.0, 1.0, 0, 0, 0, 1]], np.float32), "fixed": np.array([1, 0], np.uint8)}
    g = {k: v.copy() for k, v in g.items()}
    for k, f in kw.items():
        f(g[k])
    return g


def test_a_changed_room_gets_its_own_file():
    from rua.host2.vision.route import geometry_key as key

    def add(i, j, d):
        def f(a):
            a[i, j] += d
        return f
    k = key(stage())
    assert k == key(stage()) and len(k) == 16
    assert key(stage(pts=add(1, 0, 0.02))) != k and key(stage(pose0=add(0, 1, 0.02))) != k                                       # a bench 20 mm on, a pad 20 mm on
    assert key(stage(pose0=add(1, 1, 0.02))) == k and key(stage(pts=add(2, 0, 0.02))) == k                                       # a loose jar stands elsewhere; its points are its own
    assert key(stage(pts=add(1, 1, 1e-6), pose0=add(0, 0, 1e-6))) == k                                                          # no name hangs on the last digit
    flip = stage()
    flip["pose0"][0, 3:] *= -1
    assert key(flip) == k                                                                                                       # q and -q are the same turn
