"""12-22: what the failed cap talks of the first exam lacked: at which heights of the grip point thumb and fingers end on the cap's side, before the first move and after every turn."""
import math

from rua.bodies.unitree_g1d_dex3 import closing as CL
from rua.host2.manual import OTHER_BODY_WORDS, body_neutral
from rua.skills import _levels as LV


def scene(wide, tall, on, level, rim=None, z=1.0):
    return dict(lo=z, hi=z + tall, wide=wide, rim=rim, on=on, level=level, key=())


def rows(k):
    got, none = LV.ways(CL, k)
    return {w: {s: (round(1e3 * (a - k["lo"])), round(1e3 * (b - k["lo"]))) for s, a, b in g} for w, g in got}, dict(none)


P15 = "fingers forward, palm down with pitch_deg 15"


REPO_ = __import__("pathlib").Path(__file__).resolve().parents[2]


def test_heights_agree_with_the_grips_measured_on_a_58_mm_cap():
    """Simulator, 12-22 20:14 .. 20:22, grip point over the cap's middle (13.5 mm over its lower edge): numbers below are mm over the lower edge."""
    on, none = rows(scene(0.058, 0.027, True, lambda d: 0.983 if d < 0.034 else 0.884))        # a 250 ml bottle: its shoulder 17 mm under the cap
    a, b = on["fingers forward, palm left or right"]["power"]
    assert 13.5 + 4 < a <= 13.5 + 16 <= b                                                        # not at the cap's middle nor at +4, gripped at +10, +16, +22
    a, b = on["fingers forward, palm down"]["pinch"]
    assert 13.5 + 9 < a <= 13.5 + 16 and b >= 13.5 + 22                                          # not at 0 and +9, gripped at +16 .. +34
    loose, none = rows(scene(0.058, 0.027, False, lambda d: 1.0))                                 # on a bench
    a, b = loose[P15]["pinch"]
    assert 13.5 + 12 <= a <= 13.5 + 16 and 13.5 + 28 <= b <= 13.5 + 34                           # gripped and lifted at +12 .. +34, closed over it at +40
    assert "fingers forward, palm left or right" in none                                         # the palm's edge is on the bench before
    assert loose["fingers forward, palm down"]["pinch"][1] < 13.5 + 30                           # the height the facts used to name (47 mm over the bench) closes over it


def test_a_low_small_cap_is_met_level_only_with_the_hand_pitched():
    """Simulator, 12-22 21:42 .. 22:03, a 12 x 7 mm cap loose on a bench, nip, grip point 4 .. 5 mm over its middle, HOST2_LIGHT_SOLVER=255: palm down 3 of 6 lifts lost it (the finger stood on its upper
    edge and pushed it 26 deg down), pitch_deg 15 and 25 kept it 4 of 4 each."""
    k = scene(0.012, 0.007, False, lambda d: 1.0)
    loose, none = rows(k)
    m = none["fingers forward, palm down"]
    assert m["digit"] == "finger" and m["why"] == "edge" and m["deg"] > LV.LEVEL_DEG
    for w in (P15, "fingers forward, palm down with pitch_deg 25"):
        a, b = loose[w]["nip"]
        assert 3.5 + 1 <= a <= 3.5 + 5 <= b + 1 <= 3.5 + 8
    r = CL.meets("nip", 12, 7, tuple(CL.up_in_hand(0.0, 0.0)))["rows"][4]                          # what the simulator's contact report showed: index at the upper edge, 26 deg down; thumb low on the side
    assert 20 < r["index"][1] < 30 and abs(r["index"][2] - 3.5) < 1.0 and abs(r["thumb"][1]) < 10 and r["thumb"][2] < -1.0
    s = LV.line_text("the loose cap", k, *LV.ways(CL, k))
    assert "At no height:" in s and "fingers forward, palm down (nearest to it: nip, the finger stands on the cap's upper edge and pushes it 2" in s and body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []


def test_a_vial_as_wide_as_its_cap_keeps_the_ends_above_the_glass():
    free, _ = rows(scene(0.0116, 0.0065, True, lambda d: 0.97))
    glass, _ = rows(scene(0.0116, 0.0065, True, lambda d: 0.97, rim=1.0))
    P25 = "fingers forward, palm down with pitch_deg 25"
    assert free[P25]["nip"][0] < glass[P25]["nip"][0]
    assert all(s in ("nip", "tip") for g in glass.values() for s in g)                           # it goes in between the two fingers of power and pinch


def test_line_is_a_fact_in_plain_words():
    k = scene(0.058, 0.027, False, lambda d: 0.905, z=0.905)
    s = LV.line_text("the loose cap", k, *LV.ways(CL, k))
    assert s.startswith("Where the digits meet the loose cap (58 mm across, its side from z 0.905 to 0.932)")
    assert "pinch z 0.93" in s and "At no height: fingers forward, palm left or right" in s
    assert body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []
    for w in ("should", "must", "try", "first", "best", "use "):
        assert w not in s
    s = LV.line_text("the cap", k, *LV.ways(CL, k), low={"power": 67, "pinch": 45})
    assert s.endswith("a digit's end comes as low as 67 mm (power, open), 45 mm (pinch) under the grip point.") and body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []
    k = scene(0.2, 0.027, False, lambda d: 0.905, z=0.905)                                       # nothing opens that wide
    assert "no height in any of these ways" in LV.line_text("the cap", k, *LV.ways(CL, k))


class _Ad:
    def __init__(self, v):
        self.v = v

    def observe(self, _bs):
        return {"hands": {"right": self.v}}


def _passed(monkeypatch, sess):
    from rua.skills import _facts as F
    monkeypatch.setattr(F, "item", lambda s, c: {})
    return LV.passed(sess, "jar", "right", "pinch")


def now(monkeypatch, dz, shape="pinch", opening=0.12, pitch=0.0, k=None, passed=False):
    from types import SimpleNamespace as NS

    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F
    k = k or scene(0.058, 0.027, False, lambda d: 0.905, z=0.905)
    monkeypatch.setattr(F, "closing", lambda s: CL)
    monkeypatch.setattr(LV, "_scene", lambda s, d: k)
    mid = 0.5 * (k["lo"] + k["hi"])
    q = HW.quat(HW.rot_ypr(0.0, pitch, 0.0))
    monkeypatch.setattr(F, "shape_points", lambda s: None)
    v = {"shape": shape, "opening_m": opening, "quat_xyzw": q, "xyz": HW.shift([0.5, 0.0, mid + dz], q, CL.of_hand(CL.grip_from_point(shape), "right"), -1.0)}
    sess = NS(ad=_Ad(v), bs=None)
    return LV.now_text(LV.now_of(sess, {}, [{"hand": "right", "grip": [0.5, 0.0, mid + dz], "to": [0.0, 0.0, -dz], "on": []}])) if not passed else _passed(monkeypatch, sess)


def test_after_a_turn_the_digits_are_said_against_the_cap(monkeypatch):
    s = now(monkeypatch, 0.056)                                                                  # slot4 k160: the grip point 56 mm over the loose cap
    assert s.count("over its top") == 2 and "z 0.905 to 0.932" in s
    s = now(monkeypatch, 0.022, pitch=15.0)                                                      # gripped there in the simulator
    assert s.count("on its side") == 2 and body_neutral("- cap" + s, words=OTHER_BODY_WORDS)[1] == []
    s = now(monkeypatch, 0.0, k=scene(0.058, 0.027, True, lambda d: 1.044, z=1.061))              # palm down with the grip point at the middle of a screwed-on cap
    assert "come lower than what stands or lies under the cap" in s
    s = now(monkeypatch, 0.004, "nip", 0.044, k=scene(0.012, 0.007, False, lambda d: 0.905, z=0.905))
    assert "its finger on its upper edge only, pushing it 2" in s and body_neutral("- cap" + s, words=OTHER_BODY_WORDS)[1] == []
    s = now(monkeypatch, 0.03, opening=0.002)
    assert "closed to 2 mm, the cap is 58 mm across" in s
    assert LV.now_text(None) == ""


def test_a_closing_over_a_wide_cap_is_not_called_a_narrow_thing(monkeypatch):
    """Exam 12-22: 6 of 8 closings said "narrower than the 31 mm between its two fingers" of caps 58 and 46 mm across, the hand 13 .. 52 mm over them, palm down."""
    s = now(monkeypatch, 0.034, passed=True)
    assert ("over its top" in s or "upper edge" in s) and "0.905 to 0.932" in s
    assert now(monkeypatch, 0.022, pitch=15.0, passed=True) is None                               # both on its side: nothing passed it
    from rua.host2 import step_session as SST
    act = {"control": "hand", "hand": "right", "shape": "pinch", "value": -1}
    out = {"control": "hand", "status": "reached", "fingers_stopped": {}, "measured_opening_m": 0.027}
    a, b = SST.say(act, dict(out, in_gap={"thing": "jar_cap", "passed": s})), SST.say(act, dict(out, in_gap={"thing": "vial_cap", "gap_mm": 31}))
    assert "jar_cap was at the point where it closes, and its digits passed it" in a and "narrower" not in a
    assert "vial_cap was at the point where it closes, narrower than the 31 mm between its two fingers" in b


def test_a_body_without_the_geometry_says_nothing(monkeypatch):
    from types import SimpleNamespace as NS

    from rua.skills import _facts as F
    monkeypatch.setattr(F, "closing", lambda s: NS())
    assert LV.line(None, {}, "the cap") is None and LV.now_of(None, {}, [{}]) is None
    L = []
    assert F.at_height(L, None, {}, "the cap") is False and L == []


def test_meets_follows_the_hand():
    up = tuple(CL.up_in_hand(0.0, 0.0))
    m = CL.meets("pinch", 58, 27, up)
    th, fi = CL.ends_below("pinch", 58)
    r = m["rows"][20]
    assert abs(-(r["thumb"][0] - 20) - th - 4.3) < 3.0 and -(r["index"][0] - 20) < fi + 6.0                       # the same ends as the older line; the slanting finger's round end is higher than its middle line says
    side = CL.meets("pinch", 58, 100, tuple(CL.up_in_hand(0.0, -90.0)))["rows"][0]
    assert abs(side["index"][2] + side["middle"][2]) < 4 and abs(side["index"][2] - side["middle"][2] - 57) < 4   # one finger above, one below, the thumb between
    assert CL.meets("tip", 58, 27, up) is None and math.isclose(up[2], 1.0)


def test_a_cap_held_over_the_mouth_is_said_to_be_at_the_thread_start(monkeypatch):
    """Simulator, 12-22 20:28: a 58 mm cap in the hand met the bottle 21 mm over its seat and could not go lower; let go there it sat on the thread start, its centre at z 1.034."""
    from types import SimpleNamespace as NS

    from rua.skills import _facts as F
    from rua.skills import _now as NW
    monkeypatch.setattr(F, "at", lambda s, p: [float(x) for x in p])
    cfg = NS(capture_radial_m=0.02, capture_axial_m=0.03, capture_tilt_rad=0.35, thread_start_m=0.005)
    def d(dx, dz, axis=(0.0, 0.0, 1.0)):
        return {"axis": [0.0, 0.0, 1.0], "cap": {"p": [0.57 + dx, 0.255, 1.016 + dz], "c": [0.57 + dx, 0.255, 1.0295 + dz], "axis": list(axis)}}
    seat = [0.57, 0.255, 1.016]
    z = LV.start_z(None, d(0.001, 0.0215), seat, cfg)
    assert abs(z - 1.0345) < 1e-6
    assert LV.start_z(None, d(0.001, 0.035), seat, cfg) is None and LV.start_z(None, d(0.021, 0.01), seat, cfg) is None and LV.start_z(None, d(0.0, 0.01, (1.0, 0.0, 0.0)), seat, cfg) is None
    now = {"name": "jar", "on": False, "turned": 0.0, "asked": 450.0, "closing": True, "at": [0.57, 0.255, 1.051], "hand": "left", "of": {"how": "stands", "place": "bench:P1"},
           "seat_mm": 22.0, "to_seat": [0.0, 0.0, -0.022], "tilt": 1.0, "seated": False, "hands": [], "start_z": z}
    monkeypatch.setattr(NW, "_stands", lambda x: "stands upright at bench:P1")
    s = NW._t_cap(now)
    assert "in the left hand, 22 mm from its seat" in s and "inside the bounds of the thread start: let go here it sits on it, centred at z 1.03" in s
    assert "thread start" not in NW._t_cap(dict(now, start_z=None))


def test_the_pour_line_says_the_tilts_of_what_is_left():
    """Exam 12-22, slot7 k354: 1.2 of 2 mL were out at 85 deg and the hand stayed there; the start facts name the tilts of the full vial only."""
    from rua.skills import _now as NW
    d = {"lip": None, "name": "vial", "to": "jar", "into_ml": 1.2, "asked_ml": 2.0, "spilled_ml": 0.0, "left_ml": 0.8, "hand": "right", "tilt": 85.0, "side_mm": 2.0, "up_mm": 9.0,
         "more": {"left_ml": 0.8, "part": False, "runs_deg": 85.4, "done_deg": 108.0}}
    s = NW._t_pour(d)
    assert "the 0.8 mL still in it start to leave at a tilt of 85 deg, all of it has left at 108 deg" in s
    s = NW._t_pour(dict(d, more={"left_ml": 40.0, "part": True, "runs_deg": 61.0, "done_deg": 70.0}, asked_ml=30.0))
    assert "what is missing of the 30 mL has left at 70 deg" in s
    assert "still in it" not in NW._t_pour(dict(d, more=None))


def test_a_cap_below_the_mouth_of_a_hand_with_the_palm_down_is_between_its_digits():
    """The stage "between" stayed 0 at the very heights at which the hand grips a cap on a bench (grip point 12 .. 34 mm over its middle: the digits reach on below it)."""
    from types import SimpleNamespace as NS

    import numpy as np

    from rua.skills import _reward as RW
    from rua.skills.uncap.reward import closed_round
    box = (np.array([0.0, 0.0, 0.0135]), np.eye(3), np.array([0.029, 0.029, 0.0135]))

    def h(up, side=False):
        z = 0.0135 + up
        ends = [((-0.06, 0.0, z), (0.05, 0.0, z + d)) for d in (0.0285, -0.0285)] if side else [((-0.06, 0.0, z - 0.030), (0.05, y, z + 0.004)) for y in (0.0285, -0.0285)]
        return NS(name="left", opening=0.12, mouth=np.array([0.0, 0.0, z]), pairs=[(np.array(a), np.array(b)) for a, b in ends])
    f = lambda x: closed_round(x, box, 0.058, 0.177)[0]                                             # noqa: E731
    assert f(h(0.026)) > 0.9 and f(h(0.0)) > 0.9 and f(h(0.045)) == 0.0                           # over it: gripped live at 26, closed over it at 40
    assert f(h(0.026, side=True)) == 0.0                                                            # palm sideways the digits do not reach below the mouth: as before
    past = h(0.010)
    past.mouth = past.mouth + np.array([0.055, 0.0, 0.0])
    assert f(past) == 0.0 and RW.between(past, None) == 0.0                                          # beside the mouth: as before


def test_a_closing_in_another_shape_than_the_hand_came_in_says_so(monkeypatch):
    """Exam 12-22: 44 of the 123 closings beside a cap were made in tip or nip after a move made in the open hand or in pinch: 28 mm beside it, and the outcome said only "nothing between its fingers"."""
    from types import SimpleNamespace as NS

    from rua.host2 import hand_words as HW
    from rua.host2 import step_session as SST
    from rua.host2.session import TwoHandSession as T
    from rua.skills import _facts as F
    q, base = [0.0, 0.0, 0.0, 1.0], [0.5, 0.1, 1.0]
    monkeypatch.setattr(F, "closing", lambda s: CL)
    monkeypatch.setattr(F, "shape_points", lambda s: None)
    monkeypatch.setattr(F, "model_xyz", lambda s, h: HW.shift(base, q, CL.of_hand(CL.grip_from_point("pinch"), h)))
    v = {"shape": "open", "xyz": base, "quat_xyzw": q, "holding": None}

    def self_(there, now):
        me = NS(ad=NS(observe=lambda bs: {"hands": {"left": v}}), bs=None, step={"verb_class": "uncap"}, ctx={"container": "vial"},
                _at_grip=lambda h, x: there, _at_grip_of=lambda h, x: {"tip": now, "pinch": now}, _stacked=T._stacked, _in_body_frame=lambda f: f(), _size_of=lambda n: (0.012, 0.0065))
        return me
    r = T._in_the_gap(self_("vial_cap", None), "left", {"shape": "tip", "value": -1})
    assert r["thing"] == "vial_cap" and "in the shape the hand had before (open): tip closes 32 mm beside that point (14 mm ahead, 27 mm right, 10 mm lower), on nothing" in r["passed"]
    s = SST.say({"control": "hand", "hand": "left", "shape": "tip", "value": -1}, {"control": "hand", "status": "reached", "fingers_stopped": {}, "measured_opening_m": 0.009, "in_gap": r})
    assert "vial_cap was at the point where it closes, but in the shape the hand had before (open)" in s and body_neutral("- " + s, words=OTHER_BODY_WORDS)[1] == []
    assert T._in_the_gap(self_(None, None), "left", {"shape": "tip", "value": -1}) is None
    assert T._in_the_gap(self_("vial_cap", "vial_cap"), "left", {"shape": "pinch", "value": -1}) == {"thing": "vial_cap", "gap_mm": 31}
    assert T._in_the_gap(self_("vial_cap", "vial_cap"), "left", {"shape": "tip", "value": -1}) is None


def test_a_count_that_is_not_there_yet_is_not_rounded_up():
    from rua.host2 import step_session as SST
    assert [LV.counted(*x) for x in ((89.6, 90.0), (90.0, 90), (89.4, 90), (0, 450), (449.97, 450), (512, 450), (-3, 90))] == \
        ["89.6 of 90", "90 of 90", "89 of 90", "0 of 450", "449.9 of 450", "512 of 450", "0 of 90"]
    s = SST.say({"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 32}, {"control": "turn", "status": "reached", "turned_deg": 31.0, "cap_count_deg": 89.7, "cap_needed_deg": 90.0, "cap_gripped": True})
    assert "cap turned 89.7 of 90 deg (gripped)" in s


def test_a_tool_on_its_way_back_says_how_near_the_stand_takes_it():
    """run2, first rounds: 4 of 17 pipettings had delivered everything and failed at the stand."""
    from rua.skills import _now as NW
    d = {"kind": "pipette", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "a", "to": "b", "done": 1, "loads": 1, "spilled": False, "off_mm": 54.0,
         "ml": 5.0, "at": [0.5, 0.2, 0.9], "end": "the tip's end", "lean": {"deg": 4, "about": [1.0, 0.0, 0.0]}, "next": {"what": "back", "way": [0.02, 0.05, 0.0], "hand_at": [0.8, 0.0, 1.3], "hand_ypr": None}}
    s = NW._t_tool(d)
    assert s.endswith("the tool is in its place with the right hand at [0.800, 0.000, 1.300], turned as now; let go within 25 mm and 12 deg of its place the stand takes it")
    assert NW._t_tool(dict(d, off_mm=21.0)).endswith("the stand takes it (it is that near now)")
    assert NW._t_tool(dict(d, off_mm=21.0, lean={"deg": 14, "about": [1.0, 0.0, 0.0]})).endswith("the stand takes it")
    assert "let go within" not in NW._t_tool(dict(d, docked=True, held=False, hand=None))
    F_TEXT = (REPO_ / "rua/skills/_facts.py").read_text()
    assert f"within {NW.DOCK_MM:.0f} mm and {NW.DOCK_DEG:.0f} deg of {{'its place there' if h" in F_TEXT                    # one pair of numbers


def test_a_turn_says_what_the_container_took_along():
    """A bottle on a bench, simulator, 12-22: 420 deg by the hand, 217 counted; the bottle had turned along with its cap and nothing said so."""
    import numpy as np

    from rua.host2 import session as SES
    from rua.host2 import step_session as SST
    a = {"control": "turn", "hand": "left", "axis": [0, 0, 1], "angle_deg": 420}
    o = {"control": "turn", "status": "reached", "turned_deg": 420.0, "grips": 6, "cap_count_deg": 217.0, "cap_needed_deg": 450.0, "cap_gripped": True, "cap_container_turned_deg": 200.0,
         "cap_itself_turned_deg": 417.0}
    s = SST.say(a, o)
    assert "; the container turned 200 deg along with it, which the thread does not count; cap turned 217 of 450 deg (gripped)" in s and "the cap itself" not in s
    back = SST.say(dict(a, axis=[0, 0, -1]), dict(o, cap_container_turned_deg=-200.0, cap_itself_turned_deg=-417.0))
    assert "the container turned 200 deg along" in back and "the cap itself" not in back
    assert "; the cap itself turned 1 deg of it; cap turned" in SST.say(a, dict(o, turned_deg=270.0, status="stopped", cap_container_turned_deg=0.4, cap_itself_turned_deg=1.0))
    assert "along with it" not in SST.say(a, dict(o, cap_container_turned_deg=2.0))
    assert "along with it" not in SST.say(a, dict(o, cap_container_turned_deg=None, cap_itself_turned_deg=None))

    class Ad:
        physics_dt = 1.0 / 120.0

        def hands(self, bs):
            return ["left"]

        def grasp_w(self, bs, h):
            return np.zeros(3)

        def grasp_pose_w(self, bs, h):
            return np.zeros(3), np.eye(3), np.array([1.0, 0.0, 0.0])

        def turn_angle(self, *a):
            return 0.0

        def gripped(self, bs, h):
            return None
    T = {"n": 0, "a": 0.0}
    rz = lambda d: np.array([[np.cos(d), -np.sin(d), 0.0], [np.sin(d), np.cos(d), 0.0], [0.0, 0.0, 1.0]])
    ch = SES.CapHand(Ad(), None, "b_cap", 0.0, lambda: (np.zeros(3), rz(2.0 * T["a"])), lambda: (rz(T["a"])[:, 2], rz(T["a"])[:, 0]), lambda: T["n"], 1.0 / 120.0)
    for i in range(1, 501):                                    # 500 deg counter-clockwise, then 100 back
        T.update(n=i, a=np.radians(float(i)))
        ch.update()
    assert abs(np.degrees(ch.along) - 499.0) < 1e-6 and abs(np.degrees(ch.around) - 998.0) < 1e-6
    for i in range(1, 101):
        T.update(n=500 + i, a=np.radians(500.0 - i))
        ch.update()
    assert abs(np.degrees(ch.along) - 399.0) < 1e-6


def test_a_loose_cap_that_is_only_pressed_on_is_not_called_in_the_hand():
    """Exam and run2's first rounds: 50 closings on a loose cap were called "in the left hand"; 32 times the cap stayed where it lay when the hand went up: the digits had closed over it."""
    from rua.skills import _now as NW
    of = {"name": "v", "at": [0.5, -0.2, 0.9], "tilt": 0.0, "up_mm": 0.0, "side_mm": 0.0, "hand": None, "held": False, "how": "up", "on": "at hood_pad:P2", "gap_mm": 0.0}
    d = {"name": "v", "on": False, "turned": 0.0, "asked": 360.0, "closing": True, "at": [0.493, -0.252, 0.948], "hand": "left", "of": of, "hands": [], "seat_mm": 49.0, "to_seat": [0.001, 0.043, 0.026], "tilt": 0.0,
         "seated": False, "laid": {"open_mm": 0.4, "wide_mm": 12.0, "on": "on hood_pad:P2"}}
    size = "(that hand is 0.4 mm open, the cap is 12 mm across), 49 mm from its seat"
    assert f": off, still on hood_pad:P2, the left hand closed on it but not gripping it as the thread counts it {size}" in NW._t_cap(dict(d, uncounted=True))
    assert f": off, still on hood_pad:P2, in the left hand's grip {size}" in NW._t_cap(d)
    up = NW._t_cap(dict(d, laid={"open_mm": 48.0, "wide_mm": 58.0, "on": ""}))
    assert ": off, in the left hand (that hand is 48 mm open, the cap is 58 mm across), 49 mm" in up and up.count("mm open") == 1
    assert ": off, in the left hand, 49 mm from its seat" in NW._t_cap(dict(d, laid=None))
    assert ": off, lies on hood_pad:P2, 49 mm from its seat" in NW._t_cap(dict(d, hand=None, laid=None, lies_on="on hood_pad:P2"))
    v = {"left": {"opening_m": 0.007, "holding": None, "gripped": "v_cap"}}
    from types import SimpleNamespace as NS
    s, old = NS(ad=NS(observe=lambda bs: {"hands": v}), bs=None), NW._on
    try:
        NW._on = lambda s_, n, w: ("on hood_pad:P2", 0.0)
        assert NW._laid(s, "v_cap", "left", 12.0) == {"open_mm": 7.0, "wide_mm": 12.0, "on": "on hood_pad:P2"}
        v["left"]["holding"] = "v_cap"
        assert NW._laid(s, "v_cap", "left", 12.0)["on"] == ""
    finally:
        NW._on = old
