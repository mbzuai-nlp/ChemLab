"""HOST2_HAND_PLACES, HOST2_STROKE_WHY, HOST2_TOOL_SHIFT, HOST2_GRIP_HANDLE: each 0 = as before, and what each says or does."""
import math
import types

import numpy as np
import pytest

from rua.host2 import step_session as SS
from rua.host2.labtask import nearstart as NS_
from rua.skills import _facts as F
from rua.skills import _now as NW
from rua.skills import _tool_words as TW

NS = types.SimpleNamespace
UP = (0.0, 0.0, 0.0, 1.0)
PIP = NS(spec={"parts": {"handle": ("box", (0.0, 0.0, 0.3375), (0.030, 0.026, 0.115)), "shaft": ("cyl", (0.0, 0.0, 0.2275), (0.010, 0.105))}})      # the lab's 10 mL pipette
SW = ("HOST2_HAND_PLACES", "HOST2_STROKE_WHY", "HOST2_TOOL_SHIFT", "HOST2_GRIP_HANDLE")


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k in SW:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda s, h: s.ad.observe(None)["hands"][h]["xyz"])


def test_all_off_by_default():
    assert not TW.places_on() and not TW.why_on() and not TW.shift_on()


# ------------------------------------------------------------------------------------------------ the lab's check in words
DRAW, REL = (1.0, 6.5), (-2.0, 20.0)


def test_a_draw_that_took_nothing_says_by_how_much():
    c = {"ok": False, "immersion_mm": -13.2, "radial_mm": 1.0, "r_in_mm": 7.0, "tilt_deg": 2.0}
    assert TW.off(c, "draw", "src", "the tip's end", DRAW)["why"] == ["13 mm above the liquid's surface"]
    assert TW.off(dict(c, immersion_mm=0.96), "draw", "src", "", DRAW)["why"] == ["only 0.9 mm under the liquid's surface (1 at least)"]
    assert TW.off(dict(c, immersion_mm=6.52), "draw", "src", "", DRAW)["why"] == ["6.6 mm under the liquid's surface (6.5 at most)"]
    assert TW.off(dict(c, immersion_mm=3.0, radial_mm=9.0, tilt_deg=9.0), "draw", "src", "", DRAW)["why"] == ["9.0 mm beside the middle of it (7 at most)", "the tool leaning 9 deg (8 at most)"]


def test_a_release_is_read_in_the_vessels_own_frame():
    c = {"ok": False, "work_local_mm": [0, 0, 0], "tilt_deg": 1.0, "container_tilted": {"inside": False, "frame_local_mm": [0.0, 8.0, 153.0], "container": "dst", "role": "receiver"}}
    assert TW.off(c, "release", "dst", "", REL, top_mm=150.0, r_mm=7.0)["why"] == ["3.0 mm above the rim (2 at most)", "8.0 mm beside the middle of its opening (7 at most)"]
    assert TW.off(dict(c, container_tilted=dict(c["container_tilted"], frame_local_mm=[0, 0, 120.0])), "release", "dst", "", REL, top_mm=150.0, r_mm=7.0)["why"] == ["30 mm below the rim (20 at most)"]


def test_a_fallen_vessel_is_named_and_an_upright_one_is_not():
    c = {"ok": False, "immersion_mm": 3.0, "radial_mm": 1.0, "r_in_mm": 7.0, "container_tilted": {"tilt_deg": 90.0, "retains_ml": 0.0, "needs_ml": 120.0}}
    o = TW.off(c, "draw", "src", "", DRAW)
    assert o["fallen"].startswith("src lies on its side (90 deg from upright)") and o["why"] == []
    assert TW.off(dict(c, container_tilted={"tilt_deg": 7.0, "retains_ml": 200.0, "needs_ml": 120.0, "inside": False}, immersion_mm=9.0), "draw", "src", "", DRAW)["fallen"] is None
    assert TW.off({"ok": True}, "draw", "src", "", DRAW) == {"ok": True, "why": [], "fallen": None}


def test_a_number_is_never_rounded_onto_its_limit():
    assert TW._over(20.04, 20.0) == "20.1" and TW._under(0.98, 1.0) == "0.9" and TW._over(20.6, 20.0) == "21"


# ------------------------------------------------------------------------------------------------ the target line
def line(now):
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "src", "to": "dst", "done": 0, "loads": 1, "spilled": False, "off_mm": 300.0,
         "ml": 5.0, "at": [0.4, -0.1, 1.0], "end": "the tip's end", "lean": {"deg": 1, "about": None},
         "next": {"what": "draw", "in": "src", "way": [0.0, 0.0, -0.01], "mouth": {"up_mm": -30.0, "off_mm": 0.0, "over": [0, 0, 0.04]}, "over": False, "hand_at": [0.4, -0.1, 1.31], "hand_ypr": None}}
    if now is not None:
        d["next"]["now"] = now
    return NW._t_tool(d)


def test_the_line_says_whether_the_tip_is_in_the_place():
    assert "it is there with the right hand at [0.400, -0.100, 1.310]" in line(None) and "draw place:" not in line(None)
    t = line({"ok": False, "why": ["only 0.4 mm under the liquid's surface (1 at least)"], "fallen": None})
    assert "it comes there with the right hand at [0.400, -0.100, 1.310]" in t and "not in the draw place: only 0.4 mm under the liquid's surface (1 at least)" in t and "it is there" not in t
    assert "; that is in the draw place" in line({"ok": True, "why": [], "fallen": None})


def test_no_place_in_a_vessel_that_lies():
    t = line({"ok": False, "why": [], "fallen": "src lies on its side (90 deg from upright)"})
    assert "src lies on its side" in t and "hand at" not in t and "middle of the draw place" not in t


# ------------------------------------------------------------------------------------------------ the hand's places in the facts
def sess(xyz=(0.40, -0.10, 1.19)):
    ad = NS(observe=lambda _b: {"hands": {"right": {"quat_xyzw": list(UP), "xyz": list(xyz)}}})
    return NS(ad=ad, bs=NS(hand_pose=lambda h: (np.asarray(xyz, float), np.eye(3))), inner=None, reward_mem={})


def test_the_places_are_the_hands(monkeypatch):
    s = sess()
    ph = lambda n, c: NS(name=n, holder=NS(cid=c))      # noqa: E731
    tu = NS(name="pip", tool=PIP, strokes=1, plans=[NS(phases=(ph("aspirate", "src"), ph("dispense", "dst")))])
    goal = {"src": (0.50, 0.0, 0.95), "dst": (0.60, 0.2, 0.98)}
    monkeypatch.setattr(F, "_tool_place", lambda _s, _t, p, *a: ("", np.array(goal[p.holder.cid])))
    monkeypatch.setattr(F, "over_opening", lambda _s, _t, p: np.array(goal[p.holder.cid]) + [0, 0, 0.05])
    H = TW.held(s, tu, "right", (0.40, -0.10, 1.32), (0.40, -0.10, 1.00), (0.0, 0.0, 1.0))
    assert TW.grip_words(tu, H) == "; the right hand holds it 190 mm above that, at its shaft"
    ways = []
    t = TW.places_line(s, tu, H, "the tip's end", ways)
    assert "over the opening of src, 10 mm above its rim: [0.500, 0.000, 1.190]" in t and "in the draw place in src: [0.500, 0.000, 1.140]" in t
    assert "in the release place in dst: [0.600, 0.200, 1.170]" in t and "held place" not in t and "ypr" not in t
    assert len(ways) == 4 and np.allclose(ways[1][1], (0.5, 0.0, 1.14))
    # 2: without the draw place of the first vessel (the [target] line of turn 0 has it), everything else the same
    monkeypatch.setenv("HOST2_HAND_PLACES", "2")
    t = TW.places_line(s, tu, H, "the tip's end", [])
    assert TW.places_on() and "in src" not in t and "over the opening of dst, 10 mm above its rim: [" in t and "in the release place in dst: [0.600, 0.200, 1.170]" in t


# ------------------------------------------------------------------------------------------------ the tool in the hand
def test_a_tool_that_gave_way_is_named():
    a, b = {"hand": "left", "name": "pip", "tip": np.zeros(3)}, {"hand": "left", "name": "pip", "tip": np.array([0.0, 0.0072, 0.0])}
    assert TW.shifted(a, b) == {"name": "pip", "hand": "left", "mm": 7.2}
    assert TW.shifted(a, dict(b, tip=np.array([0.0, 0.002, 0.0]))) is None and TW.shifted(a, None) is None and TW.shifted(a, dict(b, hand="right")) is None
    assert "pip gave way in the left hand: its tip's end is 7 mm from where that hand would have it" in TW.shift_words({"tool_shift": TW.shifted(a, b)}) and TW.shift_words({}) == ""


# ------------------------------------------------------------------------------------------------ the helper's grip
def test_the_helper_holds_the_handle(monkeypatch):
    G = [{"id": "low", "turn_no": 0, "tool": {"xyz": [0, 0, 0.19]}}, {"id": "high", "turn_no": 0, "tool": {"xyz": [0, 0, 0.323]}}]
    assert NS_.on_the_handle(G, PIP) is G
    monkeypatch.setenv("HOST2_GRIP_HANDLE", "1")
    assert [(g["id"], g["turn_no"]) for g in NS_.on_the_handle(G, PIP)] == [("low", 1), ("high", 0)]
    assert NS_.on_the_handle(G, NS(spec={})) is G                       # a spatula has no handle
    monkeypatch.setenv("HOST2_GRIP_HANDLE", "2")
    assert [g["id"] for g in NS_.on_the_handle(G, PIP)] == ["high"]


def test_the_side_the_stand_is_open_on(monkeypatch):
    d = {"kind": "tool", "name": "pip", "verb": "pipette", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "src", "to": "dst", "done": 1, "loads": 1, "spilled": False, "off_mm": 300.0,
         "ml": 5.0, "at": [0.4, -0.1, 1.0], "end": "the tip's end", "lean": {"deg": 1, "about": None}, "next": {"what": "back", "way": [0.1, 0.2, -0.05], "hand_at": [0.75, 0.29, 1.27], "hand_ypr": None}}
    assert "open only" not in NW._t_tool(d)
    d["next"]["open"] = "[-1.0, 0.0, 0.0] (back)"
    assert "; the stand is open only towards [-1.0, 0.0, 0.0] (back); the tool is in its place with the right hand at [0.750, 0.290, 1.270]" in NW._t_tool(d)
    monkeypatch.setattr(F, "stand_line", lambda *a: "The stand s is round it from z 1.0 to 1.1 and carries it there; the shaft can leave it only towards [-1.0, 0.0, 0.0] (back; back = toward the robot); beside it stand x.")
    s = sess()
    s.inner = NS(_dock_pose=lambda n: ((0, 0, 1), UP))
    tu = NS(name="pip", tool=NS(tcp_local=(0, 0, 0.3), work_local=(0, 0, 0)))
    from rua.isaac import observe as OB
    monkeypatch.setattr(OB, "qmat", lambda q: np.eye(3), raising=False)
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    assert TW.stand_open(s, tu) == "[-1.0, 0.0, 0.0] (back)" and len(s.reward_mem) == 1
    monkeypatch.setattr(F, "at", lambda _s, p: [-float(p[0]), -float(p[1]), float(p[2])])             # the robot turned round: measured anew, not taken from memory
    assert TW.stand_open(s, tu) and len(s.reward_mem) == 2


def _stand(monkeypatch, blocked):
    """A stand open to the robot (back); blocked(mm out of the place) -> move()'s answer there."""
    s = sess()
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: [0.40, -0.10, 1.19])
    s.ad.would = lambda _b, h, p, R: blocked(round(1e3 * (0.75 - float(p[0]))))
    n = {"what": "back", "open": "[-1.0, 0.0, 0.0] (back)", "hand_at": [0.75, 0.29, 1.27], "hand_ypr": None}
    n["ways"] = TW.stand_ways(s, NS(name="pip"), "right", n)
    return n


def test_the_place_in_the_stand_that_does_not_fit_says_where_the_hand_does(monkeypatch):
    n = _stand(monkeypatch, lambda mm: {"free": mm >= 8, "why": "goal_inside", "part": "held tool", "thing": "tool_stand_x", "mm": 5.4})
    t = TW.stand_words(n, "right")
    assert t == "; there the held tool would be 5 mm inside tool_stand_x; 10 mm out of it on the open side it stands clear: the right hand at [0.740, 0.290, 1.270]; 60 mm out on the open side, before the opening: the right hand at [0.690, 0.290, 1.270]"


def test_a_place_that_fits_only_gets_the_one_before_the_opening(monkeypatch):
    t = TW.stand_words(_stand(monkeypatch, lambda mm: {"free": mm != 60, "why": "goal_inside", "part": "palm", "thing": "x", "mm": 3}), "right")
    assert t == "; 80 mm out on the open side, before the opening: the right hand at [0.670, 0.290, 1.270]"


def test_nothing_is_named_that_does_not_stand_clear(monkeypatch):
    n = _stand(monkeypatch, lambda mm: {"free": False, "why": "ik", "part": None, "thing": None, "mm": 144})
    assert TW.stand_words(n, "right") == "; that place is out of the arm's reach by 144 mm" and n["ways"]["short"] is None and n["ways"]["front"] is None
    assert TW.stand_ways(sess(), NS(name="pip"), "right", {"hand_at": [0.7, 0.2, 1.2], "open": None}) is None


def test_the_amount_is_the_one_asked_not_the_pipettes_error(monkeypatch):
    s = NS(step={"instruction": "Pipette 9 mL from a into b.", "plan": {"asked_m3": 9e-06, "volume_m3": 8.9741e-06}}, ctx={})
    monkeypatch.setenv("HOST2_STROKE_WHY", "0")
    assert NW.asked_ml(s) == 8.9741
    monkeypatch.setenv("HOST2_STROKE_WHY", "1")
    assert NW.asked_ml(s) == 9.0
    s.step["plan"].pop("asked_m3")
    assert NW.asked_ml(s) == 8.9741


def _capped(monkeypatch, on, cap=None, tilt=0.0):
    """A pipette whose tip's end stands at the origin; cap: the middle of the vessel's loose cap (half sizes 20, 20, 9 mm)."""
    import rua.skills._reward as RW
    monkeypatch.setattr(RW, "item_box", lambda inner, n: None if cap is None else (np.asarray(cap, float), np.eye(3), np.array([0.02, 0.02, 0.009])))
    inner = NS(scene=NS(containers={"bottle": "c7"}), cap_on=lambda n: on)
    return NS(inner=inner, verb="pipette", done_strokes=0, tool_now=lambda: ((0, 0, 0.3), (0.0, 0.0, 0.0), (math.sin(tilt), 0.0, math.cos(tilt)), None))


def test_a_closed_vessel_gives_nothing_to_a_tip(monkeypatch, capsys):
    ph = NS(holder=NS(cid="bottle"))
    assert TW.shut(_capped(monkeypatch, True), ph) == "the cap of bottle is on it"
    assert "lies loose on it" in TW.shut(_capped(monkeypatch, False, (0.005, 0.0, 0.08)), ph)
    for cap in ((0.017, 0.0, 0.08), (0.3, 0.0, -0.05), (0.0, 0.0, -0.05), None):      # beside the opening, on the bench, under the tip, no body
        assert TW.shut(_capped(monkeypatch, False, cap), ph) == ""
    assert TW.shut(_capped(monkeypatch, None, None), NS(holder=NS(cid="parr_4591_vessel"))) == ""
    assert "tip_closed" not in capsys.readouterr().out                                 # none of these was a fault swallowed


def test_the_words_name_the_cap_not_the_place(monkeypatch):
    ev = {"event": "draw", "ok": False, "check": {"ok": False, "shut": "the cap of bottle is on it"}, "effect": "not at the source's work point: nothing taken"}
    assert TW.effect(NS(verb="pipette"), ev) == ": the cap of bottle is on it"


def test_a_stroke_through_a_cap_counts_only_with_the_switch_off(monkeypatch):
    from rua.isaac import tool_rua as TR
    cls = next(c for c in vars(TR).values() if isinstance(c, type) and hasattr(c, "actuate") and hasattr(c, "ext_strokes"))
    for v, want in (("0", "loaded"), ("1", "not at the source's work point: nothing taken")):
        monkeypatch.setenv("HOST2_TIP_CLOSED", v)
        t = _capped(monkeypatch, True)
        t.inner.held = lambda n: True
        t.inner._work_check = lambda *a: {"ok": True}
        t.__dict__.update(error=None, name="p", ever_held=True, strokes=1, loaded=False, events=[], spilled=0, tool=None, full={}, phase=lambda k, w: NS(name="aspirate", holder=NS(cid="bottle")))
        own = t.inner._work_check
        with TW.only_open(t):
            assert cls.actuate(t, "p", "draw")["tool_loaded"] is (v == "0")
        assert t.inner._work_check is own                                              # nothing is left in the scene
        assert t.events[-1]["effect"] == want


def _two_places(monkeypatch, robot=(0.0, 0.0)):
    monkeypatch.setattr(F, "at", lambda _s, p: [float(p[0]) - robot[0], float(p[1]) - robot[1], float(p[2])])
    monkeypatch.setattr(F, "over_opening", lambda s, tu, ph: ph.p)
    st = {"parr_4591": {"origin_xy": (0.0, 0.0), "direction_xy": (0.0, -1.0), "u_range": (-0.5, 0.5)}, "pads_fume_hood": {"origin_xy": (-12.0, -12.0), "direction_xy": (0.0, 1.0), "u_range": (-0.5, 0.5)}}
    ph = lambda cid, *p: NS(holder=NS(cid=cid), p=p)      # noqa: E731
    tu = NS(name="tool_pipette_fume_hood", plans=[NS(phases=[ph("parr_4591_vessel", 0.4, 0.5, 1.1), ph("vial_1", -12.4, -12.2, 1.0)])])
    return NS(bs=NS(stations=st), step={"stations": ["parr_4591", "pads_fume_hood"]}), tu


def test_what_stands_at_another_station_is_told_by_it(monkeypatch):
    s, tu = _two_places(monkeypatch)
    w = TW.far_line(s, tu, (-12.1, -12.0, 1.275))
    assert w == ("tool_pipette_fume_hood is 17.0 m from the robot, at the station pads_fume_hood; vial_1 is 17.4 m from the robot, at the station pads_fume_hood: a move goes no farther than 1.5 m from "
                 "where the robot stands.")
    assert TW.far_line(s, NS(name="t", plans=[NS(phases=tu.plans[0].phases[:1])]), (0.6, 0.2, 1.2)) is None


def test_a_place_at_none_of_the_steps_stations_gets_no_station(monkeypatch):
    s, _tu = _two_places(monkeypatch)
    assert TW.far_of(s, (9.0, 0.0, 1.0)) == {"m": 9.0, "at": None}


def test_the_target_line_names_no_place_of_the_hand_for_a_tool_far_away():
    d = {"name": "p", "verb": "pipette", "hand": None, "held": False, "docked": True, "loaded": False, "from": "a", "to": "b", "done": 0, "loads": 1, "spilled": False, "off_mm": 0.0, "ml": 1.0,
         "at": [-12.0, -12.0, 1.0], "end": "the tip's end", "grip_at": [-12.118, -12.02, 1.275], "hands": [], "grip_far": {"m": 17.1, "at": "pads_fume_hood"}}
    w = NW._t_tool(d)
    assert "-12.118" not in w and "it is 17.1 m from the robot, at the station pads_fume_hood: a move goes no farther than 1.5 m" in w
    assert "its held place at [-12.118, -12.020, 1.275]" in NW._t_tool(dict(d, grip_far=None))


def _way(monkeypatch, tip_z, src_rim, dst_rim, room=lambda *a, **k: ""):
    """Tip over / in A at the origin, B 204 mm further left; the hand 300 mm above the tip."""
    from rua.skills.pipette import reward as PR
    rim = {"A": src_rim, "B": dst_rim}
    monkeypatch.setattr(NW, "_mouth", lambda s, tu, ph, w: {"up_mm": 1e3 * (tip_z - rim[ph.holder.cid]), "off_mm": 0.0 if ph.holder.cid == "A" else 190.0,
                                                            "over": [0.0, 0.0 if ph.holder.cid == "A" else 0.204, rim[ph.holder.cid] + 0.010 - tip_z]})
    monkeypatch.setattr(PR, "work_target", lambda inner, ph: None)
    monkeypatch.setattr(PR, "opening", lambda tu, ph, g: (rim[ph.holder.cid], 0.019))
    monkeypatch.setattr(TW, "no_room", room)
    a, b, g, tip = NS(holder=NS(cid="A")), NS(holder=NS(cid="B")), [0.0, 0.0, tip_z + 0.3], [0.0, 0.0, tip_z]
    n = {"in": "B", "what": "release", "over": True, "mouth": NW._mouth(None, None, b, None), "hand_at": [0.0, 0.204, dst_rim + 0.310], "in_at": [0.0, 0.204, dst_rim + 0.291], "hand_ypr": None}
    n["cross"] = TW.way_over(NS(inner=None), NS(name="p"), "left", n, a, g, tip, None)
    return n


def test_the_way_out_of_a_high_bottle_is_three_places(monkeypatch):
    n = _way(monkeypatch, 1.16, 1.224, 1.032)                         # the next rim 192 mm lower, 204 mm away
    c = n["cross"]
    assert c["out"] == [0.0, 0.0, 1.534] and c["across"] == [0.0, 0.204, 1.534] and c["over"] == [0.0, 0.204, 1.342] and c["through"]
    w = TW.way_words({"hand": "left", "end": "the tip's end"}, n)
    assert w == ("; the tip's end is in A, 64 mm below its rim; the left hand's places on the way from A to B, turned as now: [0.000, 0.000, 1.534] straight up, the tip's end 10 mm above the rim of A; "
                 "[0.000, 0.204, 1.534] level from there, over the middle of the opening of B; [0.000, 0.204, 1.342] 192 mm straight down from there, 10 mm above the rim of B; "
                 "[0.000, 0.204, 1.323] in the release place; a straight line from the first to the one 10 mm above the rim of B goes through the rim of A")


def test_the_way_to_a_higher_vessel_goes_up_to_its_height_first(monkeypatch):
    n = _way(monkeypatch, 1.0, 1.05, 1.20)
    c = n["cross"]
    assert c["out"] == [0.0, 0.0, 1.51] and c["across"] is None and c["over"] == [0.0, 0.204, 1.51] and not c["through"]
    assert "160 mm above the rim of A" in TW.way_words({"hand": "left", "end": "the tip's end"}, n)


def test_once_it_is_out_only_the_rest_is_named_and_a_blocked_place_says_so(monkeypatch):
    n = _way(monkeypatch, 1.234, 1.224, 1.032, room=lambda s, H, name, p, ypr, sure: "there the palm would be 12 mm inside hood" if p[2] < 1.4 else "")
    w = TW.way_words({"hand": "left", "end": "the tip's end"}, n)
    assert n["cross"]["out"] is None and "straight up" not in w and "level with where it is now" in w and "10 mm above the rim of B (there the palm would be 12 mm inside hood)" in w
    assert "a straight line from the place it is at to the one" in w


def test_the_target_line_has_the_three_places_once(monkeypatch):
    n = dict(_way(monkeypatch, 1.16, 1.224, 1.032), way=[0.0, 0.204, -0.137], words=True, still={"in": "A", "down_mm": 64.0, "hand_at": [0.0, 0.0, 1.534]}, room=None, now=None)
    d = {"name": "p", "verb": "pipette", "hand": "left", "held": True, "docked": False, "loaded": True, "from": "A", "to": "B", "done": 0, "loads": 1, "spilled": False, "off_mm": 400.0, "ml": 10.0,
         "at": [0.0, 0.0, 1.16], "end": "the tip's end", "next": n}
    w = NW._t_tool(d)
    assert w.count("1.534]") == 2 and w.count("1.342]") == 1 and w.count("1.323]") == 1 and "still in" not in w
    old = NW._t_tool(dict(d, next=dict(n, cross=None)))
    assert "still in A" in old and "1.342]" in old


def test_a_stand_with_no_clear_place_near_it_says_so():
    i = {"why": "goal_inside", "part": "held tool", "mm": 7.0, "thing": "tool_stand"}
    w = TW.stand_words({"ways": {"inside": i, "short": None, "front": None}}, "left")
    assert w.endswith("; turned as now and from where the robot stands it does not stand clear 5 to 20 mm or 60 to 120 mm out of it on the open side either")
    assert "either" not in TW.stand_words({"ways": {"inside": i, "short": [10, [0.1, 0.2, 1.0]], "front": None}}, "left")


def _lab(monkeypatch, src, dst, hood=(15.55, 1.325), yaw=-90.0, unit="esco_efa5uduvw"):
    """A hood whose front looks along -x of the world (yaw -90 deg: its own -y), a source and a target."""
    a = np.radians(yaw) / 2
    P = {unit: [*hood, 0.9, 0.0, 0.0, np.sin(a), np.cos(a)], "o_src": [*src, 0.9, 0, 0, 0, 1], "o_dst": [*dst, 0.9, 0, 0, 0, 1]}
    monkeypatch.setattr(NS_, "_pose", lambda _i, n: np.array(P[n], float))
    inner = NS(env=NS(scene=NS(articulations={unit: 1})), scene=NS(containers={"src": "o_src", "dst": "o_dst"}))
    return NS_.under_a_sash(inner, NS(src="src", dst="dst"))


def test_under_a_sash_the_helper_goes_back_to_the_shaft(monkeypatch):
    G = [{"id": "low", "turn_no": 0, "tool": {"xyz": [0, 0, 0.19]}}, {"id": "high", "turn_no": 0, "tool": {"xyz": [0, 0, 0.323]}}]
    inside, bench = (15.27, 1.175), (12.0, 1.3)                          # hood_pad:P1 of lab 4: 0.28 m before the hood's middle, 0.15 m to its side
    monkeypatch.setenv("HOST2_GRIP_HANDLE", "1")
    assert _lab(monkeypatch, inside, bench) == "esco_efa5uduvw" and _lab(monkeypatch, bench, inside) == "esco_efa5uduvw"
    assert _lab(monkeypatch, bench, bench) is None and _lab(monkeypatch, (14.95, 1.3), bench) is None          # on a bench; before the hood, outside its sash
    assert _lab(monkeypatch, (15.55, 2.2), bench) is None                                                       # beside the hood
    assert _lab(monkeypatch, inside, bench, unit="another_hood") is None                                        # lab 5's has no such sash
    assert [(g["id"], g["turn_no"]) for g in NS_.on_the_handle(G, PIP, "esco_efa5uduvw")] == [("low", 0), ("high", 1)]
    assert [(g["id"], g["turn_no"]) for g in NS_.on_the_handle(G, PIP, None)] == [("low", 1), ("high", 0)]
    assert NS_.on_the_handle(G[1:], PIP, "esco_efa5uduvw") == G[1:]                                             # the 1 mL and 200 uL have no grip on the shaft: as before
    monkeypatch.setenv("HOST2_GRIP_HANDLE", "0")
    assert _lab(monkeypatch, inside, bench) is None and NS_.on_the_handle(G, PIP, None) is G
