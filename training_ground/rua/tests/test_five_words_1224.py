"""five wordings, each with the step of run6 at which it was found (first messages read as a stranger; made without a room)."""
from types import SimpleNamespace as NS

import pytest

from rua.host2 import first_text as FT
from rua.skills import _facts as F, _near_ways as NW, _open_now as ON, _plain as PL, _seat_axis as SA, _shoulder as SH, _tool_words as TW, _way_first as WF

STOP = "on the straight way in from there the end of the right thumb would meet cytiva_nanoassemblrignite 23 mm before the end"


def port(stop, **k):
    """PLGA k 98 as run6 recorded it (the syringe on its way to the Ignite's port)."""
    r = {"deg": 89.0, "beside": 210.0, "short": 475.1, "port": {"across": 1.5, "short": 2.4, "past": 1.0, "deg": 5.0},
         "hand": {"ypr": [96.0, 10.5, -21.6], "at": [0.5904, 0.102, 1.2422], "out": [0.5327, 0.102, 1.2257], "stop": stop}}
    return {"hand": "right", "place": {"axis_seat": {**r, **k}}}


def test_the_port_that_is_not_reached_is_not_called_reached(monkeypatch):
    """PLGA k 98: "the thumb would meet the Ignite 23 mm before the end; the straight way .. ends with the hand at .., where it is seated"."""
    monkeypatch.setenv("HOST2_SEAT_AXIS", "2")
    t = SA.text(port(STOP))
    assert f"60 mm out, but {STOP}; the straight way from there on along the axis, turned the same, would end with the hand at [0.5904, 0.1020, 1.2422], where it would be seated; on a way" in t
    assert "is seated" not in t and " ends with" not in t
    free = SA.text(port(None))
    assert "60 mm out; the straight way from there on along the axis, turned the same, ends with the hand at [0.5904, 0.1020, 1.2422], where it is seated; on a way" in free
    on_it = SA.text(port(STOP, deg=0.6, beside=0.9, short=30.0))
    assert "it would be seated with the right hand at [0.5904, 0.1020, 1.2422], but on that way the end of the right thumb would meet cytiva_nanoassemblrignite 23 mm before the end" in on_it and "from there" not in on_it
    assert "would" not in SA.text(port(STOP, deg=0.6, beside=0.9, short=15.0))                    # farther in than the place told: it lies behind the hand
    assert "it would be seated" in SA.text(port(STOP.replace(" 23 mm before the end", ""), deg=0.6, beside=0.9, short=15.0))
    assert "it is seated with the right hand at [0.5904, 0.1020, 1.2422]" in SA.text(port("that is out of the arm's reach by 40 mm", deg=0.6, beside=0.9, short=30.0))      # that was of the place 60 mm out


def test_the_farthest_x_names_the_pitch_that_grips(monkeypatch):
    """Parr k 171 (uncap), calcination k 176 (recap): "At no height: .. fingers forward, palm down", then "only the ways in which thumb and finger meet its side: left hand 0.93 palm right, 0.93 palm down"."""
    monkeypatch.setenv("HOST2_PLAIN_FACTS", "1")
    monkeypatch.setattr(F, "reach_table", lambda s: {})
    monkeypatch.setattr(F, "grip_point", lambda s: None)
    monkeypatch.setattr(F, "at", lambda s, p: tuple(p))
    monkeypatch.setattr(F, "lowered", lambda s: (0.0, None))
    monkeypatch.setattr(F, "reach_grip", lambda tab, k, y, z, g, what="max_x_m": 0.93 if what == "max_x_m" else 0.2)
    monkeypatch.setattr(F, "way_here", lambda s, h, k, p, g: F.WAY_SAY[k][h])
    s = NS(ad=NS(front_x=0.27))
    got = ["fingers forward, palm left or right", "fingers forward, palm down with pitch_deg 15", "fingers forward, palm down with pitch_deg 25"]
    names = tuple(k for k, _n in F.WAYS if k != "fingers_down")
    line = FT._short(F.reach_line(s, (0.62, 0.0, 1.1), "the cap", True, PL.kinds(names, got, F.LOW_WORDS["palm down"])))
    assert "left hand 0.93 palm right, 0.93 palm down (pitch_deg 15 to 25); right hand 0.93 palm left, 0.93 palm down (pitch_deg 15 to 25): within reach of the left hand (fingers forward with palm right or palm down (pitch_deg 15 to 25))" in line
    level = FT._short(F.reach_line(s, (0.62, 0.0, 1.1), "the cap", True, PL.kinds(names, got + ["fingers forward, palm down"], F.LOW_WORDS["palm down"])))
    assert "left hand 0.93 palm right, 0.93 palm down; right hand 0.93 palm left, 0.93 palm down: within reach" in level and "pitch_deg" not in level and "both fingers forward" not in level
    monkeypatch.setenv("HOST2_PLAIN_FACTS", "0")
    assert FT._short(F.reach_line(s, (0.62, 0.0, 1.1), "the cap", True, PL.kinds(names, got, F.LOW_WORDS["palm down"]))) == level


def test_the_rooms_shapes_have_one_name(monkeypatch):
    """1,281 of run6's 1,980 first messages say "a fixed part of the room", none "the room's bench, wall or shelf"; the desiccator goes by its name in the other lines (calcination k 213)."""
    for k in ("PLAIN_FACTS", "ONE_WORD", "TOLD_PLAIN", "ROOM_LOOSE"):
        monkeypatch.setenv(f"HOST2_{k}", "1")
    assert PL.thing("L6Room_l6_room") == PL.thing("L6Room_l6_room/L6") == "a fixed part of the room"
    assert PL.thing("L6Room_l6_room/L6/desiccator_a2") == "desiccator_a2" and PL.thing("beaker_100ml_1") == "beaker_100ml_1"
    n = {"home": {"thing": "L6Room_l6_room", "past": [0.1, 0.2, 1.3], "out": None}}
    assert "past a fixed part of the room (lower" in TW.home_words(n)
    w = WF.words({"hand": "right"}, {"first_way": {"thing": "L6Room_l6_room/L6", "out": None, "level": [0.556, 0.103, 1.47], "drop_mm": 54}})
    assert w.startswith("; a fixed part of the room stands in the straight way there; over it")
    monkeypatch.setenv("HOST2_PLAIN_FACTS", "0")
    assert PL.thing("L6Room_l6_room") == "L6Room_l6_room"


def test_as_open_as_now_names_the_list_it_is_of(monkeypatch):
    """Acetanilide k 252 (swirl): one bullet, two lists; the hand as open as it is (177 mm) fits in the first (round the body) and in none of the second (round the 39 mm neck)."""
    monkeypatch.setenv("HOST2_OPEN_NOW", "1")
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "shape_points", lambda s: {"open": [0.0, 0.0, 0.0], "tip": [0.0, 0.0, 0.0]})
    H = {h: {"shape": "open", "opening_mm": 177.0, "holding": None, "xyz": [0, 0, 0], "quat_xyzw": [0, 0, 0, 1]} for h in ("left", "right")}
    s = NS(bs=None, ad=NS(observe=lambda bs: {"hands": H}, stands_so=lambda *a: {"room": a[1] == "right" and right[0]}))
    d, w = {"n": "e", "base": [0.5, 0.1, 0.964], "top": [0.5, 0.1, 1.062]}, [(0, (0.0, 15.0, 0.0), "tip", 1.05, [0.05])]
    right = [False]
    assert ON.said(s, d, [("left", w), ("right", w)], " on that 39 mm part") == " As open as both hands are now (177 mm) neither stands clear in any of these ways on that 39 mm part."
    assert ON.said(s, d, [("left", w), ("right", w)]).endswith("in any of these ways.")
    right[0] = True
    assert ON.said(s, d, [("left", w), ("right", w)], " on that 39 mm part") == " As open as it is now (177 mm) the left hand stands clear in none of its ways on that 39 mm part."


@pytest.mark.parametrize("beside, there, word", [(False, True, "may end"), (False, False, "ends")])
def test_a_side_that_may_end_on_the_cap(monkeypatch, beside, there, word):
    """At the place itself both sides meet the bottle, 5 mm beside it one of them its cap: 4 of 5 recorded closings of that kind had both on the bottle (run5, run6): "may end"."""
    monkeypatch.setenv("HOST2_CAP_SHOULDER", "1")
    monkeypatch.setenv("HOST2_WAYS_UP", "1")
    from rua.bodies.unitree_g1d_dex3 import closing as C, parts_met as PM
    monkeypatch.setattr(NW, "up_on", lambda: True)
    monkeypatch.setattr(F, "at", lambda s, p: tuple(p))
    monkeypatch.setattr(SH, "outline", lambda *a: ((46.0, 0.0, 168.0), (18.5, 168.0, 205.0)))
    monkeypatch.setattr(PM, "both_on_glass", lambda *a: ((there,), (beside,)))
    d = {"n": "waste_aq_recryst", "r": 0.046, "base": (0.6, 0.0, 0.9), "top": (0.6, 0.0, 1.12), "cap": {"on": True, "r": 0.021, "lo": (0.6, 0.0, 1.105), "hi": (0.6, 0.0, 1.124)}}
    f = NW.on_thing(NS(step={"verb_class": "pick"}), d, C, "left")
    level, side = (0.0, 0.0, 0.0), (0.0, 0.0, -90.0)
    assert f("pinch", level, 1.08) is False                                                       # which holds are named is chosen as before
    ok = f("pinch", level, 1.08, told=True)
    assert SH.on_cap("waste_aq_recryst", {"left": [("w", ok)]}) == f" There one side of the closing hand {word} on the cap of waste_aq_recryst, not on waste_aq_recryst."
    assert f("pinch", side, 1.08, told=True) is there                                              # the palm to the side: that place alone, as before


def test_sure_and_possible_are_said_apart(monkeypatch):
    monkeypatch.setenv("HOST2_CAP_SHOULDER", "1")
    t = SH.on_cap("b", {"left": [("v", False), ("w", "may"), ("u", True)], "right": [("w", "may")]})
    assert t == " With v one side of the closing hand ends on the cap of b, not on b. With w one side of the closing hand may end on the cap of b, not on b."
    assert SH.on_cap("b", {"left": [("v", "may")], "right": [("w", "may")]}).startswith(" In each of these one side of the closing hand may end")
