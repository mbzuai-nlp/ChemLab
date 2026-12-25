"""HOST2_GRIP_ORDER: how far apart in height thumb and finger touch a pick's thing in the holds with room, the most level first, and the count of this thing and this hold behind a closing.  No simulator."""
import re
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as G1
from rua.host2 import grip_slant as GS
from rua.host2 import hand_words as HW
from rua.host2 import left_behind as LB
from rua.skills import _facts as F
from rua.skills import _grip_order as GO

SIDE, DOWN, P15, P45 = GO.SIDE, GO.DOWN, GO.P15, GO.P45


def thing(wide, tall, rooms=(), **k):
    return {**dict(n="x_1", r=wide / 2e3, h=tall / 1e3, tilt=0.0, held=False, spec={}, cap=None, base=np.array([0.5, 0.2, 0.9]), top=np.array([0.5, 0.2, 0.9 + tall / 1e3]),
                   _lows={q: 0.9 + 0.5 * tall / 1e3 for q in rooms}), **k}


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv("HOST2_GRIP_ORDER", "1")
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda sess: G1)
    return types.SimpleNamespace(step={"verb_class": "pick"})


TUBE = [("tip", P15), ("nip", P15), ("nip", SIDE), ("tip", SIDE), ("nip", DOWN), ("tip", DOWN)]


def named(s):
    """[(mm, shape, way)] as the sentence names them"""
    return [(int(v), k, w) for k, w, v in re.findall(r"(\w+) with (?:the )?(palm left or right|pitch_deg \d+): (\d+) mm", s)]


def holds(s):
    return [x[1:] for x in named(s)]


def test_off_every_word_as_before(monkeypatch, lab):
    monkeypatch.delenv("HOST2_GRIP_ORDER")
    assert GO.behind(lab, "x_1", thing(17, 110, TUBE), "as it was.") == "as it was." and GO.own(lab, {"hand": "left"}, "x_1") is None


def test_the_most_level_first_with_its_mm_and_no_count(lab):
    s = GO.behind(lab, "x_1", thing(17, 110, TUBE), "L.")
    assert s.startswith("L. With the hand closed on its wall, thumb and finger touch it at heights this far apart (the holds with room here that bring both onto the wall): ")
    n = named(s)
    assert len(n) == 6 and [x[0] for x in n] == sorted(x[0] for x in n) and n[-1][1:] == ("tip", "pitch_deg 0") and n[-1][0] > 25 and n[-2][1:] == ("nip", "pitch_deg 0")
    assert max(x[0] for x in n[:4]) <= 8 and not re.search(r"\d+ of \d+|lost|kept|earlier|record", s)


@pytest.mark.parametrize("wide,tall", [(5, 178), (12, 30), (17, 110), (23, 75), (28, 58), (30, 104), (34, 92)])
def test_the_numbers_are_the_hands_own(lab, wide, tall):
    from rua.skills import _apart_grip as AG

    back = {v: k for k, v in GO.WORDS.items()}
    ways = {w: (p, r) for w, p, r in G1.WAYS}
    n = named(GO.behind(lab, "x_1", thing(wide, tall, TUBE), "L."))
    assert len(n) >= 2 and [x[0] for x in n] == sorted(x[0] for x in n)
    for v, shape, w in n:
        assert v == round(abs(AG.apart(G1, shape, G1.up_in_hand(*ways[back[w]]), wide)))


def test_a_hold_without_room_is_not_named(lab):
    s = GO.behind(lab, "x_1", thing(17, 110, [q for q in TUBE if q[1] != P15]), "L.")
    assert len(named(s)) == 4 and "pitch_deg 15" not in s
    high = thing(17, 110, TUBE)
    high["_lows"][("tip", P15)] = float(high["top"][2]) + 0.004                                    # its lowest height is over the thing's top
    assert ("tip", "pitch_deg 15") not in holds(GO.behind(lab, "x_1", high, "L."))
    high["_lows"][("tip", P15)] = float(high["top"][2]) - 0.003                                    # under the top, but the thumb or the finger then closes over it
    assert ("tip", "pitch_deg 15") not in holds(GO.behind(lab, "x_1", high, "L."))
    assert GO.behind(lab, "x_1", thing(17, 110, TUBE[:1]), "L.") == "L."                            # one hold: nothing to compare


def test_a_cap_on_it_the_heights_are_those_of_the_glass(lab):
    d = thing(17, 110, TUBE)
    top = float(d["top"][2])
    d["cap"] = {"on": True, "lo": np.array([0.5, 0.2, top - 0.02]), "hi": d["top"], "r": 0.0095}
    d["_lows"] = {q: top - 0.025 for q in TUBE}                                                     # room for the hand from 5 mm under the cap's edge on: a digit then presses on the cap
    s = GO.behind(lab, "x_1", d, "L.")
    d["_lows"] = {q: top - 0.07 for q in TUBE}
    assert len(named(GO.behind(lab, "x_1", d, "L."))) > len(named(s))


def test_two_fingers_wider_apart_than_the_thing_are_not_named(lab):
    assert "pinch" not in GO.behind(lab, "x_1", thing(23, 75, TUBE + [("pinch", SIDE), ("power", SIDE)]), "L.")
    assert ("pinch", "palm left or right") in holds(GO.behind(lab, "x_1", thing(34, 92, TUBE + [("pinch", SIDE)]), "L."))
    assert GO.behind(lab, "x_1", thing(56, 100, [("power", SIDE), ("pinch", SIDE)]), "L.") == "L."
    assert GO.behind(lab, "x_1", thing(45, 36, [("tip", P15), ("tip", P45)]), "L.") == "L."         # a crucible: wider than high


@pytest.mark.parametrize("why", ["held", "leans", "square", "verb", "gas cell", "flask"])
def test_where_nothing_is_known_nothing_is_said(lab, monkeypatch, why):
    d = thing(17, 110, TUBE)
    if why == "held":
        d["held"] = True
    if why == "leans":
        d["tilt"] = 24.0
    if why == "verb":
        lab.step = {"verb_class": "uncap"}
    if why == "square":
        d["spec"] = {"footprint_m": [0.0125, 0.0125]}
    if why == "gas cell":
        d["h"] = 0.308
    if why == "flask":                                                                              # a 28 mm bulb under a 10 mm neck
        monkeypatch.setattr("rua.skills._neck.of", lambda sess, d: {"runs": [(0.05, None, 10)]})
    assert GO.behind(lab, "x_1", d, "L.") == "L."


def test_another_body_by_its_own_hand(monkeypatch, lab):
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    from rua.bodies.unitree_h2plus import closing as H2
    monkeypatch.setattr(F, "closing", lambda sess: H2)
    s = GO.behind(lab, "x_1", thing(23, 75, [(k, w) for k in ("tip", "tripod") for w in (P15, SIDE, DOWN)]), "L.")
    n = named(s)
    assert len(n) == 6 and n[-1][2] == "pitch_deg 0" and {x[1] for x in n} == {"tip", "tripod"} and not re.search(r"\d+ of \d+", s)
    monkeypatch.delenv("HOST2_REACH_GRIP")                                                            # without meets(): nothing false, nothing at all
    assert GO.behind(lab, "x_1", thing(23, 75, TUBE), "L.") == "L."


def test_in_an_instrument_the_turned_holds_count(lab):
    d = thing(23, 75, TUBE)
    lab._turned_in = {("x_1", "left"): ([0, 0, 0], [(-60, (-60.0, 15.0, 0.0), "nip", 0.93, [])]), ("x_1", "right"): ([0, 0, 0], [(60, (60.0, 0.0, 0.0), "tip", 0.93, [])])}
    assert holds(GO.behind(lab, "x_1", d, "L.")) == [("nip", "pitch_deg 15"), ("tip", "pitch_deg 0")]
    lab._turned_in = {("x_1", "left"): ([0, 0, 0], []), ("x_1", "right"): ([0, 0, 0], [(60, (60.0, 45.0, 0.0), "tip", 0.93, [])])}      # one hold clear
    assert GO.behind(lab, "x_1", d, "L.") == "L."
    lab._turned_in = {("other", "left"): ([0, 0, 0], [])}
    assert len(named(GO.behind(lab, "x_1", d, "L."))) == 6


def test_the_table():
    for cls, (of, cells) in GO.CARRIED.items():
        assert of and all(0 <= n[0] <= n[1] and n[1] >= 10 for n in cells.values()), cls
    assert GO.class_of(thing(86, 176)) is None and GO.class_of(thing(91, 188)) is None                # 80 to 97 mm: how full it is decides, not the hold


# ---------------------------------------------------------------------------------------------------------------------- the closing's line
def closed(lab, monkeypatch, d, ypr, shape="power", hand="left", force=0.1, digits=("thumb", "index", "middle"), counted=True):
    for k in ("HOST2_LEFT_BEHIND", "HOST2_GRIP_SLANT"):
        monkeypatch.setenv(k, "1")
    if not counted:
        monkeypatch.setattr(F, "closing", lambda sess: types.SimpleNamespace(LIFTS_COUNTED=False, WAYS=G1.WAYS, up_in_hand=G1.up_in_hand))
    monkeypatch.setattr(F, "item", lambda sess, n: d)
    lab.ctx = {"container": "x_1"}
    lab.bs = types.SimpleNamespace(lifted_share=lambda n: 0.08)
    lab.inner = types.SimpleNamespace(pose=lambda n: ([0.5, 0.2, 0.9], [0.0, 0.0, 0.0, 1.0]))
    lab.ad = types.SimpleNamespace(gripped=lambda bs, h: "x_1", observe=lambda bs: {"hands": {hand: {"quat_xyzw": HW.quat(HW.rot_ypr(*ypr)), "shape": shape}}})
    out = {"stopped_on": {k: "x_1" for k in digits},
           "hit": [{"body_link": f"{hand}_hand_{k}_1_link", "other": "x_1", "force_on_body": [3.0 if k == "thumb" else -3.0, 0.0, force]} for k in digits]}
    g = LB.grip(lab, {"control": "hand", "hand": hand, "shape": shape, "value": -1}, out)
    return g, LB.grip_words({"grip": g})


def test_a_litre_bottle_is_told_its_own_count(lab, monkeypatch):
    g, s = closed(lab, monkeypatch, thing(101, 225), (30.0, 0.0, -90.0))
    assert "37 of 59 first lifts of litre bottles, full and empty together, from this hold (power with the palm left or right) lost it" in s and "11 of 94" not in s and "deg off level" in s
    monkeypatch.delenv("HOST2_GRIP_ORDER")
    g, s = closed(lab, monkeypatch, thing(101, 225), (30.0, 0.0, -90.0))
    assert "own" not in g and s.endswith(GS.words(g["slant"], 3, True)) and "11 of 94" in s               # default: word for word as before


def test_the_right_hand_and_the_pitch(lab, monkeypatch):
    two = ("thumb", "index")
    assert "9 of 46" in closed(lab, monkeypatch, thing(17, 110), (0.0, 14.0, 0.0), "nip", "right", digits=two)[1]
    assert "1 of 20" in closed(lab, monkeypatch, thing(17, 110), (-40.0, 20.0, 0.0), "tip", "right", digits=two)[1]
    assert "7 of 28" in closed(lab, monkeypatch, thing(17, 110), (0.0, 0.0, 90.0), "nip", "right", digits=two)[1]
    assert "6 of 13" in closed(lab, monkeypatch, thing(17, 110), (0.0, 0.0, 0.0), "tip", "left", digits=two)[1]


def test_a_jar_no_count_because_the_load_decides(lab, monkeypatch):
    g, s = closed(lab, monkeypatch, thing(91, 188), (30.0, 0.0, -90.0))
    assert g["own"] == {} and "earlier runs" not in s


def test_no_record_no_count_of_all_things_but_a_steep_grip_keeps_its_own(lab, monkeypatch):
    g, s = closed(lab, monkeypatch, thing(34, 92), (0.0, 15.0, 0.0), "tip", digits=("thumb", "index"))
    assert g["own"] == {} and " of " not in s.replace("% of its weight", "") and s.endswith("the hand has 8 % of its weight now")
    s = closed(lab, monkeypatch, thing(34, 92), (0.0, 15.0, 0.0), "tip", force=3.0, digits=("thumb", "index"))[1]
    assert "50 of 54" in s and "40 or more deg off level" in s


def test_a_narrow_grip_keeps_its_count_and_another_body_has_none(lab, monkeypatch):
    s = LB.grip_words({"grip": {"on": ["thumb", "index", "middle"], "share": 0.0, "counted": True, "narrow": {"open_mm": 13, "wide_mm": 23}, "own": {"lost": (13, 14), "hold": "pinch", "of": "x"}}})
    assert "94 of 112" in s and "13 of 14" not in s
    g, s = closed(lab, monkeypatch, thing(101, 225), (30.0, 0.0, -90.0), counted=False)
    assert "own" not in g and "earlier runs" not in s


def test_facts_only(lab):
    for w, h, r in ((5, 178, TUBE), (17, 110, TUBE), (23, 75, TUBE), (34, 92, TUBE)):
        s = GO.behind(lab, "x_1", thing(w, h, r), "L.").lower()
        assert len(s) > 60 and not re.search(r"\b(should|better|best|use|try|avoid|must|judge|fail|pass|recommend)\w*", s)


def test_it_stands_at_the_end_of_the_line_of_the_lowest_heights(lab, monkeypatch):
    for k in ("HOST2_LOW_AS_NOW", "HOST2_LOW_ROUND", "HOST2_PICK_TURN_NEAR", "HOST2_TOP_WAYS", "HOST2_NECK_FACT", "HOST2_GLASS_OR_CAP", "HOST2_GRIP_BAND", "HOST2_GRIP_APART", "HOST2_SIDE_PINCH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(F, "_low_line", lambda sess, cid, d: "x_1 and the hand's shapes: tip and nip.")
    d = thing(17, 110, TUBE)
    s = F.low_line(lab, "x_1", d)
    assert s.startswith("x_1 and the hand's shapes: tip and nip. With the hand closed on its wall, thumb") and s.endswith(" mm.")
    monkeypatch.setenv("HOST2_GRIP_ORDER", "0")
    assert F.low_line(lab, "x_1", d) == "x_1 and the hand's shapes: tip and nip."
    monkeypatch.setenv("HOST2_GRIP_ORDER", "1")
    monkeypatch.setattr(F, "_low_line", lambda sess, cid, d: None)
    assert F.low_line(lab, "x_1", d) is None
    monkeypatch.setattr(GO, "rooms", lambda *a: 1 / 0)                                              # a fault in it is never the end of an opening
    assert GO.behind(lab, "x_1", d, "L.") == "L."
