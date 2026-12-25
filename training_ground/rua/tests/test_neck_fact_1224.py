"""HOST2_NECK_FACT: a flask is told by its widths, and how a hand closes on its neck."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import bodies as BO
from rua.isaac import clearance as CL, observe as OB
from rua.skills import _clear_turn as CT, _facts as F, _neck as NK, _near_ways as NW, _widths as WD

H = 0.0975
BASE, TOP = np.array([0.55, -0.10, 0.96]), np.array([0.55, -0.10, 0.96 + H])


FLASK = [(2, 67.4), (4, 71.5), (6, 74.1), (8, 75.6), (12, 76.8), (18, 75.2), (74, 40.2), (76, 39.6), (78, 39.0), (80, 38.5), (82, 38.3), (86, 38.5), (92, 38.9), (94, 39.8), (96, 39.1)]      # rays, 12-24: mm above the base, mm across


def flask(s):
    return 1e-3 * float(np.interp(1e3 * s, *zip(*FLASK)))


def prof(f=flask, h=H):
    return [(float(s), f(s)) for s in np.arange(0.002, h - 0.001, 0.002)]


class Ad:
    TRIED_MM = {"tip": (40, 46, 55, 75, 126), "nip": (40, 46, 55, 75, 126), "pinch": (40, 55, 75, 100, 177), "power": (60, 90, 120, 177)}
    clear_mm, near = 500.0, 500.0          # open no wider than clear_mm; a hand turned about the vertical: near

    def hands(self, _bs):
        return ("left", "right")

    def openings(self, _bs, _hand, poses, tried=None, whole=False):
        return {k: [1e-3 * mm for mm in (tried or self.TRIED_MM)[k] if mm <= self.clear_mm] for k in poses}

    level_blocked = False                  # True: with the palm level the first finger links stand in the thing itself (a flange over its narrow part)

    def low_clear(self, _bs, _hand, _xy, zs, rows, _wide, skip=(), opens=None, over=False):
        return [None if over and self.level_blocked and abs(float(np.asarray(R)[2][0])) < 0.1 else min(zs) for _k, _g, R in rows]

    def open_words(self, shape, v):
        return BO.open_runs(shape, v, self.TRIED_MM[shape])


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.setenv(NK.ENV, "1")
    monkeypatch.setattr(F, "at", lambda _s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda _s: C)
    monkeypatch.setattr(F, "shape_points", lambda _s: {k: C.grip_from_point(k) for k in C.low_table()})
    monkeypatch.setattr(NW, "roomy", lambda _ad, _bs, _h, _at, r: r)
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof())
    monkeypatch.setattr(WD, "_own", lambda _i, _n: "/World/flask")
    monkeypatch.setattr(OB, "env_origin", lambda _i: [0.0, 0.0, 0.0])
    monkeypatch.setattr(CL, "_rays", lambda o, _d, _l: [(0.012, "/World/flask", "")])
    return NS(step={"verb_class": "pick"}, ad=Ad(), bs=None, inner=None)


def thing(**k):
    return dict(dict(n="flask", r=0.0385, h=H, base=BASE, top=TOP, axis=np.array([0, 0, 1.0]), cap=None, held=False, tilt=0.0), **k)


def test_off_or_not_such_a_thing(lab, monkeypatch):
    assert NK.size(lab, thing()) and NK.line(lab, "flask", thing())
    assert NK.size(lab, thing(cap={"on": True})) is None
    assert NK.size(lab, thing(cap={"on": False})) is None                                 # a bottle without its cap: as before
    lab.step = {"verb_class": "place"}
    assert NK.size(lab, thing()) is None
    lab.step = {"verb_class": "swirl"}                                                     # a swirl begins with a pick of the same vessel
    assert NK.size(lab, thing()) and NK.line(lab, "flask", thing())
    lab.step = {"verb_class": "pick"}
    monkeypatch.setenv(NK.ENV, "0")
    assert NK.size(lab, thing()) is None and NK.line(lab, "flask", thing()) == ""
    monkeypatch.setenv(NK.ENV, "1")
    lab.__dict__.pop("_neck")
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda s: 0.077))            # one width: as it was
    assert NK.size(lab, thing()) is None and NK.line(lab, "flask", thing()) == ""


def test_not_a_square_cuvette_nor_what_widths_says(lab, monkeypatch):
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda s: 0.0125, 0.045))
    assert NK.size(lab, thing(n="cuvette", r=0.009, h=0.045)) is None
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof())
    monkeypatch.setattr(WD, "of", lambda _s, _d: {"runs": []})
    assert NK.size(lab, thing(n="cell")) is None and NK.line(lab, "cell", thing(n="cell")) == ""


def test_size(lab):
    s = NK.size(lab, thing())
    assert s == "77 mm across at its widest, 12 mm above its base, narrowing to 39 mm across from 75 mm above its base to its top, 98 mm tall"


def test_where_the_digits_meet():
    T, up = NK.Shape(prof(), H), tuple(C.up_in_hand(15.0, 0.0))
    neck = T.touch(C, "pinch", up, 104.0, NK._step(C, "pinch", 0.105))                   # by hand 13 of 13 held
    assert T.upright(neck) and max(v[2] for v in neck.values()) < 41.0
    cone = T.touch(C, "power", tuple(C.up_in_hand(90.0, 0.0)), 90.0)                      # the way the text named: left behind 5 of 8
    assert not T.upright(cone) and max(v[2] for v in cone.values()) > 70.0
    assert T.touch(C, "tip", tuple(C.up_in_hand(0.0, 0.0)), 20.0) is None                # a digit is in it at the start


def test_the_holds_named_are_on_the_neck_and_clear(lab):
    s = NK.line(lab, "flask", thing())
    assert "its 39 mm part, where its wall is upright, at: " in s and "yaw_deg 0, pitch_deg 15, roll_deg 0: power at z 1.0" in s, s
    z = [float(q.split()[0].strip(",.;")) for q in s.split(" at z ")[1:]]
    assert z and all(BASE[2] + 0.070 < q < TOP[2] + 0.030 for q in z)
    lab.ad.clear_mm = 80.0                                                                # a rim round it: only part of the way open, and the openings are named
    s = NK.line(lab, "flask", thing())
    assert "pinch open 55 to 75 mm" in s
    lab.ad.clear_mm = 0.0
    assert "No hand was found that closes with all its digits on its 39 mm part" in NK.line(lab, "flask", thing())


def test_something_screwed_on_its_neck(lab, monkeypatch):
    monkeypatch.setattr(CL, "_rays", lambda o, _d, _l: [(0.006, "/World/reflux_tube", ""), (0.012, "/World/flask", "")])
    assert NK.line(lab, "flask", thing()) == " These heights are for a wall that is 77 mm across from its base to its top."


def test_the_bench_under_it_is_nothing_on_its_neck(lab, monkeypatch):
    """a 10 mL syringe (16 mm barrel under a 34 mm flange) whose foot stands 2 mm in the bench's top: the rays at its foot start inside the bench (the holds were left out)"""
    base = np.array([0.40, -0.33, 0.898])
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda s: 0.0164 if s < 0.077 else 0.032 if s < 0.080 else 0.0094, 0.092))
    monkeypatch.setattr(CL, "_rays", lambda o, _d, _l: [(0.0, "/World/bench", "")] if o[2] < 0.900 + 1e-6 else [(0.012, "/World/flask", "")])
    d = thing(n="syringe", r=0.017, h=0.092, base=base, top=base + [0, 0, 0.092])
    assert NK.size(lab, d) == "16 mm across up to 77 mm above its base, 34 mm across at its widest, 78 mm above its base, 92 mm tall"
    s = NK.line(lab, "syringe", d)
    assert "all its digits on its 16 mm part" in s and "tip" in s and "nip" in s


def test_in_the_calls_words_every_shape(lab, monkeypatch):
    """HOST2_MOVE_OPEN=1: also a shape that is open all the way is told as move() takes it; without it word for word as before"""
    from rua.host2 import first_text as FT

    base = np.array([0.40, -0.33, 0.900])
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda s: 0.0164 if s < 0.077 else 0.032 if s < 0.080 else 0.0094, 0.092))
    d = thing(n="syringe", r=0.017, h=0.092, base=base, top=base + [0, 0, 0.092])
    was = NK.line(lab, "syringe", d)
    assert "nip at z" in was and "value" not in was
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")
    now = FT.opening_words(NK.line(lab, "syringe", d))
    assert "roll_deg 0, shape nip, value 1.00 (" in now and ": nip at z" not in now and "None" not in now
    assert [x for x in now.split() if x.startswith("0.9")] == [x for x in was.split() if x.startswith("0.9")]          # the same heights


def test_a_flange_over_the_narrow_part(lab, monkeypatch):
    base = np.array([0.40, -0.33, 0.900])
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda s: 0.0164 if s < 0.077 else 0.032 if s < 0.080 else 0.0094, 0.092))
    d = thing(n="syringe", r=0.017, h=0.092, base=base, top=base + [0, 0, 0.092])
    assert "pitch_deg 0, roll_deg 0: nip" in NK.line(lab, "syringe", d)
    lab.ad.level_blocked = True                                                           # by hand 0 of 2: the fingers closed on the flange
    s = NK.line(lab, "syringe", d)
    assert "pitch_deg 0, " not in s and "pitch_deg 15, roll_deg 0: " in s and "nip" in s
    monkeypatch.setattr(Ad, "low_clear", lambda self, *a, **k: [None] * len(a[4]))
    assert "No hand was found that closes with all its digits on its 16 mm part" in NK.line(lab, "syringe", d)


def test_a_funnel_is_held_at_its_top(lab, monkeypatch):
    """widest on top (a Buchner funnel, 17 mm stem under a 66 mm bowl): its widths are said, no hold on the stem"""
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda s: 0.017 if s < 0.054 else 0.017 + (s - 0.054) * 1.9 if s < 0.080 else 0.0662, 0.129))
    d = thing(r=0.034, h=0.129, top=BASE + [0, 0, 0.129])
    assert NK.size(lab, d) == "17 mm across up to 55 mm above its base, 66 mm across from 79 mm above its base to its top, 129 mm tall"
    assert NK.line(lab, "buchner", d) == ""
    lab.__dict__["_turned_in"] = {("flask", "right"): ([0.55, -0.10, 1.0], [(0, (0.0, 15.0, 0.0), "pinch", float(BASE[2]) + 0.075, [0.177])])}
    assert "At the ways named here the digits meet it where it is" in NK.line(lab, "buchner", d)


def test_the_ways_named_before_that_close_on_the_slope(lab):
    lab.__dict__["_turned_in"] = {("flask", "right"): ([0.55, -0.10, 1.0], [(0, (0.0, 90.0, 0.0), "power", float(BASE[2]) + 0.092, [0.177]), (0, (0.0, 15.0, 0.0), "pinch", float(BASE[2]) + 0.104, [0.075])])}
    s = NK.line(lab, "flask", thing())
    assert "At the ways named here the digits meet it where it is 39 to 77 mm across (pitch_deg 90, power)." in s, s
    assert CT.say_ways([(0, (0.0, 15.0, 0.0), "pinch", 1.0, [0.075])], None, lab.ad) in "yaw_deg 0, pitch_deg 15, roll_deg 0: " + lab.ad.open_words("pinch", [0.075]) + " at z 1.000"


def test_far_from_the_robot_the_heights_alone(lab):
    d = thing(base=BASE + [5.0, 0, 0], top=TOP + [5.0, 0, 0])
    s = NK.line(lab, "flask", d)
    assert "stands clear" not in s and "pitch 15: power z 1.07" in s and "no look at what stands round it" in s


def test_open_part_of_the_way(lab, monkeypatch):
    """a 50 mm beaker behind a rim: ways_in (open all the way) found nothing; a hand open part of the way is asked"""
    monkeypatch.setenv(NK.PART_ENV, "1")
    d = thing(n="beaker", r=0.025, h=0.070, top=BASE + [0, 0, 0.070])
    lab.ad.clear_mm = 60.0
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda _z: 0.050, 0.070))
    w = NK.part_open(lab, d, "right", 0.050)
    assert w and all(max(v) <= 0.060 and min(v) >= 0.054 for _t, _y, _k, _z, v in w) and all(BASE[2] < z < BASE[2] + 0.12 for _t, _y, _k, z, _v in w)
    assert "pinch open 55 to 60 mm" in CT.say_ways(w, None, lab.ad)
    monkeypatch.setenv("HOST2_MOVE_OPEN", "1")                                        # move takes shape and value: said in the call's own words
    lab.__dict__.pop("_part_open")
    w = NK.part_open(lab, d, "right", 0.050)
    t = CT.say_ways(w, None, lab.ad)
    assert "shape pinch, value " in t and "(55 to 60 mm open) at z " in t and "pinch open" not in t
    assert NK.Part([0.055, 0.060, 0.080]).say("pinch", (40, 126)) == "shape pinch, value -0.09 (55 to 60 mm open)"          # not the middle of a list with a hole in it (65 mm)
    assert NK.Part([0.055, 0.075]).say("pinch", (40, 126)) == "shape pinch, value 0.19 (75 mm open)"                        # the flask in the ice bath: the one held by hand, not 65 mm, which was not asked
    monkeypatch.delenv("HOST2_MOVE_OPEN")
    lab.__dict__.pop("_part_open")
    monkeypatch.setattr(WD, "measure", lambda _s, _d: prof(lambda z: 0.050 if z < 0.064 else 0.057, 0.070))          # a lip of 57 mm: 55 mm open does not go past it (by hand 2 of 6 lay on it)
    assert NK.part_open(lab, d, "right", 0.050) == []
    lab.ad.clear_mm = 80.0
    w = NK.part_open(lab, d, "right", 0.050)
    assert w and all(min(v) >= 0.061 for _t, _y, _k, _z, v in w)
    lab.ad.clear_mm = 45.0
    assert NK.part_open(lab, d, "right", 0.050) == []
    assert NK.part_open(lab, dict(d, base=BASE + [3, 0, 0]), "right", 0.050) == []
