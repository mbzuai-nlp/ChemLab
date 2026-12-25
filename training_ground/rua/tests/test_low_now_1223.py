"""HOST2_LOW_AS_NOW, HOST2_LOW_OVER and HOST2_GAP_WHOLE (rua/skills/_low_now.py): the [target] line of a pick says of a hand as it is turned now that it gets below the thing's top in no shape; the start's line
tells such a turn as mm over the top.  No simulator."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _facts as F, _low_now as LN, _now as NW


def d_(name="vial_2ml_5", tall=0.032, r=0.006, **k):
    return dict({"n": name, "base": np.array([0.5, 0.2, 0.905]), "top": np.array([0.5, 0.2, 0.905 + tall]), "r": r, "cap": None, "held": None, "tilt": 0.0}, **k)


@pytest.fixture
def make(monkeypatch):
    for k in ("HOST2_GRIP_BAND", "HOST2_HAND_POSE", "HOST2_LOW_ALL", "HOST2_TOP_WAYS", "HOST2_PICK_TURN_NEAR", LN.ENV, LN.OVER, LN.GAP, LN.RANGE):
        monkeypatch.setenv(k, "0")
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "ring_top", lambda s, d: None)
    monkeypatch.setattr(F, "holder_top", lambda *a, **k: None)
    monkeypatch.setattr(F, "low_turned", lambda s, c, d: s.turned)
    monkeypatch.setattr(F, "model_xyz", lambda s, h: s.H[h]["xyz"])

    def f(left=(0, 0, -90), right=(0, 0, 90), at=((0.27, 0.2, 1.15), (0.27, -0.2, 1.15)), holding=(None, None), turned=None):
        H = {h: dict(xyz=list(p), quat_xyzw=HW.quat(HW.rot_ypr(*a)), shape="open", holding=k) for h, a, p, k in zip(("left", "right"), (left, right), at, holding)}
        return NS(ad=NS(hands=lambda bs=None: ("left", "right"), observe=lambda bs: {"hands": H}), bs=None, ctx={}, H=H, turned=turned, step={"verb_class": "pick"})
    return f


def now(d, **k):
    b, t = [float(x) for x in d["base"]], [float(x) for x in d["top"]]
    return dict(dict(kind="pick", name=d["n"], at=b, top=t, mid=[0.5 * (p + q) for p, q in zip(b, t)], tilt=0.0, r=d["r"], hand=None, held=False), **k)


def said(s, d, **k):
    n = now(d, **k)
    LN.add(s, n)
    return LN.text(n)


def test_off_nothing_changes(make, monkeypatch):
    s, d = make(), d_()
    a = F.low_line(s, "v", d)
    assert "_lows" not in d and "_low_kept" not in s.__dict__ and "pinch 0.951, power 0.951" in a
    monkeypatch.setenv(LN.ENV, "1")
    assert F.low_line(s, "v", d_()) == a                                      # that switch adds to the [target] line only


def test_the_hand_as_it_begins(make, monkeypatch):
    monkeypatch.setenv(LN.ENV, "1")
    s, d = make(), d_()
    F.low_line(s, "v", d)
    t = said(s, d)
    print(t)
    assert t.startswith("; as both hands are turned now (left palm right, right palm left) an open hand's grip point gets below its top in no shape (lowest over its top: pinch and power ")
    for w in ("should", "turn it", "use ", "try", "instead"):
        assert w not in t
    mm = {k: int(v) for ks, v in re.findall(r"([a-z]+(?: and [a-z]+)*) (\d+)", t.split("top: ")[1]) for k in ks.split(" and ")}
    for k, v in mm.items():                                                    # true by the hand's own table: over the surface it stands on, 2 mm of the touch
        assert abs(v - (C.low_table()[k]["palm sideways"] + 2 - 32)) <= 1
    assert set(mm) == set(LN.SHAPES)


def test_not_said_of_a_turn_that_gets_into_it(make, monkeypatch):
    monkeypatch.setenv(LN.ENV, "1")
    s = make(right=(0, 0, 0))
    d = d_()
    F.low_line(s, "v", d)
    assert said(s, d).startswith("; as the left hand is turned now (palm right) ")
    s.H["right"]["xyz"] = [0.5, 0.15, 1.0]                                     # it is at the thing: the other hand is not spoken of
    assert said(s, d) == ""
    s2, tall = make(), d_("qtube15_1", 0.11, 0.0085)
    F.low_line(s2, "t", tall)
    assert said(s2, tall) == ""


@pytest.mark.parametrize("k", [dict(hand="left"), dict(held=True), dict(kind="place"), dict(band={"x": 1}), dict(name="other"), dict(at=[0.5, 0.22, 0.905])])
def test_silent(make, monkeypatch, k):
    monkeypatch.setenv(LN.ENV, "1")
    s, d = make(), d_()
    F.low_line(s, "v", d)
    assert said(s, d) and said(s, d, **k) == ""


def test_a_hand_that_holds_something(make, monkeypatch):
    monkeypatch.setenv(LN.ENV, "1")
    s, d = make(holding=(None, "cap")), d_()
    F.low_line(s, "v", d)
    assert "the left hand is turned now" in said(s, d)


def test_in_an_instrument(make, monkeypatch):
    monkeypatch.setenv(LN.ENV, "1")
    t = "vial stands in hach. With its grip point on vial (from its middle to 4 mm under its top) no hand stands clear with the fingers forward (yaw_deg 0), in any of these shapes; nor turned"
    s, d = make(right=(60, 0, 0), turned=t), d_()
    assert t in F.low_line(s, "v", d)
    assert said(s, d) == "; as the left hand is turned now (fingers forward) no hand stands clear with its grip point on it"


def test_the_whole_line_through_now(make, monkeypatch):
    monkeypatch.setenv(LN.ENV, "1")
    s, d = make(), d_()
    F.low_line(s, "v", d)
    n = now(d)
    LN.add(s, n)
    monkeypatch.setitem(NW._TEXT, "pick", lambda q: "v: stands upright")
    assert NW.text(n) == "v: stands upright" + LN.text(n)


def test_over(make, monkeypatch):
    a = F.low_line(make(), "v", d_())
    monkeypatch.setenv(LN.OVER, "1")
    b = F.low_line(make(), "v", d_())
    print(b)
    x, y = a.split("Not down into it")[1], b.split("Not down into it")[1]
    assert re.search(r"\d\.\d{3}", x) and not re.search(r"\d\.\d{3}", y)       # no z of a turn that does not get into it
    assert "lowest over its top: fingers forward, palm left or right: pinch and power 14 mm, tip 41, nip 42" in y
    assert a.split("; fingers forward-down")[0] == b.split("; fingers forward-down")[0]
    low = F.low_line(make(), "c", d_("cap_1", 0.012, 0.008))                   # a flat thing: only finger ends beside it: those heights are grips, they stay
    assert "All of these are above its top" in low and re.search(r"pinch 0\.\d{3}", low)


def test_the_gap_said_whole(make, monkeypatch):
    old = "; power and pinch only with the palm left or right"
    a, tall = F.low_line(make(), "v", d_()), F.low_line(make(), "t", d_("qtube15_1", 0.11, 0.0085))
    flat = F.low_line(make(), "c", d_("cap_1", 0.012, 0.008))
    monkeypatch.setenv(LN.GAP, "1")
    b = F.low_line(make(), "v", d_())
    print(b)
    assert old in a and old not in b and "with the palm left or right their grip point does not get below its top. It reaches" in b
    assert a.split(" It reaches")[1] == b.split(" It reaches")[1]
    assert F.low_line(make(), "t", d_("qtube15_1", 0.11, 0.0085)) == tall and old in tall      # there they do get beside it with the palm left or right
    assert F.low_line(make(), "c", d_("cap_1", 0.012, 0.008)) == flat                            # over a flat thing the finger ends hold it: as it was


@pytest.mark.parametrize("goes,met,want", [(True, (), "only with"), (False, (), "do not get below its top"), (False, ("x",), "do not get more than 6 mm below its top")])
def test_the_rack_line(monkeypatch, goes, met, want):
    monkeypatch.setenv(LN.GAP, "0")
    was = LN.gap_tail(goes, met)
    monkeypatch.setenv(LN.GAP, "1")
    assert was.startswith("; power and pinch only with the palm left or right: with the palm down it goes in between") and want in LN.gap_tail(goes, met) and (LN.gap_tail(goes, met) == was) is goes


def test_in_a_rack_it_speaks_as_the_racks_line_does(make, monkeypatch):
    monkeypatch.setenv(LN.ENV, "1")
    s, d = make(), d_()
    d["_lows"] = {("tip", "palm down"): 0.925}
    LN.keep(s, d, "v stands in rack, ..  Lowest height of a hand's grip point there, coming straight down, ..")
    assert said(s, d) == "; as both hands are turned now (left palm right, right palm left) an open hand's grip point gets more than 6 mm below its top in no shape"


def test_lowest_for_the_other_line(make, monkeypatch):
    monkeypatch.setenv("HOST2_GRIP_BAND", "1")                                  # kept for the line when mine is off
    s, d = make(), d_()
    F.low_line(s, "v", d)
    at = [0.5, 0.2, 0.905]
    low = LN.lowest(s, C, d["n"], at, [0, 0, 90], "right")
    assert set(low) == set(LN.SHAPES) and min(low.values()) > 0.937 and LN.lowest(s, C, d["n"], at, [0, 0, 0], "right")["nip"] < 0.937
    assert LN.lowest(s, C, d["n"], [0.5, 0.22, 0.905], [0, 0, 90], "right") is None and LN.lowest(s, C, d["n"], at, [0, 60, 0], "right") is None and LN.lowest(s, C, "x", at, [0, 0, 90], "right") is None


def test_lowest_and_highest_in_one_list(make, monkeypatch):
    from rua.skills import _band as GB
    tube, vial = d_("qtube15_1", 0.11, 0.0085), dict(cap=dict(on=True, r=0.0055, hi=np.array([0.5, 0.2, 0.937]), lo=np.array([0.5, 0.2, 0.929])))
    old = F.low_line(make(), "t", dict(tube))
    monkeypatch.setenv(LN.RANGE, "1")
    assert F.low_line(make(), "t", dict(tube)) == old                          # without the switch: nothing
    monkeypatch.setenv(GB.ENV, "1")
    t = F.low_line(make(), "t", dict(tube))
    print(t)
    assert "HIGHEST" not in t and t.count("fingers forward, palm down:") == 1 and LN.spanned(t)
    m = re.search(r"fingers forward, palm down: tip (\S+) to (\S+), nip (\S+) to (\S+);", t)
    lo, hi = float(m[3]), float(m[4])
    assert f"palm down: tip {m[1]}, nip {m[3]}" in old and lo < hi < 1.015 and abs(hi - (1.015 - 1e-3 * GB.high(C, "nip", C.up_in_hand(0.0, 0.0), 17.0, 110.0))) < 0.0011
    v = F.low_line(make(), "v", d_(**vial))
    assert "nip 0.919 only, tip 0.935 (a finger on its cap)" in v and "under its cap; the first" in v and "HIGHEST" not in v
    c = F.low_line(make(), "c", d_("crucible_1", 0.036, 0.0225))               # wider than _band.py speaks of: as it was
    assert not LN.spanned(c) and "a finger on" not in c


def test_a_rack_or_another_verb_keeps_its_words(make, monkeypatch):
    from rua.skills import _band as GB
    monkeypatch.setenv(LN.RANGE, "1")
    monkeypatch.setenv(GB.ENV, "1")
    s = make()
    s.step = {"verb_class": "uncap"}
    assert not LN.spanned(F.low_line(s, "t", d_("qtube15_1", 0.11, 0.0085)))


def test_in_a_rack_too_hand_by_hand(monkeypatch):
    """ICP's 50 mL tube in its rack, next_g3 read 12-23 21:02: "Right hand: .. Not below its top: fingers forward, palm left" and, behind it for both hands, "HIGHEST ..: palm left or right: nip 0.998"."""
    import types
    from rua.skills import _band as GB
    from rua.tests import test_thin_fact_1223 as TF
    low = lambda h, k, w, part: None if h == "right" and w == "palm sideways" else 1.03  # noqa: E731
    kept = types.SimpleNamespace(step={"verb_class": "pick"})
    space = TF.types.SimpleNamespace
    monkeypatch.setattr(TF.types, "SimpleNamespace", lambda **k: space(**k, step=kept.step) if "bs" in k else space(**k))
    was = TF.rack(monkeypatch, low, r=0.0085)
    monkeypatch.setenv(LN.RANGE, "1")
    assert TF.rack(monkeypatch, low, r=0.0085) == was                          # without the switch: as it was
    monkeypatch.setenv(GB.ENV, "1")
    s = TF.rack(monkeypatch, low, r=0.0085)
    print(was, "\n\n", s)
    assert LN.spanned(s) and "Where two heights stand, up to the second thumb and finger both press on its side" in s and "Lowest height of a hand's grip point there" in s
    both, left, right = s.split("Either hand: ")[1].replace(". Left hand: ", "|").replace(". Right hand: ", "|").split("|")
    assert both.startswith("fingers forward, palm down: tip 1.070 to ") and re.match(r"fingers forward, palm right: nip 1\.030 to 1\.1\d\d, [^:]*$", left) and right.startswith("not below its top: fingers forward, palm left; power")
    assert len(s) < len(was) + 120                                              # (the second sentence it takes the place of: 400 to 700 characters)
    assert GB.behind(space(step=kept.step), "t", TF.tube(0.0085), s).count("HIGHEST") <= 1
