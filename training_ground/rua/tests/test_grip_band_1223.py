"""HOST2_GRIP_BAND (rua/skills/_band.py): how high the grip point may be for thumb and finger to press on the side; a thing that lies.  No simulator."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _band as B, _facts as F, _now as NW, _pose as PO

UP = {w: C.up_in_hand(p, r) for w, p, r in C.WAYS}
TUBE = dict(n="qtube50_1", base=[0.6, -0.3, 0.903], top=[0.6, -0.3, 1.007], r=0.0148, cap=None, tilt=0.0, held=False)
VIAL = dict(n="vial_2ml_5", base=[0.498, -0.192, 0.950], top=[0.468, -0.182, 0.951], r=0.0058, cap=None, tilt=89.0, held=False)


def q_yaw(a):
    return [0.0, 0.0, math.sin(math.radians(a) / 2), math.cos(math.radians(a) / 2)]


def sess(monkeypatch, it, right=(0.6, -0.3, 1.0), yaw=0.0, shape="nip", cls="pick", holding=None):
    H = {"left": dict(xyz=[0.1, 0.4, 1.2], quat_xyzw=q_yaw(0), shape="open", opening_m=0.177), "right": dict(xyz=list(right), quat_xyzw=q_yaw(yaw), shape=shape, opening_m=0.046, holding=holding)}
    s = NS(ad=NS(hands=lambda bs=None: ("left", "right"), observe=lambda bs: {"hands": H}), bs=None, step={"verb_class": cls}, it=dict(it), H=H)
    monkeypatch.setattr(F, "closing", lambda _s: C)
    monkeypatch.setattr(F, "at", lambda _s, p: [float(x) for x in p])
    monkeypatch.setattr(F, "item", lambda _s, _c: s.it)
    monkeypatch.setattr(F, "model_xyz", lambda _s, h: H[h]["xyz"])
    return s


def pick(it, **k):      # the thing's own numbers are read from F.item
    return dict(dict(kind="pick", name=it["n"], at=it["base"], top=it["top"], mid=[0.5 * (a + b) for a, b in zip(it["base"], it["top"])], tilt=it["tilt"], r=it["r"], hand=None, held=False, how="standing", on="at x"), **k)


def test_off_is_as_before(monkeypatch):
    monkeypatch.delenv(B.ENV, raising=False)
    monkeypatch.delenv("HOST2_LOW_AS_NOW", raising=False)      # keeps the same heights
    d = dict(TUBE)
    B.note(d, "nip", "palm down", 0.98)
    assert "_lows" not in d and not B.on()
    assert B.behind(sess(monkeypatch, TUBE), "qtube50_1", d, "as it was") == "as it was" and B.behind(NS(step=None), "x", d, None) is None


def test_the_measured_cases():
    """run3, a 50 mL tube with its rim at 1.007: tip from above pressed on the rim at every height; nip only from 20 mm under it on, with pitch 15 from 8 mm on (lifts: 28 of 53 / 64 of 183 stayed, below 25 of 195)"""
    assert B.high(C, "tip", UP["palm down"], 30, 104) is None
    assert 18 <= B.high(C, "nip", UP["palm down"], 30, 104) <= 22 and B.high(C, "nip", UP["pitch 15"], 30, 104) <= 10
    assert B.high(C, "nip", UP["palm down"], 17, 110) < B.high(C, "nip", UP["palm down"], 30, 104)
    assert B.high(C, "power", UP["palm down"], 17, 110) is None                                          # not asked of it


def test_right_hand_is_the_mirror(monkeypatch):
    monkeypatch.setenv(B.ENV, "1")
    for w, p, r in C.WAYS[:3]:
        left, right = C.up_in_hand(p, r), C.up_in_hand(p, -r)
        assert B.high(C, "nip", left, 17, 110) == B.high(C, "nip", [right[0], -right[1], right[2]], 17, 110)


def test_the_facts_of_a_standing_tube(monkeypatch):
    monkeypatch.setenv(B.ENV, "1")
    d = dict(TUBE)
    for s, z in (("nip", 0.977), ("tip", 0.987)):
        B.note(d, s, "palm down", z)
    B.note(d, "nip", "pitch 15", 0.975)
    t = B.behind(sess(monkeypatch, TUBE), "qtube50_1", d, "Lowest height ..: palm down: nip 0.977, tip 0.987.")
    assert t.startswith("Lowest height ..: palm down: nip 0.977, tip 0.987. HIGHEST height of the grip point") and "palm down: nip 0.987 (tip at no height)" in t
    assert "tip" not in t.split("pitch_deg 15:")[1].split(";")[0].split(".  ")[0].split("Some mm")[0]     # its lowest height was not named, so its highest is not either
    d["_lows"][("nip", "palm down")] = 0.995                                                              # it does not get down to where both press on the side
    assert "nip 0.987" not in B.behind(sess(monkeypatch, TUBE), "qtube50_1", d, "x")


@pytest.mark.parametrize("change", [dict(r=0.0025), dict(r=0.0225), dict(h=0.308), dict(cap=dict(on=True, r=0.01, lo=[0.6, -0.3, 1.0], hi=[0.6, -0.3, 1.02]), tilt=80.0), dict(held=True), dict(tilt=40.0)])
def test_not_said(monkeypatch, change):
    monkeypatch.setenv(B.ENV, "1")
    assert B.behind(sess(monkeypatch, TUBE), "qtube50_1", dict(TUBE, **change), "x") == "x"


def test_other_verbs_keep_their_words(monkeypatch):
    monkeypatch.setenv(B.ENV, "1")
    assert B.behind(sess(monkeypatch, TUBE, cls="uncap"), "qtube50_1", dict(TUBE), "x") == "x"


def test_the_facts_of_a_lying_vial(monkeypatch):
    """45 % of the 2 mL vials that stayed behind lay with their length along the closing line"""
    monkeypatch.setenv(B.ENV, "1")
    t = B.behind(sess(monkeypatch, VIAL), "vial_2ml_5", dict(VIAL), None)
    assert "its length along yaw_deg -18" in t and "with yaw_deg 72 (or -108) across it" in t and "nip 0.95" in t
    lo, hi = B.across(C, "nip", UP["pitch 15"], 12)
    assert 1 <= lo <= hi <= 6                                                                             # over the axis: lower the thumb is in the pad, higher the index presses it down
    assert B.across(C, "tip", UP["palm down"], 12) is None


def test_the_hand_as_it_is_turned_now(monkeypatch):
    monkeypatch.setenv(B.ENV, "1")
    d = pick(TUBE)
    B.add(sess(monkeypatch, TUBE), d)
    assert d["band"]["rows"] == {"nip": pytest.approx(0.987, abs=0.002)}
    assert B.text(d).startswith("; as the right hand is turned now thumb and finger both press on its side, not on its top edge, with the grip point of nip at z 0.98") and B.text(d).endswith("(now 1.000)")
    monkeypatch.setattr(NW, "_stands", lambda _d: "stands upright")
    e = dict(d, between=None, hands=[])
    monkeypatch.setattr(NW, "_t_hands", lambda *_a: "")
    monkeypatch.setattr(NW, "_t_in", lambda *_a: "")
    assert NW.text(e).endswith(B.text(d)) and NW.text({k: v for k, v in e.items() if k != "band"}) + B.text(d) == NW.text(e)


@pytest.mark.parametrize("yaw, deg", [(0.0, 18.0), (72.0, 90.0), (-18.0, 0.0)])
def test_the_angle_to_a_lying_things_length(monkeypatch, yaw, deg):
    d = pick(VIAL)
    B.add(sess(monkeypatch, VIAL, right=(0.483, -0.187, 0.957), yaw=yaw), d)
    assert d["band"]["angle"] == pytest.approx(deg, abs=1.0) and f"closes {d['band']['angle']:.0f} deg from its length" in B.text(d) and "nip z 0.95" in B.text(d)


@pytest.mark.parametrize("k", [dict(right=(0.6, -0.4, 1.0)), dict(right=(0.6, -0.3, 1.1)), dict(holding="other")])
def test_no_hand_near_or_free(monkeypatch, k):
    d = pick(TUBE)
    B.add(sess(monkeypatch, TUBE, **k), d)
    assert "band" not in d and B.text(d) == ""


def test_in_the_hand_or_capped(monkeypatch):
    for it, k in ((TUBE, dict(hand="right")), (TUBE, dict(held=True)), (dict(VIAL, cap=dict(on=True)), {})):
        d = pick(it, **k)
        B.add(sess(monkeypatch, it), d)
        assert "band" not in d


def test_the_second_body(monkeypatch):
    from rua.bodies.unitree_h2plus import closing as C2
    monkeypatch.setenv("HOST2_REACH_GRIP", "1")
    assert B.across(C2, "nip", C2.up_in_hand(15.0, 0.0), 17) and B.high(C2, "tip", C2.up_in_hand(15.0, 0.0), 30, 104) is not None
    monkeypatch.setenv("HOST2_REACH_GRIP", "0")
    s = sess(monkeypatch, TUBE)
    monkeypatch.setattr(F, "closing", lambda _s: C2)
    monkeypatch.setenv(B.ENV, "1")
    assert B.behind(s, "qtube50_1", dict(TUBE), "x") == "x"                                                # a body that does not say where its digits meet a thing


def test_with_its_cap_on_the_glass_under_it(monkeypatch):
    monkeypatch.setenv(B.ENV, "1")
    it = dict(TUBE, cap=dict(on=True, r=0.017, lo=[0.6, -0.3, 0.997], hi=[0.6, -0.3, 1.012]))
    t = B.behind(sess(monkeypatch, it), "qtube50_1", dict(it), "x")                        # 0.977 until 12-23 23:50: the 34 mm cap was counted as wide as the 30 mm body
    assert "3 mm or more under its cap (" in t and "palm down: nip 0.965 (tip at no height)" in t and t.endswith("Some mm higher a finger is on the cap.")
    d = pick(it)
    B.add(sess(monkeypatch, it), d)
    assert d["band"]["rows"]["nip"] == pytest.approx(0.965, abs=0.002) and "press on its side, under its cap, with" in B.text(d)


def test_the_poses_named_every_turn_keep_to_the_same_heights(monkeypatch):
    for w, p, r in C.WAYS:
        for h, k in (("left", 1), ("right", -1)):
            assert B._up_of((30.0, p, k * r), h) == pytest.approx(tuple(C.up_in_hand(p, r)), abs=1e-6)
    lo, hi = TUBE["base"], TUBE["top"]
    L = PO.upright(C, ("left", "right"), lo, hi, 0.0296)
    monkeypatch.delenv(B.ENV, raising=False)
    assert B.within(C, L, lo, hi, 0.0296, False) is L
    monkeypatch.setenv(B.ENV, "1")
    M = B.within(C, L, lo, hi, 0.0296, False)
    level = [q for q in M if q["ypr"][1] == 0.0 and q["ypr"][2] == 0.0]
    assert level and all(q["shape"] != "tip" for q in level) and all(q["p"][2] <= 0.989 for q in level if q["shape"] == "nip")
    assert max(q["p"][2] for q in M if q["shape"] == "tip") > 0.989                                      # turned otherwise tip does meet the side
    V = B.within(C, PO.lying(C, ("right",), VIAL["base"], VIAL["top"], 0.0116), VIAL["base"], VIAL["top"], 0.0116, True)
    assert V and {q["shape"] for q in V} == {"nip"} and all(0.951 <= q["p"][2] <= 0.957 for q in V)


@pytest.mark.parametrize("kind", ["place", "pour", "uncap", "recap"])
def test_a_thing_that_fell_in_another_step(monkeypatch, kind):
    d = dict(kind=kind, name=VIAL["n"], hand=None)
    B.add(sess(monkeypatch, VIAL, right=(0.483, -0.187, 0.957)), d)
    assert "closes 18 deg from vial_2ml_5's length" in B.text(d)
    d = dict(kind=kind, name=TUBE["n"], hand=None)                                                      # standing: these steps have their own words
    B.add(sess(monkeypatch, TUBE), d)
    assert "band" not in d


def test_quick_enough_for_the_first_pose(monkeypatch):
    """_pose.py has 1.5 s for a pick's first pose; the heights of a lying thing took 2.8 s of it before 12-23 20:20 and no pose was named."""
    import time
    from rua.bodies.unitree_g1d_dex3 import closing as C

    monkeypatch.setenv("HOST2_GRIP_BAND", "1")
    B.across(C, "nip", (0.0, 0.0, 1.0), 12.0)                                    # the skin is read once
    t = time.process_time()
    assert B.across(C, "nip", (0.0, 0.0, 1.0), 23.0) and time.process_time() - t < 0.6
    assert B.across(C, "tripod_that_is_not_there", (0.0, 0.0, 1.0), 12.0) is None


# ---- 12-23 20:15: the highest height never against the lowest of the start's own line
def kept(s, d, lows, top):
    s._low_kept = {d["n"]: dict(at=list(d["base"]), top=top, lows=lows, none=False, held_in=False)}


@pytest.mark.parametrize("low, rows", [({("nip", "palm down"): 0.977}, 0.987), ({("nip", "palm down"): 0.995}, None), ({("nip", "palm down"): 1.020}, "none"), ({("tip", "palm down"): 0.98}, "none"),
                                       ({("nip", "palm sideways"): 0.98}, "none")])
def test_never_against_the_lowest_height(monkeypatch, low, rows):
    from rua.skills import _low_now as LN

    monkeypatch.setenv(B.ENV, "1")
    monkeypatch.setenv(LN.ENV, "1")
    s, d = sess(monkeypatch, TUBE), pick(TUBE)
    kept(s, TUBE, low, 1.007)
    B.add(s, d)
    LN.add(s, d)
    assert not (d.get("band") and d.get("low_now"))                                  # one of the two speaks for a hand
    if rows == "none":                                                               # an open hand does not get below the top in this turn and shape
        assert not d.get("band")
    elif rows is None:                                                               # it does, but not down to where both press on the side
        assert d["band"]["rows"] == {"nip": None} and "nip at no height" in B.text(d)
    else:
        assert d["band"]["rows"] == {"nip": pytest.approx(rows, abs=0.002)}
    e = pick(dict(TUBE, base=[0.6, -0.28, 0.903], top=[0.6, -0.28, 1.007]))            # moved 20 mm: the start's numbers no longer hold
    s.it.update(base=e["at"], top=e["top"])
    B.add(s, e)
    assert e["band"]["rows"] == {"nip": pytest.approx(0.987, abs=0.002)}


def test_no_heights_behind_in_no_shape(monkeypatch):
    monkeypatch.setenv(B.ENV, "1")
    s, d = sess(monkeypatch, TUBE), dict(TUBE)
    for t in ("qtube50_1 stands in a box: in no shape below its top; power and pinch only so.", "x in no shape more than 6 mm below its top."):
        assert B.behind(s, "qtube50_1", d, t) == t
    p = pick(TUBE)
    B.add(s, p)
    assert not p.get("band")                                                         # nor in the line of every turn
    s2, v = sess(monkeypatch, VIAL), dict(VIAL)
    assert "lies: 12 mm thick" in B.behind(s2, "vial_2ml_5", v, "in no shape below its top.")      # a thing that lies has its own words
