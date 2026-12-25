"""a pick's facts do not name shapes a thing this thin slips out of (HOST2_THIN_FACT, spec.SLIPS_BELOW_M: measured)."""
import types

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _facts as F


def tube(r):
    return dict(n="nmr_tube_2", base=np.array([0.53, 0.27, 0.956]), top=np.array([0.53, 0.27, 1.14]), r=r, h=0.184, tilt=0.0, held=False, cap=None)


def line(monkeypatch, r, on):
    monkeypatch.setenv("HOST2_THIN_FACT", on)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "shape_points", lambda sess: {k: np.zeros(3) for k in ("tip", "nip", "pinch", "power")})
    asked = []

    def low_clear(bs, h, xy, zz, rows, wide, names):
        asked.extend(k for k, *_ in rows)
        return [1.0 for _ in rows]
    ad = types.SimpleNamespace(low_clear=low_clear, hands=lambda bs: ("left", "right"))
    return F.low_in_rack(types.SimpleNamespace(ad=ad, bs=None), "nmr_tube_2", tube(r), C, {"name": "Clamp", "z": 0.971}, 0.956, 1.14), set(asked)


def test_thin_thing_names_only_the_shapes_that_hold_it(monkeypatch):
    s, asked = line(monkeypatch, 0.0025, "1")
    assert asked == {"tip", "nip"} and "power" not in s and "pinch" not in s and "tip 1.000" in s and "slips" not in s


@pytest.mark.parametrize("r,on", [(0.0025, "0"), (0.0085, "1"), (0.006, "1")])
def test_nothing_changes_when_off_or_for_a_wider_thing(monkeypatch, r, on):
    s, asked = line(monkeypatch, r, on)
    assert asked == {"tip", "nip", "pinch", "power"} and "power 1." in s and "pinch 1." in s


def test_measured_widths():
    assert C.slips("pinch", 0.005) and C.slips("power", 0.007) and not C.slips("pinch", 0.012) and not C.slips("tip", 0.005) and not C.slips("nip", 0.002)


def test_value_2_leaves_them_out_at_12_mm_and_not_at_17(monkeypatch):
    """the 12 mm neck of a gas sorption tube: 0 of 50 lifts in pinch and power, 33 of 44 in tip."""
    s, asked = line(monkeypatch, 0.006, "2")
    assert asked == {"tip", "nip"} and "power" not in s and "pinch" not in s and "tip 1.000" in s
    s, asked = line(monkeypatch, 0.0085, "2")
    assert asked == {"tip", "nip", "pinch", "power"}
    assert C.slips("pinch", 0.012) and not C.slips("tip", 0.012) and not C.slips("power", 0.0145)
    monkeypatch.setenv("HOST2_THIN_FACT", "1")
    assert not C.slips("pinch", 0.012) and C.slips("pinch", 0.005)


@pytest.mark.parametrize("on,named", [("1", False), ("0", True)])
def test_the_heights_leave_them_out_too(monkeypatch, on, named):
    """12-23 04:01, lab 4's magnet, read from the running lab with the switch on: the first sentence named tip and nip alone, the heights after it power and pinch as before."""
    monkeypatch.setenv("HOST2_THIN_FACT", on)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "closing", lambda sess: C)
    monkeypatch.setattr(F, "ring_top", lambda sess, d: 1.07)
    monkeypatch.setattr(F, "holder_top", lambda *a: None)
    monkeypatch.setattr(F, "low_turned", lambda *a: None)
    s = F.low_line(None, "nmr_tube_2", tube(0.0025))
    assert "tip" in s and "nip" in s and ("power" in s) is named and ("pinch" in s) is named


# ------------------------------------------------------------------------------------------- HOST2_RACK_FACT, HOST2_PART_OPEN
def rack(monkeypatch, low, on="1", part="0", thin="1", old_body=False, r=0.0035):
    for k, v in (("HOST2_THIN_FACT", thin), ("HOST2_RACK_FACT", on), ("HOST2_PART_OPEN", part)):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "at", lambda sess, p: [float(c) for c in p])
    monkeypatch.setattr(F, "shape_points", lambda sess: {k: np.zeros(3) for k in ("tip", "nip", "pinch", "power")})
    way = {h: {tuple(np.round(HW.rot_ypr(0.0, p, q), 6).flatten()): w for w, p, q in C.ways_of(h)} for h in ("left", "right")}

    def low_clear(bs, h, xy, zz, rows, wide, names, opens=None, over=False):
        return [low(h, k, way[h][tuple(np.round(R, 6).flatten())], bool(opens)) for k, _g, R in rows]
    ad = types.SimpleNamespace(low_clear=(lambda bs, h, xy, zz, rows, wide, names: low_clear(bs, h, xy, zz, rows, wide, names)) if old_body else low_clear, hands=lambda bs: ("left", "right"))
    return F.low_in_rack(types.SimpleNamespace(ad=ad, bs=None), "nmr_tube_2", tube(r), C, {"name": "Clamp", "z": 0.971}, 0.956, 1.14)


def test_both_hands_are_asked_and_said_apart_where_they_differ(monkeypatch):
    """Lab 4's clamp, 12-23 04:52: the left hand meets the waste bottle with the palm sideways, the right hand gets down to 1.03."""
    s = rack(monkeypatch, lambda h, k, w, part: None if h == "left" and w == "palm sideways" else 1.03)
    left, right = s.split("Left hand: ")[1].split(". Right hand: ")
    assert left.endswith("Not below its top: fingers forward, palm right") and "palm left" not in left and right.startswith("fingers forward, palm left: nip 1.030, tip 1.030; ")
    assert "mirror" not in s and "pinch" not in s and "power" not in s
    s = rack(monkeypatch, lambda h, k, w, part: 1.03 if h == "left" else 1.033)          # alike: said once, the higher of the two
    assert "hand: " not in s and "palm left or right: nip 1.033, tip 1.033" in s


def test_the_things_own_top_is_counted(monkeypatch):
    """12-23 04:49, by hand: with the tube's top at 1.139 the hand, palm down, stopped on its cap; the line named 1.000 for it."""
    s = rack(monkeypatch, lambda h, k, w, part: 1.0)
    for w, name in (("palm down", "fingers forward, palm down"), ("pitch 15", "the same with pitch_deg 15")):
        lim = 1.14 - C.under_top("tip", w, 0.0035) + F.REACHED_M
        assert lim > 1.05 and f"tip {lim:.3f}" in s.split(name + ": ")[1].split(";")[0]
    assert "palm left or right: nip 1.000, tip 1.000" in s


def test_part_open_is_said_where_it_gets_lower(monkeypatch):
    low = lambda h, k, w, part: 1.102 if part and k == "tip" and w == "palm down" else None      # noqa: E731 - the NMR rack, 04:44
    s = rack(monkeypatch, low, part="1")
    assert s.endswith("in no shape below its top. Open only part of the way down there (value -0.3: tip 18 mm): fingers forward, palm down: tip 1.102.")
    for kw in (dict(part="0"), dict(part="1", old_body=True), dict(part="1", on="0")):
        assert "value -0.3" not in rack(monkeypatch, low, **kw)
    assert "value -0.3" not in rack(monkeypatch, lambda h, k, w, part: 1.03, part="1")   # no lower than open all the way


def test_wider_things_keep_their_words(monkeypatch):
    s = rack(monkeypatch, lambda h, k, w, part: 1.03, r=0.0085)
    assert "power" in s and s.endswith("power and pinch only with the palm left or right: with the palm down it goes in between their two fingers.")
    assert "mirror image" in rack(monkeypatch, lambda h, k, w, part: 1.03, on="0")       # off: the line as it was
