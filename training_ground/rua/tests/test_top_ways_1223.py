"""HOST2_TOP_WAYS (rua/skills/_top_ways.py): "in no shape below its top" is followed by how a hand does stand clear just under that top."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.host2 import hand_words as HW
from rua.skills import _facts as F
from rua.skills import _top_ways as TW
from rua.tests.test_doors6_1223 import ses  # noqa: F401 - the robot's model without a simulator


def scene(monkeypatch, clear):
    asked = []

    def openings(bs, h, poses, tried=None):
        out = {}
        for k, (_xyz, R) in poses.items():
            p = HW.shift(_xyz, HW.quat(R), C.of_hand(C.grip_from_point(k), h))
            asked.append((h, k, round(p[2], 3)))
            out[k] = [0.05] if clear(h, k, HW.facing(HW.quat(R)), p) else []
        return out
    ad = NS(hands=lambda bs: ("left", "right"), openings=openings, open_words=lambda k, v: f"{k} open {1e3 * max(v):.0f} mm (value 1.00)")
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: {k: C.grip_from_point(k) for k in ("pinch", "power", "tip", "nip")})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    d = {"n": "v", "base": np.array([0.5, 0.2, 0.90]), "top": np.array([0.5, 0.2, 1.00]), "r": 0.01, "cap": None, "held": None, "tilt": 0.0}
    return NS(ad=ad, bs=None), d, asked


def test_the_way_that_is_clear_is_named_at_the_lowest_height_that_is(monkeypatch):
    s, d, _ = scene(monkeypatch, lambda h, k, w, p: h == "left" and k == "tip" and w.startswith("fingers forward-down"))
    t = TW.line(s, "v", d)
    assert t.startswith(" With its grip point 10 mm under that top (z 0.990) a hand does stand clear from where the robot stands") and "Left hand: fingers forward-down, palm down-back: tip open 50 mm (value 1.00)" in t and "Right" not in t
    s, d, asked = scene(monkeypatch, lambda h, k, w, p: k == "nip" and p[2] > 0.995)
    t = TW.line(s, "v", d)
    assert "3 mm under that top (z 0.997)" in t and "Left hand" in t and "Right hand" in t and {z for *_x, z in asked} == {0.99, 0.993, 0.995, 0.997}
    s, d, asked = scene(monkeypatch, lambda h, k, w, p: h == "left" and k == "tip" and p[2] > 0.992)
    t = TW.line(s, "v", d)
    assert "7 mm under that top (z 0.993)" in t and {z for h, _k, z in asked if h == "right"} == {0.997}          # a hand that is not clear at the highest place is not asked again


def test_none_is_said_too_and_an_opening_the_thing_does_not_go_into_does_not_count(monkeypatch):
    s, d, _ = scene(monkeypatch, lambda *a: True)
    d["r"] = 0.024
    assert "no hand stands clear either" in TW.line(s, "v", d)
    s, d, _ = scene(monkeypatch, lambda *a: False)
    assert "3 mm under that top no hand stands clear either" in TW.line(s, "v", d) and TW.line(s, "v", dict(d, held="left")) == ""


@pytest.mark.parametrize("on, text, want", [("0", "x in no shape below its top.", 0), ("1", "x in no shape below its top.", 1), ("1", "palm down: tip 0.95.", 0), ("1", "in no shape below its top. Open only part of the way down there: tip", 0),
                                            ("1", None, 0)])
def test_only_where_no_height_is_named_and_only_with_the_switch(on, text, want, monkeypatch):
    monkeypatch.setenv(TW.ENV, on)
    monkeypatch.setattr(F, "_low_line", lambda *a: text)
    monkeypatch.setattr(TW, "line", lambda *a: " MORE")
    assert F.low_line(None, "x", {}) == (text + " MORE" if want else text)


def closes(monkeypatch, s, low):
    monkeypatch.setenv(TW.ENV, "2")
    s.ad.low_clear = lambda bs, h, xy, zz, rows, wide, names, opens=None, over=False: [zz[0] if low(h, k, zz[0], opens[k]) else None for k, _g, _R in rows]


def test_two_names_only_heights_at_which_the_hand_is_clear_while_it_closes(monkeypatch):
    """run4, 2 mL vials in the GC's place: told 10 mm under the top, 5 of 66 closings there gripped, in 55 a digit stopped on the rim."""
    s, d, asked = scene(monkeypatch, lambda h, k, w, p: k in ("tip", "nip"))
    monkeypatch.setenv(TW.ENV, "1")
    assert "10 mm under that top" in TW.line(s, "v", d) and "closes" not in TW.line(s, "v", d)          # one asks the open hand alone, as before
    closes(monkeypatch, s, lambda h, k, z, o: k == "nip" and z >= 0.992 and o == 0.05)
    t = TW.line(s, "v", d)
    assert "7 mm under that top (z 0.993) a hand does stand clear from where the robot stands, open and while it closes on the 20 mm (hand, wrist" in t and "nip" in t and "tip" not in t
    closes(monkeypatch, s, lambda h, k, z, o: k == "tip" and z >= 0.999)
    assert "With its grip point level with that top (z 1.000) a hand does stand clear" in TW.line(s, "v", d)
    closes(monkeypatch, s, lambda *a: False)                                                              # the open hand is clear, the closing one nowhere: no height is told
    assert TW.line(s, "v", d) == ""
    s.ad.low_clear = lambda *a, **k: None                                                                 # a body that does not say
    assert TW.line(s, "v", d) == ""
    s, d, _ = scene(monkeypatch, lambda *a: False)
    closes(monkeypatch, s, lambda *a: False)
    assert "3 mm under that top no hand stands clear either" in TW.line(s, "v", d)


def test_the_hands_own_links_over_the_gc_vials_rim(monkeypatch, ses):  # noqa: F811
    """The robot's hand over a 12 mm vial whose hole's rim ends 19 mm under its top.  Run3 and run4: tip, palm down, 10 mm under the top gripped 0 of 17, level with it 6 of 6; nip 0 of 8 and, 8 mm under, 1 of 1."""
    from rua.bodies._twohand import around as AR
    from rua.bodies._twohand.roomshapes import RoomShapes
    from rua.bodies.unitree_g1d_dex3 import around as AW
    from rua.bodies.unitree_g1d_dex3 import kin as KM
    from rua.bodies.unitree_g1d_dex3 import spec as S
    from rua.host2 import bodies as BO

    x, y, top, rim, w, r = 0.428, 0.071, 1.354, 1.335, 0.012, 0.007

    def box(lo, hi):
        m = np.eye(4)
        m[:3, :3], m[3, :3] = np.diag(np.subtract(hi, lo)), 0.5 * np.add(hi, lo)
        return "/World/envs/env_0/gc/plate", -1, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m
    rs = RoomShapes.of_rows([box((x - w, y + r, 1.31), (x + w, y + w, rim)), box((x - w, y - w, 1.31), (x + w, y - r, rim)), box((x + r, y - r, 1.31), (x + w, y + r, rim)),
                             box((x - w, y - r, 1.31), (x - r, y + r, rim))])
    f = AR.Finder(AW.body_of(ses.K, KM.ROOT), lambda: rs)
    monkeypatch.setattr(AW, "finder", lambda s: f)
    monkeypatch.setattr(AW, "on", lambda: True)
    ses.M, ses.q = {h: np.array(S.PALM_IN_HAND[h]) for h in ("left", "right")}, ses.tgt.copy()
    ses.root_R, ses.root_p = np.eye(3), ses.pAc.copy()
    zz = [top + 0.008 - 0.001 * i for i in range(20)]
    low = dict(zip(("tip", "nip"), object.__new__(BO.G1D).low_clear(ses, "right", (x, y), zz, [(k, C.of_hand(C.grip_from_point(k), "right"), HW.rot_ypr(0.0, *dict((n, (p, q)) for n, p, q in C.ways_of("right"))["palm down"]))
                                                                                         for k in ("tip", "nip")], 0.012, ())))
    assert -0.009 < low["tip"] - top <= 0.0005 and -0.009 < low["nip"] - top < -0.002                    # neither is clear 10 mm under the top, both are at it
