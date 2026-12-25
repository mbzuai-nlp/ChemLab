"""HOST2_GRIP_BAND's upper height at a thing whose cap is WIDER than its body: the finger comes down from above and meets the cap's edge first (rehearsal of next_g4, slot 67 k 159)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.skills import _band as B, _facts as F, _low_now as LN

UP = {n: up for n, up in B._ways(C)}


def tube(base=0.903, tall=0.104, r=0.015, cap_r=0.017, cap_h=0.014, on=True):           # the 50 mL tube of lab 2: cap's lower edge at z 1.004, its top at 1.018
    p = np.array([0.625, -0.366, 0.0])
    return {"n": "x_1", "base": p + [0, 0, base], "top": p + [0, 0, base + tall], "r": r, "h": tall, "tilt": 0.0, "held": None,
            "cap": dict(on=on, r=cap_r, h=cap_h, lo=p + [0, 0, 1.004], hi=p + [0, 0, 1.018])}


def test_which_caps_count():
    assert B.cap_of(dict(on=True, r=0.017, h=0.014), 30.0) == (34.0, 14.0)
    assert B.cap_of(dict(on=False, r=0.017, h=0.014), 30.0) is None and B.cap_of(None, 30.0) is None
    assert B.cap_of(dict(on=True, r=0.0055, h=0.006), 12.0) is None                       # a 2 mL vial's cap is no wider than its glass


def test_the_wider_cap_moves_the_height_down_and_a_slim_one_does_not():
    assert B.high(C, "nip", UP["palm down"], 30, 101) == 20.0 and B.high(C, "nip", UP["palm down"], 30, 101, (34.0, 14.0)) == pytest.approx(32, abs=2)
    assert B.high(C, "nip", UP["pitch 15"], 30, 101) == 8.0 and B.high(C, "nip", UP["pitch 15"], 30, 101, (34.0, 14.0)) == pytest.approx(14, abs=2)
    for s, w in (("nip", "palm down"), ("nip", "pitch 15"), ("tip", "pitch 15"), ("nip", "pitch 45")):
        assert B.high(C, s, UP[w], 23, 50, (20.0, 8.0)) == B.high(C, s, UP[w], 23, 50)     # never higher than the body alone says
        assert B.high(C, s, UP[w], 17, 100, (20.0, 12.0)) > B.high(C, s, UP[w], 17, 100)


def test_the_list_of_the_start(monkeypatch):
    for k, v in (("HOST2_GRIP_BAND", "1"), (LN.RANGE, "1"), ("HOST2_GRIP_APART", "0"), ("HOST2_GRIP_SLANT", "0")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    s = NS(step={"verb_class": "pick"})
    assert LN.span(s, C, tube(), [(0.978, "nip"), (0.990, "tip")], "palm down") == "nip 0.978 (a finger on its cap), tip 0.990 (a finger on its cap)"      # told before: 0.978 to 0.984
    t = LN.span(s, C, tube(), [(0.974, "nip"), (0.986, "tip")], "pitch 15")
    assert t.startswith("nip 0.974 to 0.9") and float(t[13:18]) == pytest.approx(0.990, abs=0.002) and t.endswith("tip 0.986 (a finger on its cap)")
    assert LN.span(s, C, tube(on=False), [(0.978, "nip")], "palm down") == "nip 0.978 to 0.987"                                                              # no cap on it: as it was
