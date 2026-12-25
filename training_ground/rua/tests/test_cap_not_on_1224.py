"""HOST2_CAP_NOT_ON (rua/skills/_cap_sits.py): a loose cap in the grip is told "on the mouth" only where it is on it."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _cap_sits as CI, _now as NW, _reward as RW
from rua.skills.uncap import judge as J

R, H, TOP = 0.022, 0.0135, 0.169                       # a GL45 cap's radius and half height; the rim over the bench


def rx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


@pytest.fixture()
def room(monkeypatch):
    """bottle b upright; its cap's middle at side, up (mm) from the middle of the rim, turned tilt deg; the cap gripped by the right hand, 80 mm of air under it"""
    monkeypatch.setenv("HOST2_CAP_NOT_ON", "1")
    box = {"b": (np.array([0.0, 0.0, TOP / 2]), np.eye(3), np.array([0.05, 0.05, TOP / 2]))}
    monkeypatch.setattr(RW, "item_box", lambda inner, n: box.get(n))
    monkeypatch.setattr(NW, "_on", lambda s, n, w: ("on the bench or a shelf", 80.0))
    s = NS(inner=None, bs=None, ctx={"cap_watch": NS(by=lambda: ["b"])}, ad=NS(observe=lambda bs: {"hands": {"right": {"opening_m": 0.045, "holding": None, "gripped": "b_cap"}}}))

    def put(side, up, tilt=0.0):
        box["b_cap"] = (np.array([1e-3 * side, 0.0, TOP + 1e-3 * up]), rx(tilt), np.array([R, R, H]))
        return NW._laid(s, "b_cap", "right", 44.0)
    return NS(put=put, s=s, box=box)


ON = [(4, 3, 0, "thread start"), (9, 11, 0, "resting on the rim, a little beside"), (0, 13.5, 180, "open side up, flat on the rim"), (18, 12, 25, "leaning on the rim")]
OFF = [(40, 10, 0, "beside the mouth, as run6 calcination v95 (a wider cap, 57 mm)"), (0, 38, 0, "held 24 mm over the rim"), (15, 40, 30, "run6 calibration v83: a finger rests on the bottle"), (30, 0, 0, "against the neck")]


@pytest.mark.parametrize("side,up,tilt,what", ON)
def test_on_the_mouth_is_as_before(room, monkeypatch, side, up, tilt, what):
    g = room.put(side, up, tilt)
    assert g["on"] == "on the mouth" and "off_mouth" not in g, what
    monkeypatch.setenv("HOST2_CAP_NOT_ON", "0")
    assert room.put(side, up, tilt) == g


@pytest.mark.parametrize("side,up,tilt,what", OFF)
def test_beside_or_over_it_is_not_on_it(room, monkeypatch, side, up, tilt, what):
    g = room.put(side, up, tilt)
    wide = J.cap_on_mouth(None, "b")
    assert wide is True and g == {"open_mm": 45.0, "wide_mm": 44.0, "on": "", "off_mouth": ["b"]}, what      # the judge's wide net has it: what the words came from
    monkeypatch.setenv("HOST2_CAP_NOT_ON", "0")
    assert room.put(side, up, tilt) == {"open_mm": 45.0, "wide_mm": 44.0, "on": "on the mouth"}


def test_not_known_is_as_before(room):
    del room.box["b"]
    assert CI.sits(None, "b") is None and CI.off(room.s, "b_cap") == {}
    assert CI.touching(NS(ctx={})) == [] == CI.touching(NS(ctx=None))


def test_the_line(monkeypatch):
    of = {"name": "b", "at": [0.5, -0.2, 0.9], "tilt": 0.0, "up_mm": 0.0, "side_mm": 0.0, "hand": None, "held": False, "how": "up", "on": "at hood_pad:P2", "gap_mm": 0.0}
    d = {"name": "b", "on": False, "turned": 0.0, "asked": 360.0, "closing": True, "at": [0.827, 0.251, 1.098], "hand": "right", "of": of, "hands": [], "seat_mm": 61.0, "to_seat": [0.036, 0.045, -0.021], "tilt": 0.0, "seated": False}
    for words in (True, False):
        monkeypatch.setattr(NW, "CAP_WORDS", words)
        t = NW._t_cap(dict(d, laid={"open_mm": 45.0, "wide_mm": 44.0, "on": "", "off_mouth": ["b"]}))
        assert ": off, in the right hand's grip, touching b, not on the mouth, 61 mm from its seat on the mouth, which is [+0.036, +0.045, -0.021] from where it is" in t and "still on" not in t
        assert ": off, in the right hand's grip, not on the mouth, 61 mm" in NW._t_cap(dict(d, laid={"open_mm": 45.0, "wide_mm": 44.0, "on": "", "off_mouth": []}))
        u = NW._t_cap(dict(d, uncounted=True, laid={"open_mm": 45.0, "wide_mm": 44.0, "on": "", "off_mouth": ["b"]}))
        assert "the right hand closed on it but not gripping it as the thread counts it (45 mm open, the cap is 44 mm across), touching b, not on the mouth" in u
