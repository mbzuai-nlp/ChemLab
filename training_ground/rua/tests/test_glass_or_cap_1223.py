"""HOST2_GLASS_OR_CAP: a pick of a capped bottle: where the closing digits meet the glass and where the cap (lab 1 k 57 dodecane_100ml, k 10 isoamyl_alcohol_250ml in the shelf)."""
import re
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.bodies.unitree_g1d_dex3 import parts_met as PM
from rua.skills import _facts as F
from rua.skills import _glass_or_cap as G


def bottle(foot=1.398, wide=0.056, high=0.105, cap=(0.058, 0.027), on=True, x=0.689, y=0.229):
    p = lambda z: np.array([x, y, z])                                   # noqa: E731
    c = None if cap is None else {"on": on, "r": cap[0] / 2, "lo": p(foot + high - cap[1]), "hi": p(foot + high), "h": cap[1]}
    return {"n": "b", "base": p(foot), "top": p(foot + high - 0.003), "r": wide / 2, "cap": c, "held": None, "tilt": 0.0}


@pytest.fixture
def line(monkeypatch):
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "at", lambda s, p: [round(float(c), 3) for c in p])
    monkeypatch.setattr(F, "ring_top", lambda s, d: None)
    monkeypatch.setattr(F, "holder_top", lambda *a, **k: None)
    monkeypatch.setattr(F, "low_turned", lambda *a: None)

    def f(on, d, cls="pick"):
        monkeypatch.setenv(G.ENV, on)
        return F.low_line(NS(ad=None, bs=None, ctx={}, step={"verb_class": cls}), "bottle", d)
    return f


def test_the_shelf_bottle(line):
    a, b = line("0", bottle()), line("1", bottle())
    print(b)
    assert b.startswith(a) and "glass" not in a
    t = b[len(a):]
    assert "Its cap begins at z 1.476" in t
    z = float(re.search(r"grip point at z ([\d.]+) or lower", t)[1])
    assert 1.460 <= z <= 1.470                                          # the glass ends at 1.476; the named lowest height there is 1.444
    assert "palm down (level or pitch_deg 15)" in t and "closes on the cap instead" in t and t.count("pinch and power") <= 1 + line("0", bottle()).count("pinch and power")


def test_said_nowhere_else(line):
    for d, cls in ((bottle(cap=None), "pick"), (bottle(on=False), "pick"), (bottle(wide=0.028, high=0.120, cap=(0.030, 0.014)), "pick"), (bottle(), "place")):
        assert line("1", d, cls) == line("0", d, cls)


def test_two_recorded_grips():
    """run3 slot 6 k 57: palm to the side at 1.449 (51 mm over the foot): thumb and middle finger on the glass, it came up; run4 slot 4 k 57 and 27 more: palm down at 67 mm: a finger on the cap's top."""
    up = lambda p, r: tuple(round(float(x), 3) for x in C.up_in_hand(p, r))      # noqa: E731
    ask = lambda s, u, z: PM.both_on_glass(s, u, 28.0, 29.0, 78, 105, z, z)       # noqa: E731
    assert ask("pinch", up(0, -90), 51)[1][0] and ask("power", up(0, -90), 51)[1][0]
    assert not ask("power", up(0, 0), 67)[0][0] and not ask("pinch", up(0, 0), 62)[0][0]


def test_without_the_hands_shape(line, monkeypatch):
    monkeypatch.setattr(C, "__name__", "rua.bodies.no_such_body.closing")
    d = bottle()
    assert line("1", d) == line("0", bottle())
