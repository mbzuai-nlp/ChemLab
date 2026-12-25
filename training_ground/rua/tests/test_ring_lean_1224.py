"""HOST2_RING_LEAN (default 0): a spatula leaning in the hand goes back through its stand's ring only upright: from which lean the upright turn is named.  On copies of recorded turns."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robot_harness.core.paths import setup_chemlab

from rua.tests import needs  # noqa: E402
needs.lab()
setup_chemlab()

from rua.host2 import hand_words as HW  # noqa: E402
from rua.skills import _facts as F, _now as NW, _rare as RA  # noqa: E402

LONG = {"spoon_m": (-0.1205, 0.0, 0.00075), "spoon_r_m": 0.0025, "spoon_half_len_m": 0.0045}
SHORT = {"spoon_m": (-0.0705, 0.0, 0.00125), "spoon_r_m": 0.0045, "spoon_half_len_m": 0.0045}
ENV = "HOST2_RING_LEAN"
# recorded turns, every load in: the hand, its turn, the spoon's centre, the lean, the way from the tool's origin to its place in the stand, the hand's place as it was told then, the ring
ROWS = {
    "k411 p1 turn 9, lost at the ring": (LONG, [0.579, -0.312, 1.000], (-1, 0, 90), [0.591, -0.318, 0.845], 5, [0.49, 0.87, 0.0], [0.0, 0.0, -0.078], [0.579, -0.312, 0.922], 12.4986),
    "k411 b3 turn 7, lost at the ring": (LONG, [0.574, 0.180, 1.018], (0, 0, 90), [0.589, 0.174, 0.856], 6, [0.40, 0.92, 0.0], [0.004, -0.492, -0.088], [0.578, -0.312, 0.930], 12.4986),
    "k250 b1 turn 3, gave way": (LONG, [0.645, 0.305, 1.060], (0, 0, 90), [0.665, 0.320, 0.910], 9, [-0.58, 0.81, 0.0], [-0.067, -0.622, -0.141], [0.578, -0.317, 0.919], 12.4986),
    "lab 3 k 10, run6, 5 deg": (SHORT, [0.558, -0.281, 1.077], (-11, 12, 5), [0.568, -0.274, 0.944], 5, [-0.68, 0.73, 0.0], [-0.021, -0.056, -0.036], [0.537, -0.337, 1.041], 11.4991),
    "run6, 1 deg, went in": (LONG, [0.649, 0.308, 1.010], (0, 7, 4), [0.652, 0.306, 0.834], 1, [0.58, 0.81, 0.0], [-0.068, -0.620, -0.066], [0.581, -0.312, 0.944], 12.4986),
}


def turned(about, deg, v):
    u, t = np.asarray(about, float) / np.linalg.norm(about), math.radians(deg)
    v = np.asarray(v, float)
    return v * math.cos(t) + np.cross(u, v) * math.sin(t) + u * float(u @ v) * (1.0 - math.cos(t))


def told(row, monkeypatch):
    """(hand_at, hand_ypr, the tool's origin now, where that comes, the rigid tool's spoon beside the ring's middle when the hand stands there, mm)."""
    spec, g, ypr, at, deg, about, way, _, across = row
    monkeypatch.setattr(RA, "ring", lambda s, t: {"up_mm": 66.5, "across_mm": across})
    tu = NS(verb="scrape", tool=NS(spec=spec))
    up = turned(about, -deg, (0.0, 0.0, 1.0))                      # the tool's axis: upright after the turn that is told
    p0 = np.asarray(at, float) - spec["spoon_m"][0] * up
    q = HW.quat(HW.rot_ypr(*[float(a) for a in ypr]))
    xyz, y = NW.hand_for(g, q, {"deg": deg, "about": about}, NW._lean_most(None, tu, "back"), [float(c) for c in p0], way)
    D = np.asarray(HW.rot_ypr(*[float(a) for a in (y or ypr)]), float) @ np.asarray(HW.rot_ypr(*[float(a) for a in ypr]), float).T
    spoon = np.asarray(xyz, float) + D @ (np.asarray(at, float) - np.asarray(g, float))
    return xyz, y, float(np.hypot(*(spoon - p0 - np.asarray(way, float))[:2])) * 1e3


def test_the_reckoning():
    assert RA.through(LONG, 12.5) == pytest.approx(1.72, abs=0.01)
    assert RA.through(SHORT, 11.5) == 1.0                          # 0.95: not finer than the whole degrees that are told
    assert RA.through(LONG, 30.5) == pytest.approx(5.86, abs=0.02)   # the rack's wide holes
    assert RA.through(LONG, 4.0) == 1.0                            # a ring narrower than the spoon


def test_off_the_words_are_the_recorded_ones(monkeypatch):
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    monkeypatch.delenv(ENV, raising=False)
    for name, row in ROWS.items():
        xyz, y, beside = told(row, monkeypatch)
        assert y is None and xyz == pytest.approx(row[7], abs=0.0021), name
        if row[4] >= 5:
            assert beside > 0.5 * row[8] - 1e3 * row[0]["spoon_r_m"], name      # the spoon meets the ring
    assert told(ROWS["k411 p1 turn 9, lost at the ring"], monkeypatch)[2] == pytest.approx(10.5, abs=1.0)      # 10.3 mm in the record


def test_on_the_spoon_of_each_leaning_one_comes_through(monkeypatch):
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    monkeypatch.setenv(ENV, "1")
    for name, row in ROWS.items():
        xyz, y, beside = told(row, monkeypatch)
        if row[4] <= 1:
            assert y is None and xyz == pytest.approx(row[7], abs=0.0021), name                 # as before
            continue
        free = 0.5 * row[8] - 1e3 * row[0]["spoon_r_m"]
        assert y is not None and beside < max(free, 1.6), (name, beside, free)          # (places are told to 1 mm, turns to 1 deg: 1.6)


def test_only_a_spatulas_way_back(monkeypatch):
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    monkeypatch.setenv(ENV, "1")
    asked = []
    monkeypatch.setattr(RA, "ring", lambda s, t: asked.append(1) or {"up_mm": 66.5, "across_mm": 12.5})
    sc, pi = NS(verb="scrape", tool=NS(spec=LONG)), NS(verb="pipette", tool=NS(spec={}))
    assert [NW._lean_most(None, sc, w) for w in ("draw", "release")] == [45.0, 45.0] and [NW._lean_most(None, pi, w) for w in ("draw", "release", "back")] == [7.0, 45.0, 10.0] and not asked
    assert NW._lean_most(None, sc, "back") == pytest.approx(1.72, abs=0.01)
    monkeypatch.setattr(RA, "ring", lambda s, t: None)                                          # no ring found there
    assert NW._lean_most(None, sc, "back") == 10.0
    monkeypatch.setattr(RA, "ring", lambda s, t: 1 / 0)
    assert NW._lean_most(None, sc, "back") == 10.0
    monkeypatch.setenv("HOST2_RARE_FACTS", "0")
    assert NW._lean_most(None, sc, "back") == 10.0


def _line(monkeypatch, ring_on):
    monkeypatch.setenv("HOST2_RARE_FACTS", "1")
    monkeypatch.setenv("HOST2_TRUE_WORDS", "1")
    monkeypatch.setenv(ENV, ring_on)
    spec, g, ypr, at, deg, about, way, _, across = ROWS["k411 p1 turn 9, lost at the ring"]
    xyz, y, _ = told(ROWS["k411 p1 turn 9, lost at the ring"], monkeypatch)
    monkeypatch.setattr(F, "model_xyz", lambda s, h: list(g))
    q = HW.quat(HW.rot_ypr(*[float(a) for a in ypr]))
    sess = NS(bs=None, reward_mem={}, ad=NS(observe=lambda bs: {"hands": {"right": {"quat_xyzw": q}}}), inner=None)
    tu = NS(verb="scrape", name="spat", tool=NS(spec=spec), phase=lambda n, w: None)
    d = {"name": "tool_longspatula_bench", "verb": "scrape", "hand": "right", "held": True, "docked": False, "loaded": False, "from": "watch_glass_1", "to": "hs_vial_20ml_3", "done": 10, "loads": 10, "spilled": False,
         "off_mm": 77.6, "ml": None, "at": at, "end": "the spoon's centre", "lean": {"deg": deg, "about": about}, "next": {"what": "back", "way": way, "now_first": False, "over": False, "hand_at": xyz, "hand_ypr": y}}
    NW.tip_more(sess, tu, "right", d, d["next"], [0.0, 0.0, 0.0], [0.0, 0.0, 0.15])
    return NW._t_tool(d), d


def test_the_line(monkeypatch):
    off, _ = _line(monkeypatch, "0")
    assert "its spoon is 10 mm over that ring once the right hand is at [0.579, -0.312, 0.989], turned as now; from there 66 mm straight down the tool is in its place, once the right hand is at [0.579, -0.312, 0.922]" in off
    assert "beside" not in off
    on, d = _line(monkeypatch, "1")
    assert "its spoon is 10 mm over that ring, upright, once the right hand is at [" in on and ", ypr [" in on and "straight down the tool is in its place" in on
    assert "at these places turned as now, not to that ypr, the tool leans on and the spoon's centre comes 14 mm beside" in on and d["next"]["ring"]["lean_most"] == 1.7
    assert on.index("straight down") < on.index("14 mm beside") < on.index("let go within 25 mm and 12 deg")
