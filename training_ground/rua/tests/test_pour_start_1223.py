"""HOST2_POUR_START (rua/skills/pour/more.py): the tilt at which a pour starts, against the build's own liquid model and the judge's own count."""
import math
import re
import sys
import types

import pytest

from rua.skills import _now as NW
from rua.skills.pour import judge as J, more as PM
from rua.tests.test_pour_more_1223 import BUILD, LITRE, NS, TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is the fixture

pytestmark = pytest.mark.skipif(not (BUILD / "pour_check.py").exists(), reason="the build is not on this machine")
VIAL, CUVETTE = "labware.agilent_vial_2ml_screw", "labware.hellma_100_10_40_quartz_cuvette"
OUT = r"start to leave at a tilt of ([\d.]+) deg(?: \(([\d.]+) mL has left at ([\d.]+) deg\))?"


@pytest.fixture()
def on(pc, monkeypatch):      # noqa: F811
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.setenv("HOST2_POUR_START", "1")
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied.crosswalk", types.SimpleNamespace(asset_spec=lambda a: {}))
    return pc


def lost(pc, asset, fill, deg):      # noqa: F811
    return fill - 1e6 * pc.retained_m3(pc.profile(asset), math.radians(deg))


def judged(s, fill, track=()):
    """The step as the judge holds it: what it held to begin with, and its track."""
    s.ctx.update(fill0=(fill, ""), pour_watch=NS(src="src", tgt="tgt", track=list(track)))
    return s


@pytest.mark.parametrize("asset,fill,apart", [(VIAL, 1.99, True), (CUVETTE, 2.9663, True), (CUVETTE, 3.04, True), (TUBE, 10.02, False), (TUBE, 0.31, False), (LITRE, 947.03, False)])
def test_nothing_leaves_up_to_the_told_start(on, monkeypatch, asset, fill, apart):
    s = judged(world(on, monkeypatch, asset, (0.5, 0.0, 1.2), turned((1, 0, 0), 5.0)), fill)
    m = re.search(OUT, t := line(s, reading(round(fill, 1), round(fill, 1))))
    assert m and bool(m[3]) == apart, t
    first = float(m[1])
    assert lost(on, asset, fill, first) <= 1e-9 and lost(on, asset, fill, first + 1.0) > 0.0                         # true, and not a degree too low
    if apart:
        assert m[2] == "0.1" and lost(on, asset, fill, float(m[3]) - 0.5) < 0.1 < lost(on, asset, fill, float(m[3]) + 0.5)


def test_off_is_the_old_line(on, monkeypatch):
    s = judged(world(on, monkeypatch, VIAL, (0.5, 0.0, 1.2), turned((1, 0, 0), 5.0)), 1.95)
    monkeypatch.setenv("HOST2_POUR_START", "0")
    d = PM.of(s, reading(2.0, 2.0))
    assert d["left_ml"] == 2.0 and "first_deg" not in d and re.search(OUT, line(s, reading(2.0, 2.0)))[3] is None


def test_what_is_left_after_a_first_lean_is_the_judges_own_count(on, monkeypatch):
    """Leaned to 60 deg over the mouth and set back: more leaves from 60 deg on, whatever the readout rounds."""
    q = turned((0, 1, 0), 60.0)
    s = world(on, monkeypatch, VIAL, (0.5, 0.0, 1.2), turned((0, 1, 0), 20.0))
    up = on.opening(LITRE)[0]
    lip = on.lip_point(on.profile(VIAL), (0.0, 0.0, 0.0), q, 0.0)[0]
    at = [0.5 - lip[0], -lip[1], 0.8 + up + 0.02 - lip[2]]
    judged(s, 1.99, [(60.0, at, q, [0.5, 0.0, 0.8])])
    v0, into, left = PM.amounts(on, on.profile(VIAL), s, 0.0)
    assert v0 == 1.99 and into == pytest.approx(lost(on, VIAL, 1.99, 60.0), abs=1e-6) and left == pytest.approx(1.99 - into)
    m = re.search(OUT, line(s, reading(2.0, 2.0, into=round(into, 1))))
    assert float(m[1]) in (59.0, 60.0)


def test_powder_lies_still_up_to_its_angle(on, monkeypatch):
    s = judged(world(on, monkeypatch, TUBE, (0.5, 0.0, 1.2), turned((0, 1, 0), 5.0)), 0.3, [(20.0, [0.5, 0.0, 1.2], turned((0, 1, 0), 20.0), [0.5, 0.0, 0.8])])
    assert PM.amounts(on, on.profile(TUBE), s, J.DRY_LIES_DEG)[2] == pytest.approx(0.3)
    assert PM.of(s, reading(0.3, 0.3, lies_deg=J.DRY_LIES_DEG))["first_deg"] >= J.DRY_LIES_DEG


def test_not_known_is_as_before(on, monkeypatch):
    s = world(on, monkeypatch, VIAL, (0.5, 0.0, 1.2), turned((0, 1, 0), 5.0))                                     # no fill0, no track
    assert PM.of(s, reading(2.0, 2.0))["left_ml"] == 2.0 and NW.ml(2.0) in line(s, reading(2.0, 2.0))


@pytest.mark.parametrize("deg", [90.30, 90.32, 90.34, 90.36, 90.38, 90.40])
def test_more_is_missing_exactly_when_the_judge_says_so(on, monkeypatch, deg):
    """45 +- 2.7 mL out of the half-litre bottle: whether more is missing is asked of the judge's own amount, not of the row's 0.1 mL."""
    A = "labware.duran_gl45_500ml_clear"
    q = turned((0, 1, 0), deg)
    s = world(on, monkeypatch, A, (0.5, 0.0, 1.2), turned((0, 1, 0), 20.0))
    lip = on.lip_point(on.profile(A), (0.0, 0.0, 0.0), q, 0.0)[0]
    judged(s, 198.265, [(deg, [0.5 - lip[0], -lip[1], 0.8 + on.opening(LITRE)[0] + 0.02 - lip[2]], q, [0.5, 0.0, 0.8])])
    into = PM.amounts(on, on.profile(A), s, 0.0)[1]
    for band in (into - 0.001, into + 0.001):                    # just enough, just short of it
        d = PM.of(s, reading(198.3, 45.0, into=round(into, 1), band=45.0 - band))
        assert (d["done_deg"] is None) == (into >= band)
