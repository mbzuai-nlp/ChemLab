"""HOST2_POUR_RIM: at the opening's edge the text and the lab's count say the same (run6, slot 24, k 263: "13 mm sideways, over its opening of 14 mm radius" while all 31.1 mL went beside a 13.5 mm opening)."""
import math
import re

import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import LITRE, TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture

SAYS = r"its lip ([\d.]+) mm sideways from the mouth's axis, \d+ mm above the rim \((over|beside) its opening of ([\d.]+) mm radius\)"


def told(pc, monkeypatch, on, off_mm, tilt=90.0):
    """the tube's lip off_mm beside the middle of the bottle at [0.5, 0]"""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.setenv("HOST2_POUR_RIM", on)
    q = turned((1, 0, 0), tilt)
    lip, _ = pc.lip_point(pc.profile(TUBE), (0.0, 0.0, 0.0), q, 0.0)
    up = pc.opening(LITRE)[0] + 0.8 + 0.09
    s = world(pc, monkeypatch, TUBE, (0.5 + 1e-3 * off_mm - lip[0], -lip[1], up - lip[2]), q)
    return line(s, reading(10.0, 10.0)), s


def counted(pc, s):
    """the build's own judge on that pose: mL in, mL beside"""
    (p, q), (pt, _q) = s.inner.pose("src"), s.inner.pose("tgt")
    r = pc.evaluate(pc.profile(TUBE), 10e-6, None, [(90.0, p, q, pt)], pc.opening(LITRE))
    return r["into_opening_ml"], r["spilled_ml"]


@pytest.mark.parametrize("d", (-1.9, -0.6, -0.2, -0.06, 0.06, 0.2, 0.6, 1.9))
def test_at_the_edge_the_text_says_what_the_lab_counts(pc, monkeypatch, d):
    r = 1e3 * pc.opening(LITRE)[1]
    t, s = told(pc, monkeypatch, "1", r + d)
    m, (into, beside) = re.search(SAYS, t), counted(pc, s)
    assert abs(float(m[1]) - (r + d)) <= 0.051 and abs(float(m[3]) - r) < 0.051
    assert (m[2] == "over") == (into > 0 and beside == 0) == (d < 0)


@pytest.mark.parametrize("off", (0.0, 5.0, 40.0, 300.0))
def test_away_from_the_edge_only_the_radius_changes(pc, monkeypatch, off):
    a, b = (told(pc, monkeypatch, v, off)[0] for v in "01")
    cut = lambda x: re.sub(r"opening of [\d.]+ mm radius", "opening", x)      # noqa: E731
    assert cut(a) == cut(b)


def test_the_radius(monkeypatch):
    num = lambda x: f"{x:.0f}"      # noqa: E731
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    for v, w in (("0", ["14", "17", "30"]), ("1", ["13.5", "17", "29.5"])):
        monkeypatch.setenv("HOST2_POUR_RIM", v)
        assert [PM.radius_words(x, num) for x in (13.5, 17.0, 29.5)] == w


def test_off(pc, monkeypatch):
    a = told(pc, monkeypatch, "0", 1e3 * pc.opening(LITRE)[1] + 0.2)[0]
    monkeypatch.delenv("HOST2_POUR_RIM")
    assert not PM.rim_on() and told(pc, monkeypatch, "0", 1e3 * pc.opening(LITRE)[1] + 0.2)[0] == a
