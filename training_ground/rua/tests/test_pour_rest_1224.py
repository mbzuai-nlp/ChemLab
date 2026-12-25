"""HOST2_POUR_REST (rua/skills/pour/more.py short_of): what is still in the vessel is told for as long as the judge misses it, against the build's own liquid model."""
import re

import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import BUILD, LITRE, line, pc, reading, turned, world      # noqa: F401 - pc is the fixture
from rua.tests.test_pour_start_1223 import VIAL, judged, lost, on      # noqa: F401 - on is the fixture

pytestmark = pytest.mark.skipif(not (BUILD / "pour_check.py").exists(), reason="the build is not on this machine")


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_REST", "1")
    monkeypatch.setenv("HOST2_LIMIT_WORDS", "1")


def vial(on, monkeypatch, short):      # noqa: F811
    """2 mL vial held over the mouth at the tilt at which its content is `short` mL under the 1.9 mL that count; returns the step and the amount that is out"""
    lo, hi = 60.0, 95.0
    for _ in range(60):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if lost(on, VIAL, 2.0, mid) < 1.9 - short else (lo, mid)      # noqa: E702
    q = turned((0, 1, 0), hi)
    lip = on.lip_point(on.profile(VIAL), (0.0, 0.0, 0.0), q, 0.0)[0]
    at = [0.5 - lip[0], -lip[1], 0.8 + on.opening(LITRE)[0] + 0.03 - lip[2]]
    s = judged(world(on, monkeypatch, VIAL, at, q), 2.0, [(hi, at, q, [0.5, 0.0, 0.8])])
    return s, PM.amounts(on, on.profile(VIAL), s, 0.0)[1]


def test_the_rest_is_told_while_the_judge_misses_it(on, monkeypatch):      # noqa: F811
    s, into = vial(on, monkeypatch, 0.002)
    assert 1.89 < into < 1.9
    r = reading(2.0, 2.0, into=1.9, left_in_source_ml=0.1, code="WRONG_AMOUNT")
    t = line(s, r)
    assert t.startswith("1.89 of 2 mL poured") and re.search(r"the 0\.1 mL still in it start to leave at a tilt of [\d.]+ deg.*, all of it has left at 9\d deg", t), t
    monkeypatch.setenv("HOST2_POUR_REST", "0")
    o = line(s, r)
    assert o.startswith("1.9 of 2 mL poured") and "still in it" not in o                         # as it was


def test_done_or_lost_otherwise_is_the_old_line(on, monkeypatch):      # noqa: F811
    s, into = vial(on, monkeypatch, -0.002)
    enough = reading(2.0, 2.0, into=1.9, left_in_source_ml=0.1, code="OK")
    assert into > 1.9 and PM.short_of(s, enough) is None and PM.short_of(s, dict(enough, code="WRONG_AMOUNT")) is None and "still in it" not in line(s, enough)
    s, _ = vial(on, monkeypatch, 0.002)
    for c in ("SPILLED", "DROPPED", "NO_FLOW", "OK"):
        assert PM.short_of(s, reading(2.0, 2.0, into=1.9, left_in_source_ml=0.1, code=c)) is None


def test_a_rest_that_would_not_make_it_good_is_not_told(on, monkeypatch):      # noqa: F811
    s, into = vial(on, monkeypatch, 0.002)
    s.ctx["pour_watch"].track[:] = [(d, [p[0] - 0.2, *p[1:]], q, tp) for d, p, q, tp in s.ctx["pour_watch"].track]      # all of it went beside
    assert PM.amounts(on, on.profile(VIAL), s, 0.0)[1] == pytest.approx(0.0, abs=1e-6)
    assert PM.short_of(s, reading(2.0, 2.0, into=0.0, beside=1.9, left_in_source_ml=0.1, code="WRONG_AMOUNT")) is None


def test_not_known_is_as_before(on, monkeypatch):      # noqa: F811
    s = world(on, monkeypatch, VIAL, (0.5, 0.0, 1.2), turned((0, 1, 0), 92.0))
    r = reading(2.0, 2.0, into=1.9, left_in_source_ml=0.1, code="WRONG_AMOUNT")
    assert PM.short_of(s, r) is None and line(s, r).startswith("1.9 of 2 mL poured")
