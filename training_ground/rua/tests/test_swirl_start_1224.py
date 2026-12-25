"""HOST2_CIRCLE=1: the swirl's own sentence says that its sum has no direction in the first 3 mm, and what that takes off a level circle: at most 0.2 turns."""
import math
from types import SimpleNamespace as NS

import pytest

from rua.isaac import step_facts as BASE
from rua.skills.swirl import facts as SF, judge as J

SAID = " The direction is read every 3 mm of way, so the first 3 mm have none yet: the sum of a level circle can read up to 0.2 turns less than was drawn."


@pytest.fixture
def as_run(monkeypatch):
    monkeypatch.setattr(J, "COUNT", True)
    monkeypatch.setattr(J, "STROKES", True)
    monkeypatch.setattr(J, "STEP", 3.0)
    monkeypatch.setattr(J.SwirlWatch, "STEP_MIN_MM", 3.0)
    monkeypatch.setenv("RUA_SWIRL_AROUND", "0")
    monkeypatch.setenv("HOST2_CIRCLE", "1")
    return monkeypatch


def rule(monkeypatch):
    monkeypatch.setattr(SF, "_frames", lambda s, p: (p, p))
    w = NS(n="x", held0=False)
    sess = NS(inner=NS(pose=lambda n: ((0.0, 0.0, 1.0), None), tilt_deg=lambda q: 0.0))
    return SF.step_facts(sess, {"swirl_watch": w, "container": "x"}, None)[1]


def test_off_the_sentence_is_the_old_one(as_run):
    on = rule(as_run)
    as_run.setenv("HOST2_CIRCLE", "0")
    off = rule(as_run)
    assert SAID in on and on.replace(SAID, "") == off and off.endswith("(back-and-forth motion does not count). The mixing time is not part of this check.")


def test_unsaid_where_it_is_not_reckoned(as_run):
    as_run.setattr(J, "STEP", 1.0)
    assert SF._start() == ""
    as_run.setattr(J, "STEP", 3.0)
    as_run.setattr(J, "COUNT", False)
    assert SF._start() == ""


@pytest.mark.parametrize("r_mm", [5.5, 6, 7, 8, 10, 15, 25, 40, 60])
def test_the_number_is_true(as_run, r_mm):
    for rounds in (1.0, 2.0, 3.0):
        for v in (0.05, 0.10, 0.15):
            at = [0.0, 0.0, 1.0]
            w = J.SwirlWatch(NS(pose=lambda n: (tuple(at), None), tilt_deg=lambda q: 0.0, held=lambda n: True), "x", True)
            n = math.ceil(2 * math.pi * r_mm * 1e-3 * rounds / v * 60)
            for k in range(n + 1):
                a = 2 * math.pi * rounds * k / n
                at[:2] = r_mm * 1e-3 * math.cos(a), r_mm * 1e-3 * math.sin(a)
                w.sample()
            low = rounds - w.readout({})["revolutions"]
            assert 0.0 < low <= 0.2, (rounds, v, low)
