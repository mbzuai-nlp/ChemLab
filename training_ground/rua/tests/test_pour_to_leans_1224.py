"""HOST2_POUR_TO_LEANS (rua/skills/pour/more.py): a receiver that leans by 5 to 30 deg is told with the same facts as one that stands."""
import math
import sys
import types

import numpy as np
import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import LITRE, TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture


@pytest.fixture
def on(monkeypatch):
    for n in ("HOST2_POUR_FACTS", "HOST2_POUR_TO_LEANS", "HOST2_POUR_ROOM", "HOST2_POUR_TRUE_MOUTH"):      # (TRUE_MOUTH=0: only where the count straight above the foot agrees, test_pour_true_mouth_1224.py)
        monkeypatch.setenv(n, "1")


def arm(monkeypatch, s):
    mod, pkg = types.ModuleType("body_of_leans.tilt_room"), types.ModuleType("body_of_leans")
    mod.reach, pkg.__path__ = (lambda bs, side, about, c, deg: min(deg, 31.0)), []
    monkeypatch.setitem(sys.modules, "body_of_leans", pkg)
    monkeypatch.setitem(sys.modules, "body_of_leans.tilt_room", mod)
    s.bs = type("S", (), {"__module__": "body_of_leans.session"})()
    return s


@pytest.mark.parametrize("lean", (6.0, 18.0, 29.0))
def test_the_hands_place_is_over_the_mouth_where_that_is_now(pc, monkeypatch, on, lean):      # noqa: F811
    s = world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.10), turned((1, 0, 0), 60), tgt_q=turned((0, 1, 0), lean))
    d = PM.now(s, reading(10.0, 10.0), "right")
    lip = np.array(pc.lip_point(pc.profile(TUBE), (0.40, 0.05, 1.10), turned((1, 0, 0), 60))[0])
    rim, t = pc.opening(LITRE)[0], math.radians(lean)
    mouth = np.array([0.5 + rim * math.sin(t), 0.0, 0.8 + rim * math.cos(t)])
    over = lip + np.array(d["hand_at"]) - (0.1, 0.2, 1.3)
    assert np.allclose(over[:2], mouth[:2], atol=1.1e-3) and abs(1e3 * (over[2] - mouth[2]) - d["at_mm"]) < 1.1
    assert d["at_mm"] >= 1e3 * pc.opening(LITRE)[1] * math.sin(t)      # over the high side of the leaning rim
    w = line(s, reading(10.0, 10.0))
    assert f"tgt leans {lean:.0f} deg" in w and "once the right hand is at [" in w


def test_how_far_the_arm_leans_it_is_told_too(pc, monkeypatch, on):      # noqa: F811
    q = turned((0, 1, 0), 12.0)
    top = np.array([0.5 + pc.opening(LITRE)[0] * math.sin(math.radians(12.0)), 0.0, 1.1])
    s = arm(monkeypatch, world(pc, monkeypatch, TUBE, top, turned((1, 0, 0), 60), tgt_q=q))
    assert "the right arm leans it further that way to 91 deg" in line(s, reading(10.0, 10.0))
    monkeypatch.setenv("HOST2_POUR_TO_LEANS", "0")
    assert "arm leans" not in line(s, reading(10.0, 10.0))


@pytest.mark.parametrize("lean,same", ((0.0, True), (4.0, True), (12.0, False), (33.0, True), (90.0, True)))
def test_one_that_stands_or_lies_is_told_as_before(pc, monkeypatch, on, lean, same):      # noqa: F811
    s = arm(monkeypatch, world(pc, monkeypatch, TUBE, (0.40, 0.05, 1.10), turned((1, 0, 0), 60), tgt_q=turned((0, 1, 0), lean)))
    a = line(s, reading(10.0, 10.0))
    monkeypatch.setenv("HOST2_POUR_TO_LEANS", "0")
    assert (line(s, reading(10.0, 10.0)) == a) is same
