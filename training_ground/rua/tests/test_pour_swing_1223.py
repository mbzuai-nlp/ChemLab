"""HOST2_POUR_SWING=1: a call in which a pour's vessel swung in the fingers says so (rua/skills/pour/more.py)."""
from rua import where as WH
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills.pour import more as PM

BUILD = Path(f"{WH.SNAPSHOT}/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied")
pytestmark = pytest.mark.skipif(not (BUILD / "pour_check.py").exists(), reason="the build is not on this machine")


def rot(axis, deg):
    a, c, s = np.asarray(axis, float) / np.linalg.norm(axis), math.cos(math.radians(deg)), math.sin(math.radians(deg))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def quat(R):
    w = math.sqrt(max(0.0, 1 + np.trace(R))) / 2
    return [*((np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (4 * w)).tolist()), w]


class Ses:
    """a body that stands turned by 90 deg in the room; the vessel and the palm are set by the test"""
    def __init__(self, vessel, palm, hold="right"):
        self.v, self.p, self.hold, self.bs, B = vessel, palm, hold, None, rot([0, 0, 1], -90)
        self.ctx = {"container": "tube", "receiver": "waste", "pour_n": 0, "pour_watch": NS(src="tube_a", tgt="waste_a", peak=None)}
        self.bs = NS(hand_pose=lambda h: (np.zeros(3), B @ self.p))
        self.ad = NS(holding=lambda b, h: "tube_a" if h == self.hold else None, gripped=lambda b, h: None, to_action=lambda b, x: B @ (np.asarray(x) - [3.0, 2.0, 0.9]))
        self.inner = NS(pose=lambda n: ([0.4, 0.1, 0.2], quat(self.v)), tilt_deg=lambda q: 36.0)

    def _o0(self):
        return [3.0, 2.0, 0.0]


def call(s, turn_hand, turn_vessel):
    a = PM.lean_start(s)
    s.p, s.v = turn_hand @ s.p, turn_vessel @ s.v
    return PM.leaned(s, a)


@pytest.fixture(autouse=True)
def pc(monkeypatch):
    """The build's own pour_check (as test_pour_more_1223.py)."""
    for n, p in (("matterix_tasks", BUILD.parent), ("matterix_tasks.chemlab_embodied", BUILD)):
        m = types.ModuleType(n)
        m.__path__ = [str(p)]
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.delitem(sys.modules, "matterix_tasks.chemlab_embodied.pour_check", raising=False)
    yield
    sys.modules.pop("matterix_tasks.chemlab_embodied.pour_check", None)


@pytest.fixture
def sw(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.setenv("HOST2_POUR_SWING", "1")


T = rot([1, 0, 0], 54)


def test_a_vessel_that_goes_with_the_hand_is_not_told(sw):
    s = Ses(rot([1, 0, 0], 36), np.eye(3))
    assert np.allclose(PM.in_palm(s)["axis"], s.v @ [0, 0, 1])                 # (read indeed, and in the palm's own frame)
    assert call(s, T, T) is None
    assert PM.leaned_words(None) == ""


def test_a_vessel_left_behind_by_the_hand_is_told_with_the_angle(sw):
    d = call(Ses(rot([1, 0, 0], 36), np.eye(3)), T, np.eye(3))
    assert d["swing_deg"] == pytest.approx(54, abs=.2) and d["hand"] == "right" and "most_deg" not in d
    assert PM.leaned_words(d) == "; in this call tube turned 54 deg in the right hand's fingers"


def test_the_two_facts_stand_together(sw):
    s = Ses(rot([1, 0, 0], 36), np.eye(3))
    a = PM.lean_start(s)
    s.p, s.ctx["pour_watch"].peak = T @ s.p, 50.0
    w = PM.leaned_words(PM.leaned(s, a))
    assert w == "; on the way tube leaned to 50 deg, at its end 36 deg; in this call tube turned 54 deg in the right hand's fingers"


def test_a_turn_about_the_vessels_own_axis_is_no_swing(sw):
    s = Ses(np.eye(3), np.eye(3))
    assert PM.in_palm(s) is not None and call(s, np.eye(3), rot([0, 0, 1], 80)) is None


def test_let_go_or_taken_over_is_no_swing(sw):
    s = Ses(rot([1, 0, 0], 36), np.eye(3))
    a = PM.lean_start(s)
    s.hold, s.p = "left", T @ s.p
    assert PM.leaned(s, a) is None
    s = Ses(rot([1, 0, 0], 36), np.eye(3), hold=None)
    assert call(s, T, np.eye(3)) is None


def test_off_nothing_is_read_or_told(monkeypatch):
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.delenv("HOST2_POUR_SWING", raising=False)
    monkeypatch.setattr(PM, "in_palm", lambda s: pytest.fail("read"))
    s = Ses(rot([1, 0, 0], 36), np.eye(3))
    assert call(s, T, np.eye(3)) is None
    a = PM.lean_start(s)
    s.ctx["pour_watch"].peak = 50.0
    assert PM.leaned_words(PM.leaned(s, a)) == "; on the way tube leaned to 50 deg, at its end 36 deg"


def test_the_axis_stands_first_and_the_call_says_what_it_did_to_the_lean(sw, monkeypatch):
    """3 of 17 pours of run4 turned about the direction the vessel leans to."""
    k = PM.leaning([0.0, 0.5, 0.8660254])
    old = PM.lean_words(k, "30")
    monkeypatch.setenv("HOST2_POUR_AXIS", "1")
    new = PM.lean_words(k, "30")
    assert old == "tilted 30 deg toward [0.00, 1.00, 0.00] (a positive turn about [-1.00, 0.00, 0.00] leans it further that way)"
    assert new == "tilted 30 deg (a positive turn about [-1.00, 0.00, 0.00] leans it further, toward [0.00, 1.00, 0.00])"
    assert PM.lean_words(PM.leaning([0, 0, 1]), "0").startswith("tilted 0 deg (upright")
    s = Ses(rot([1, 0, 0], 36), np.eye(3))
    at = {"t": 30.0}
    s.inner.tilt_deg = lambda q: at["t"]

    def one(end, peak):
        a = PM.lean_start(s)
        at["t"], s.ctx["pour_watch"].peak = end, peak
        return PM.leaned_words(PM.leaned(s, a))
    assert one(33.0, 33.0) == "; the lean of tube went from 30 to 33 deg in this call"
    assert one(25.0, 50.0) == "; the lean of tube went from 33 to 25 deg in this call, to 50 deg on the way"
    s.ctx["pour_n"] = 1
    assert one(30.04, 30.12).endswith("to 30.0 deg in this call, to 30.1 deg on the way")
    assert one(33.46, 33.54) == "; the lean of tube went from 30.0 to 33.5 deg in this call"      # (live, 12-23 20:22: "to 89.5 deg in this call, to 89.5 deg on the way")
    s.ctx["pour_n"], at["t"] = 0, 25.0
    assert one(25.3, 25.3) == ""                                               # it did not lean it
    monkeypatch.setenv("HOST2_POUR_AXIS", "0")
    assert one(33.0, 33.0) == ""
