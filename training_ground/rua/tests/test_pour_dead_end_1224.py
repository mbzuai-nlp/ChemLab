"""HOST2_POUR_DEAD_END (rua/skills/pour/more.py dead, elsewhere): a place over the mouth from which the arm leans the vessel no way as far as where it starts to leave is said to be so, with the next turn
about the upright from which it does.  run5 and run6: 26 of 316 pours stood at such a place first, 10 done."""
import math
import re
import types

import numpy as np
import pytest

from rua.host2 import hand_words as HW
from rua.skills._clear_turn import _rz
from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import NS, TUBE, line, pc, pytestmark, reading, turned, world      # noqa: F401 - pc is a fixture

G, PH = np.array([0.1, 0.2, 1.3]), np.array([0.1, 0.2, 1.4])
ELSE = r"; over the same middle, but turned (\d+) deg about the upright to the (left|right), with the hand at \[([^\]]*)\], ypr \[([^\]]*)\], turned about the lip's lowest point the right arm leans it (.*?) \("

NONE = "; over the same middle, at none of the other turns about the upright tried, in steps of 30 deg, does the right hand stand clear and its arm lean it to where it starts to leave"


class Ad:
    """A hand that fits at every turn of `fit` (all: None); it would stand there, and the arm's reach is asked of that stand-in."""
    def __init__(self, fit=None): self.fit, self.stood, self.around = fit, [], ()
    def turn(self, R): return "leaned" if R[2][2] < 0.95 else round(math.degrees(math.atan2(R[1][0], R[0][0])))      # noqa: E704
    def stands_clear(self, bs, hand, p, R, skip=()): return self.fit is None or self.turn(R) in self.fit      # noqa: E704
    def would(self, bs, hand, p, R): return {"free": True, "why": None}      # noqa: E704
    def observe(self, bs): return {"hands": {"right": {"xyz": G.tolist(), "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}      # noqa: E704

    def would_stand(self, bs, hand, p, R):
        self.stood.append((self.turn(R), np.array(p)))
        return None if self.turn(R) in self.around else NS(turn=self.turn(R))


def told(pc, monkeypatch, on, room, at=(0.10, 0.25, 1.05), tilt=0.0, fit=None):
    """room: {turn of the hand: deg the arm turns the vessel there}"""
    for k, v in {"FACTS": "1", "ROOM": "1", "FITS": "1", "CLEAR": "0", "WAYS": "0", "DEAD_END": on}.items():
        monkeypatch.setenv(f"HOST2_POUR_{k}", v)
    s = world(pc, monkeypatch, TUBE, at, turned((1, 0, 0), tilt))
    s.bs.hand_pose, s.ad = lambda h: (PH, np.eye(3)), Ad(fit)
    reach = lambda bs, hand, about, centre, deg: min(deg, room.get(getattr(bs, "turn", 0), 5.0))      # noqa: E731
    monkeypatch.setattr(PM.importlib, "import_module", lambda n, _was=PM.importlib.import_module: types.SimpleNamespace(reach=reach) if str(n).endswith(".tilt_room") else _was(n))
    return line(s, reading(10.0, 10.0)), s


@pytest.mark.parametrize("tilt", (0.0, 20.0))
@pytest.mark.parametrize("good", (-30, 60, 180))
def test_a_dead_end_is_said_and_the_next_turn_that_is_none(pc, monkeypatch, good, tilt):
    old, _s = told(pc, monkeypatch, "0", {0: 12.0, good: 150.0}, tilt=tilt)
    new, s = told(pc, monkeypatch, "1", {0: 12.0, good: 150.0}, tilt=tilt, fit=(0, 30, good) if good == 180 else None)
    assert new.startswith(old)
    m = re.search(ELSE, new)
    assert re.search(r"; once there, turned about the lip's lowest point the right arm leans it (forward|further that way) to \d+ deg", new[len(old):]).start() == 0
    assert m and int(m[1]) == abs(good) and (m[2] == "left") is (good > 0) and "and more" in m[5]
    d = PM.now(s, reading(10.0, 10.0), "right")
    k, D = d["else"], _rz(good)
    # the hand put there, rigid with the vessel: the lip over the middle at the told height
    lip = np.array(k["hand_at"]) + D @ (np.array(d["lip"]) - G)
    assert np.allclose(lip, [*d["mouth"][:2], d["mouth"][2] + 1e-3 * d["at_mm"]], atol=2e-3)
    assert np.allclose(np.array(HW.rot_ypr(*k["ypr"])), D, atol=0.02)
    n = len(s.ad.stood); PM.now(s, reading(10.0, 10.0), "right"); assert len(s.ad.stood) <= n + 1      # noqa: E702 - looked for once a place


def test_none_and_not_all_looked_at(pc, monkeypatch):
    t, s = told(pc, monkeypatch, "1", {0: 12.0}, fit=(0, 30, -30, 60))
    assert t.endswith(NONE)
    t, s = told(pc, monkeypatch, "1", {0: 12.0})                                  # every turn fits, none leads on: only ELSE_ASKED are asked, and nothing is claimed of the rest
    assert "once there" in t and "over the same middle" not in t and len({a for a, _ in s.ad.stood}) == PM.ELSE_ASKED + 1


@pytest.mark.parametrize("room", (150.0, 86.0))
def test_a_place_that_is_none_reads_as_before(pc, monkeypatch, room):
    """86 deg: it starts to leave at 82, not all of it goes: no dead end"""
    old, _s = told(pc, monkeypatch, "0", {0: room})
    assert told(pc, monkeypatch, "1", {0: room})[0] == old


def test_over_the_mouth_already(pc, monkeypatch):
    lip, _ = pc.lip_point(pc.profile(TUBE), (0.0, 0.0, 0.0), turned((1, 0, 0), 0.0), 0.0)
    old, _s = told(pc, monkeypatch, "0", {0: 12.0, -60: 150.0}, at=(0.5 - lip[0], -lip[1], 1.05))
    new, s = told(pc, monkeypatch, "1", {0: 12.0, -60: 150.0}, at=(0.5 - lip[0], -lip[1], 1.05))
    assert "arm leans it forward to 12 deg" in old and new.startswith(old) and new[len(old):].startswith("; over the same middle, but turned 60 deg about the upright to the right") and "once there" not in new
    d = PM.now(s, reading(10.0, 10.0), "right")
    assert abs(d["else"]["hand_at"][2] - G[2]) < 2e-3                                 # at the height it has


def test_a_body_without_that_reckoning_and_off(pc, monkeypatch):
    old, s = told(pc, monkeypatch, "0", {0: 12.0, 60: 150.0})
    monkeypatch.delenv("HOST2_POUR_DEAD_END")
    assert not PM.dead_end_on() and line(s, reading(10.0, 10.0)) == old
    monkeypatch.setattr(Ad, "would_stand", None)
    assert told(pc, monkeypatch, "1", {0: 12.0, 60: 150.0})[0] == old


def test_a_turn_that_leads_only_part_of_the_way(pc, monkeypatch):
    """45 deg where it starts to leave at 30 and is empty at 80: told with its tilt, not "none"; one that leads all the way goes first, however far round it is"""
    t, _s = told(pc, monkeypatch, "1", {0: 12.0, 30: 86.0, -30: 87.0}, fit=(0, 30, -30, 60))
    m = re.search(ELSE, t)
    assert (m[1], m[2]) == ("30", "left") and "and more" not in m[5] and "to 86 deg" in m[5] and NONE not in t
    t, _s = told(pc, monkeypatch, "1", {0: 12.0, 30: 86.0, 90: 150.0}, fit=(0, 30, -30, 90))
    m = re.search(ELSE, t)
    assert m[1] == "90" and "and more" in m[5]


def test_what_is_not_known_is_not_called_none(pc, monkeypatch):
    """the way to one of the turns goes around something: how the arm stands there is not known"""
    _t, s = told(pc, monkeypatch, "1", {0: 12.0}, fit=(0, 30, -30))
    s.ad.around = (30,)
    s.ctx.clear(); s.ctx.update(container="src", receiver="tgt", pour_watch=NS(src="src", tgt="tgt"))      # noqa: E702
    t = line(s, reading(10.0, 10.0))
    assert "once there" in t and "over the same middle" not in t


LEANED = r"; leaned (\d+) deg (\w+) the right hand stands clear over it, (\d+) mm above the rim, with the hand at \[([^\]]*)\], ypr \[([^\]]*)\]"


@pytest.mark.parametrize("beyond, fit, said", ((150.0, (0, 30, "leaned"), True), (150.0, (0, 30), False), (5.0, (0, 30, "leaned"), False)))
def test_none_about_the_upright_and_the_leaned_place(pc, monkeypatch, beyond, fit, said):
    """18:47, lab 2 k 58 by hand: "at none of the other turns", and not a word that leaned 70 deg forward it goes over that mouth and pours"""
    old, _ = told(pc, monkeypatch, "1", {0: 12.0, "leaned": beyond}, fit=fit)
    assert old.endswith(NONE)                                                     # HOST2_POUR_LEANED=0: as before
    monkeypatch.setenv("HOST2_POUR_LEANED", "1")
    was, asked = PM.room, []
    monkeypatch.setattr(PM, "room", lambda x, hand, d, *a, **k: (asked.append((getattr(x.bs, "turn", 0), d)), was(x, hand, d, *a, **k))[1])
    new, s = told(pc, monkeypatch, "1", {0: 12.0, "leaned": beyond}, fit=fit)
    assert new.startswith(old)
    m = re.match(LEANED + r"(.*)$", new[len(old):])
    assert bool(m) is said and (said or new == old)
    if not said:
        return
    assert ", turned about the lip's lowest point the right arm leans it further that way to " in m[6] and "and more" in m[6]
    d = PM.now(s, reading(10.0, 10.0), "right")
    k, D = d["else_leaned"], np.array(d["else_leaned"]["D"])
    q = [x for t, x in asked if t == "leaned"][0]                                 # what the arm's lean from there was asked about: the lip's lowest point as it will be there
    assert np.allclose(q["lip"], [*d["mouth"][:2], d["mouth"][2] + 1e-3 * k["at_mm"]], atol=2e-3) and q["tilt"] == k["lean"] == pytest.approx(q["lean"]["deg"], abs=0.1)
    assert abs(math.degrees(math.acos(D[2][2])) - k["lean"]) < 0.5 and np.allclose(np.array(HW.rot_ypr(*k["ypr"])), D, atol=0.02)
    # the hand put there, rigid with the vessel: the lowest point of its rim over the middle at the told height
    c, u = np.array(k["hand_at"]) + D @ (np.array(PM.own_mouth(s)) - G), D @ np.array(PM.own_axis(s))
    r = float(pc.profile(s.inner.scene.assets[s.ctx["pour_watch"].src])["r_lip"])
    rim = [c + r * (math.cos(t) * np.cross(u, [0.0, 1.0, 0.0]) / np.linalg.norm(np.cross(u, [0.0, 1.0, 0.0])) + math.sin(t) * np.cross(u, np.cross(u, [0.0, 1.0, 0.0])) / np.linalg.norm(np.cross(u, np.cross(u, [0.0, 1.0, 0.0])))) for t in np.linspace(0, 2 * math.pi, 721)]
    assert np.allclose(min(rim, key=lambda p: p[2]), [*d["mouth"][:2], d["mouth"][2] + 1e-3 * k["at_mm"]], atol=2e-3)
