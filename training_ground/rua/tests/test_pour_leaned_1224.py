"""HOST2_POUR_LEANED (rua/skills/pour/more.py): where hand or vessel fit over the mouth at no turn about the upright, the lean at which they do is told."""
import json
import math
import re

import numpy as np
import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import LITRE, TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture

SAYS = r"; leaned (\d+) deg ([a-z ]+?) it (does|can), (?:\d+) mm above the rim, with the hand at \[([^\]]*)\], ypr \[([^\]]*)\]"
Q0 = [0.0, 0.0, math.sin(0.2), math.cos(0.2)]


class Ad:
    """A hand that fits only while the vessel in it leans by at least `least` toward `to` (unit, level)."""
    def __init__(self, axis, least, to):
        from rua.host2 import hand_words as HW
        self.R0, self.a, self.least, self.to, self.looks, self.checks = np.array(HW.rot(Q0)), np.array(axis, float), least, to, 0, 0

    def fits(self, R):
        a = np.asarray(R) @ self.R0.T @ self.a
        return self.least is not None and math.degrees(math.acos(min(1.0, a[2]))) >= self.least - 0.5 and float(a[:2] @ np.array(self.to)) > 0.9 * math.hypot(*a[:2])

    def stands_clear(self, bs, hand, p, R, skip=()):
        self.looks += 1
        return self.fits(R)

    def would(self, bs, hand, p, R):
        self.checks += 1
        return {"free": True, "why": None} if self.fits(R) else {"free": False, "why": "IK_UNREACHABLE", "mm": 23.0}

    def observe(self, bs):
        return {"hands": {"right": {"xyz": [0.1, 0.2, 1.3], "quat_xyzw": Q0}}}


def room(pc, monkeypatch, src, z, about, tilt, least, to):
    for n in ("HOST2_POUR_FACTS", "HOST2_POUR_FITS", "HOST2_POUR_LEANED"):
        monkeypatch.setenv(n, "1")
    q = turned(about, tilt)
    s = world(pc, monkeypatch, src, (0.30, 0.05, z), q)
    s.ad = Ad(pc.qapply(q, (0.0, 0.0, 1.0)), least, to)
    s.bs.hand_pose = lambda h: ((0.1, 0.2, 1.3), s.ad.R0)
    return s, q


@pytest.mark.parametrize("src,tilt,least,to,way,lean", (
    (LITRE, 2.0, 60.0, (0.0, 1.0), "to the left", 60), (TUBE, 3.0, 40.0, (0.0, -1.0), "to the right", 45), (TUBE, 0.0, 25.0, (1.0, 0.0), "forward", 30), (TUBE, 25.0, 50.0, (0.0, -1.0), "the way it leans", 60)))
def test_the_told_lean_puts_the_lip_over_the_middle(pc, monkeypatch, src, tilt, least, to, way, lean):      # noqa: F811
    from rua.host2 import hand_words as HW
    s, q = room(pc, monkeypatch, src, 1.10, (1, 0, 0), tilt, least, to)
    r = reading(10.0 if src == TUBE else 300.0, 10.0 if src == TUBE else 300.0)
    d, t = PM.now(s, r, "right"), line(s, r)
    m = re.search(SAYS, t)
    assert m and (int(m[1]), m[2], m[3]) == (lean, way, "does") and "nor at any turn about the upright; leaned" in t, t
    k = json.loads(json.dumps(d))["leaned"]
    D = np.array(HW.rot_ypr(*k["ypr"])) @ s.ad.R0.T                       # the hand put there, rigid with the vessel
    foot, a = np.array(k["hand_at"]) + D @ (np.array((0.30, 0.05, 1.10)) - (0.1, 0.2, 1.3)), D @ s.ad.a
    pr = pc.profile(src)
    down = np.array([0.0, 0.0, -1.0]) + a[2] * a
    lip = foot + pr["z_lip"] * a + pr["r_lip"] * down / np.linalg.norm(down)
    assert abs(math.degrees(math.acos(a[2])) - lean) < 1.5
    assert np.allclose(lip[:2], d["mouth"][:2], atol=0.012) and abs(1e3 * (lip[2] - d["mouth"][2]) - k["at_mm"]) < 12.0
    n = s.ad.looks
    PM.now(s, r, "right")
    assert s.ad.looks == n                                               # asked once a place and turn of the hand


def test_a_vessel_too_long_to_stand_over_it(pc, monkeypatch):      # noqa: F811
    """run5, autosorb tubes: "its own body would be in waste_solid_powder" ended the line."""
    s, _ = room(pc, monkeypatch, TUBE, 1.10, (1, 0, 0), 0.0, 25.0, (0.0, 1.0))
    monkeypatch.setattr(PM, "place_mm", lambda deg, up, shape, most, was=PM.place_mm: None if deg < 40.0 else was(deg, up, shape, most))
    t = line(s, reading(10.0, 10.0))
    m = re.search(SAYS, t)
    assert "its own body would be in tgt; leaned 45 deg to the left it can, " in t and m
    monkeypatch.setenv("HOST2_POUR_LEANED", "0")
    s.ctx.pop("pour_over", None)
    assert line(s, reading(10.0, 10.0)) == t.replace(m[0], "")            # off: letter for letter as before


def test_at_no_lean_and_never_past_the_first_drop(pc, monkeypatch):      # noqa: F811
    s, _ = room(pc, monkeypatch, TUBE, 1.10, (1, 0, 0), 0.0, None, (0.0, 1.0))
    assert "; nor at any turn about the upright; nor leaned by 30 to 70 deg to any side" in line(s, reading(2.0, 2.0))
    s, _ = room(pc, monkeypatch, LITRE, 1.10, (1, 0, 0), 0.0, 70.0, (0.0, 1.0))
    full = reading(1000.0, 200.0)                                        # (it runs from 73 deg on: 70 is not looked at, so that nothing is told)
    d = PM.now(s, full, "right")
    assert d["tilts"]["runs_deg"] < 78.0 and "leaned" not in d and "leaned" not in line(s, full)


@pytest.mark.parametrize("free,want", ((130.0, 150.0), (60.0, 100.0), (-1.0, None), (185.0, 190.0)))
def test_the_lowest_height_that_passes_up_to_the_labs_limit(pc, monkeypatch, free, want):      # noqa: F811
    """13:44 by hand, the acid bottle at the balance: leaned 69 deg to the left it stands clear 180 mm over the rim, not at 44: "nor leaned to any side" was wrong."""
    s, _ = room(pc, monkeypatch, LITRE, 1.10, (1, 0, 0), 0.0, 60.0, (0.0, 1.0))
    rim = 0.8 + pc.opening(LITRE)[0]
    pr, a0 = pc.profile(LITRE), s.ad.a
    def up(p, R):                                                        # noqa: E301 - the lip's height over the rim with the hand at p, R
        D = np.asarray(R) @ s.ad.R0.T
        a = D @ a0
        down = np.array([0.0, 0.0, -1.0]) + a[2] * a
        return 1e3 * (np.asarray(p) + D @ (np.array((0.30, 0.05, 1.10)) - (0.1, 0.2, 1.3)) + pr["z_lip"] * a + pr["r_lip"] * down / np.linalg.norm(down))[2] - 1e3 * rim
    was = s.ad.would
    s.ad.would = lambda bs, hand, p, R: was(bs, hand, p, R) if free >= 0 and up(p, R) >= free else {"free": False, "why": "goal_inside", "thing": "mt_xpr204e", "mm": 21.0, "part": "held src"}
    d = PM.now(s, reading(300.0, 300.0), "right")
    if want is None:
        assert d["leaned"] is None and "; nor leaned by 30 to 70 deg to any side" in line(s, reading(300.0, 300.0))
    else:
        assert d["leaned"]["at_mm"] == want and f"it does, {want:.0f} mm above the rim, with the hand at" in line(s, reading(300.0, 300.0))
    assert s.ad.checks <= PM.LEANS_ASKED
