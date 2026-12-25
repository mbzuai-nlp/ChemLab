"""HOST2_POUR_OVER_RIM: the told place over the mouth has the whole leaning tube over the rim, where the lab's height and the arm allow it (run6, slot 42, k 280: an NMR tube whose foot was told 24 mm
under the rim met the bottle on the way and fell)."""
import math
import re

import numpy as np
import pytest

from rua.skills.pour import more as PM
from rua.tests.test_pour_more_1223 import TUBE, line, pc, reading, turned, world      # noqa: F401 - pc is a fixture

NMR = (0.178, 0.0025, 0.017, 0.045)        # long, fat; the receiver's opening, its body (m)
FOOT = r" \(its foot is (\d+) mm under that rim there\)"
UP = r"over its middle, (\d+) mm above the rim, once the right hand is at \[([^\]]*)\], turned as now"


@pytest.mark.parametrize("tilt", (0.0, 8.0, 13.0, 25.0, 40.0, 70.0))
def test_the_whole_tube_is_over_the_rim(tilt):
    x = PM.over_rim_mm(tilt, NMR, 200.0)
    t = math.radians(tilt)
    foot = x - 1e3 * (NMR[0] * math.cos(t) + NMR[1] * math.sin(t))
    assert 5.0 - 1e-6 <= foot < 15.0 + 1e-6 and PM.clears(tilt, 1e-3 * x, *NMR)


def test_higher_than_the_lab_pours_from_is_not_told():
    assert PM.over_rim_mm(0.0, (0.308, 0.006, 0.028, 0.05), 200.0) is None      # the sorption tube
    assert PM.over_rim_mm(0.0, NMR, 185.0) is None


def test_the_recorded_case():
    """slot 42: lean 13 deg, told 149 mm over the rim"""
    low = PM.place_mm(13.0, 149.0, NMR, 200.0)
    assert low == 149.0 and low - 178.0 * math.cos(math.radians(13.0)) < -20.0 and PM.over_rim_mm(13.0, NMR, 200.0) == 180.0


def told(pc, monkeypatch, on, tilt=30.0, ok=lambda p: True):
    for k, v in {"HOST2_POUR_FACTS": "1", "HOST2_POUR_FITS": "1", "HOST2_POUR_OVER_RIM": on}.items():
        monkeypatch.setenv(k, v)
    s = world(pc, monkeypatch, TUBE, (0.30, 0.05, 0.97), turned((1, 0, 0), tilt))
    from rua.skills import _facts as F
    asked, item = [], F.item
    monkeypatch.setattr(F, "item", lambda _s, c: dict(item(_s, c), **({"h": 0.1105, "r": 0.0072} if c == "src" else {})))      # (the test's world leaves the sizes out)

    class Ad:
        def stands_clear(self, bs, hand, p, R, skip=()): asked.append(round(float(p[2]), 3)); return ok(p)      # noqa: E702,E704
        def would(self, bs, hand, p, R): return {"free": True, "why": None} if ok(p) else {"free": False, "why": "IK_UNREACHABLE", "mm": 23.0}      # noqa: E704
        def observe(self, bs): return {"hands": {"right": {"xyz": [0.1, 0.2, 1.3], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}      # noqa: E704
    s.bs.hand_pose, s.ad = lambda h: ((0.1, 0.2, 1.4), np.eye(3)), Ad()
    return line(s, reading(10.0, 10.0)), s, asked


def test_a_leaning_tube_is_told_the_higher_place(pc, monkeypatch):
    a, b = (re.search(UP, told(pc, monkeypatch, v)[0]) for v in "01")
    assert int(b[1]) > int(a[1]) and [float(c) for c in b[2].split(",")][:2] == [float(c) for c in a[2].split(",")][:2]
    tube = 1e3 * pc.profile(TUBE)["z_lip"]
    assert int(b[1]) - tube * math.cos(math.radians(30.0)) >= 5.0 > int(a[1]) - tube * math.cos(math.radians(30.0))


def test_where_the_arm_does_not_reach_it_the_old_place_stays(pc, monkeypatch):
    old, _s, _a = told(pc, monkeypatch, "0")
    z = float(re.search(UP, old)[2].split(",")[2])
    new, _s, asked = told(pc, monkeypatch, "1", ok=lambda p: p[2] < z + 0.1 + 0.02)
    m = re.search(FOOT, new)
    assert new.replace(m[0], "", 1) == old and len(asked) >= 2
    at = int(re.search(UP, old)[1])
    assert abs(int(m[1]) - (1e3 * (0.1105 * math.cos(math.radians(30.0)) + 0.0072 * math.sin(math.radians(30.0))) - at)) <= 1.1


def test_off_and_upright(pc, monkeypatch):
    """an upright tube was told a height that clears its foot already"""
    a, b = (told(pc, monkeypatch, v, tilt=0.0)[0] for v in "01")
    assert int(re.search(UP, b)[1]) - int(re.search(UP, a)[1]) <= 10
    monkeypatch.delenv("HOST2_POUR_OVER_RIM")
    assert not PM.over_rim_on()


@pytest.mark.parametrize("on", "01")
def test_the_foot_at_the_other_told_places(monkeypatch, on):
    """a place turned about the upright, and one leaned further (the sorption tubes: 117 to 187 mm under the rim)"""
    monkeypatch.setenv("HOST2_POUR_FACTS", "1")
    monkeypatch.setenv("HOST2_POUR_OVER_RIM", on)
    tube, S = (0.308, 0.006, 0.028, 0.05), type("S", (), {})()
    d = {"lip": [0.0, 0.0, 1.0], "mouth": [0.3, 0.0, 1.0], "at_mm": 60.0, "no": "x", "to_leans": 0.0, "fits": dict({"turn": -60, "hand_at": [0.3, 0.0, 1.1], "ypr": [-60, 0, 0]}, **PM.foot_mm(30.0, 60.0, tube))}
    say = lambda d: PM.place_words(d, "left", "waste", str, str, lambda x: f"{x:.0f}")      # noqa: E731
    want = 308.0 * math.cos(math.radians(30.0)) + 6.0 * 0.5 - 60.0
    m = re.search(FOOT, say(d))
    assert (m is not None) == (on == "1") and (m is None or abs(int(m[1]) - want) <= 0.51)
    S.ctx, S.ad = {"pour_over": {}}, type("Ad", (), {"stands_clear": 1, "would": 1})()
    S.bs = type("B", (), {"hand_pose": lambda self, h: ((0, 0, 0), np.eye(3))})()
    monkeypatch.setenv("HOST2_POUR_LEANED", "1")
    monkeypatch.setenv("HOST2_POUR_FITS", "1")
    monkeypatch.setattr(PM, "lean_over", lambda *a: {"lean": 50.0, "way": "forward", "at_mm": 20.0, "hand_at": [0.3, 0.0, 1.1], "ypr": [0, 50, 0]})
    for _ in range(2):                                 # (the second time from what was asked before)
        k = PM.ask_leaned(S, "left", None, d, tube, 200.0, "x", 0.005)["leaned"]
        assert ("foot_mm" in k) == (on == "1")
        m = re.search(FOOT, PM.lean_over_words({"leaned": k}, "it does", str))
        assert (m is not None) == (on == "1") and (m is None or abs(int(m[1]) - (308.0 * math.cos(math.radians(50.0)) + 6.0 * math.sin(math.radians(50.0)) - 20.0)) <= 0.51)
    monkeypatch.setattr(PM, "lean_over", lambda *a: None)
    S.ctx["pour_over"].clear()
    assert PM.ask_leaned(S, "left", None, d, tube, 200.0, "x", 0.005) == {"leaned": None}
