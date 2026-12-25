"""HOST2_TOOL_LEAN: the lean at which a loaded spatula and its hand have room under a balance's roof (rua/skills/_tool_lean.py)."""
import math
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.skills import _tool_lean as TL

I = np.eye(3)


@pytest.mark.parametrize("side,want", [("left", (0.0, 1.0)), ("right", (0.0, -1.0)), ("back", (-1.0, 0.0)), ("front", (1.0, 0.0))])
def test_the_handle_goes_to_the_side_named(side, want):
    a = np.array([0.03, -0.02, 1.0])
    D = TL.leaned(a, 50, side)
    b = D @ (a / np.linalg.norm(a))
    assert np.allclose(D @ D.T, I) and np.linalg.det(D) == pytest.approx(1.0)
    assert math.degrees(math.acos(b[2])) == pytest.approx(50.0) and np.allclose(b[:2] / np.linalg.norm(b[:2]), want)


def test_it_comes_level_over_the_rim_from_the_handles_side_and_then_down():
    b = np.array([0.0, -math.sin(1.0), math.cos(1.0)])
    q = TL.coming((0.7, -0.7, 0.94), (0.7, -0.7, 0.957), b)
    assert np.allclose(q[0][0], (0.7, -0.7 - TL.FROM_M, 0.957)) and np.allclose(q[1][0], (0.7, -0.7, 0.957)) and np.allclose(q[2][0], (0.7, -0.7, 0.94))
    assert [d for _p, d in q] == [TL.OVER_M, TL.OVER_M, TL.IN_M]


ASKED = []


class Way:
    """Room only leaning 50 deg or more to the right, with the wheels at 0.4 to 0.7."""
    def __init__(self, bs, side, paths, root=None, took=None, leave=()):
        self.u, self.took, self.p = float(root[2][1]), took, (tuple(paths), tuple(leave))

    def walk(self, turns):
        ASKED.append((round(self.u, 3), len(turns)))
        out = []
        for R, pl in turns:
            b = np.asarray(R)[:, 2]
            lean, right = math.degrees(math.acos(max(-1.0, min(1.0, b[2])))), b[1] < -0.3
            out.append(("", 3) if lean > 45 and right and 0.35 < self.u < 0.75 else ("palm 9 mm too deep in balance", 1))
        return out


@pytest.fixture
def scene(monkeypatch):
    from rua.skills import _facts as F, _from_u as FR
    monkeypatch.setenv(TL.ENV, "1")
    cls = type("S", (), {"__module__": "fake_lean.session"})
    monkeypatch.setitem(sys.modules, "fake_lean", NS(__path__=[]))
    monkeypatch.setitem(sys.modules, "fake_lean.startway", NS(Way=Way))
    bs = cls()
    bs.RA, bs.oA, bs.M, bs.station, bs.root_p = I, np.zeros(3), {"right": I}, "pads", np.array([0.0, 0.0, 0.0])
    bs.objects, bs.now, bs.R = {"spatula": "/a", "vial": "/v"}, 0.0, I
    bs.hand_pose = lambda h: (np.array([0.6, -0.3, 1.1]), bs.R)
    monkeypatch.setattr(FR, "roots", lambda b: (b.now, {round(0.1 * k, 3) + 0.0: (I, np.array([0.0, 0.1 * k, 0.0])) for k in range(-9, 10)}))
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setattr(F, "model_xyz", lambda s, h: [0.6, -0.3, 1.1])
    ASKED.clear()
    s = NS(bs=bs, inner=NS(scene=NS(containers={"hs_vial": "vial"})), reward_mem={}, ad=NS(observe=lambda b: {"hands": {"right": {"quat_xyzw": [0.0, 0.0, 0.0, 1.0]}}}))
    n = {"what": "release", "in": "hs_vial", "way": [0.1, 0.8, -0.02], "mouth": {"over": [0.1, 0.8, 0.0]}, "room": {"why": {"why": "goal_inside"}}}
    return NS(s=s, n=n, tu=NS(name="spatula", verb="scrape"), work=[0.6, -0.3, 0.95], up=[0.0, 0.0, 0.15])


def test_the_places_of_the_wheels_and_the_lean(scene):
    TL.add(scene.s, scene.tu, "right", {"done": 0}, scene.n, scene.work, scene.up)
    k = scene.n["leaned"]
    assert (k["lean"], k["side"], k["here"], k["u"]) == (50, "right", False, [0.5, 0.6])            # found from 0.4 to 0.7, its two ends left out
    assert TL.words(k) == (f"; leaned 50 deg with its handle's end to the right, ypr {k['ypr']}, tool and hand have room there, coming level over the rim from the side of its handle's end, then down, "
                           "with the wheels at u_m 0.5 to 0.6 of pads (now 0)")
    n_, before = dict(scene.n), len(ASKED)
    TL.add(scene.s, scene.tu, "right", {"done": 0}, n_, scene.work, scene.up)                        # the same hold, the wheels where they were: not asked again
    assert len(ASKED) == before and n_["leaned"]["u"] == [0.5, 0.6]


def test_here_the_hands_two_places_are_named(scene):
    scene.s.bs.now = 0.6
    TL.add(scene.s, scene.tu, "right", {"done": 0}, scene.n, scene.work, scene.up)
    k = scene.n["leaned"]
    c, s = math.cos(math.radians(50)), math.sin(math.radians(50))
    assert k["here"] and k["over_at"] == pytest.approx([0.7, 0.5 - 0.15 * s, 0.95 + 0.15 * c], abs=1e-3) and k["in_at"] == pytest.approx([0.7, 0.5 - 0.15 * s, 0.93 + 0.15 * c], abs=1e-3)
    assert f"over the opening with the right hand at {k['over_at']}, in the release place with it at {k['in_at']}" in TL.words(k)
    scene.s.bs.R = TL.leaned((0, 0, 1.0), 48, "right")                                                # it leans already, and has room so: that is said, with the hand turned as now
    lean = [0.0, -0.15 * math.sin(math.radians(48)), 0.15 * math.cos(math.radians(48))]
    TL.add(scene.s, scene.tu, "right", {"done": 0}, scene.n, scene.work, lean)
    assert scene.n["leaned"]["side"] is None and TL.words(scene.n["leaned"]).startswith("; leaning 48 deg as now, ypr ")


def test_when_nothing_is_said(scene, monkeypatch):
    for change in ({"what": "draw"}, {"room": None}, {"room": {"why": {"why": "in_the_way"}}}, {"room": {"why": {"why": "goal_inside"}, "clear": {"turn": 30}}}, {"far": {"m": 9.0}}, {"mouth": None}):
        n = dict(scene.n, **change)
        TL.add(scene.s, scene.tu, "right", {"done": 0}, n, scene.work, scene.up)
        assert "leaned" not in n and "lean_error" not in n
    n = dict(scene.n)
    TL.add(scene.s, NS(name="p", verb="pipette"), "right", {"done": 0}, n, scene.work, scene.up)
    monkeypatch.setenv(TL.ENV, "0")
    TL.add(scene.s, scene.tu, "right", {"done": 0}, n, scene.work, scene.up)
    assert "leaned" not in n and not ASKED and TL.words(None) == ""
