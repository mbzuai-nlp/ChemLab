"""HOST2_TOP_WAYS=3 (rua/skills/_top_ways.py): where a hand that is not turned gets no lower than 5 mm under the top, the turns about the vertical that are clear lower.
The scene is the lab's own GC sampler (host2/gc_sampler.py) with a 2 mL vial in its pocket, the robot's own model in front of it (lab 1's GC station)."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rua.bodies._twohand import around as AR
from rua.bodies._twohand.roomshapes import RoomShapes
from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import closing as C
from rua.bodies.unitree_g1d_dex3 import kin as KM
from rua.bodies.unitree_g1d_dex3 import spec as S
from rua.host2 import bodies as BO
from rua.host2 import gc_sampler as GS
from rua.skills import _facts as F
from rua.skills import _top_ways as TW
from rua.tests.test_doors6_1223 import ses  # noqa: F401 - the robot's model without a simulator

FOOT = np.array([0.3924, 0.067, 1.322])         # run4, lab 1, k 121: the vial's foot in the robot's frame


def sampler() -> RoomShapes:
    A = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])         # the asset's front looks at the robot
    sx, sy, _yaw = GS.seat()
    o, rows = FOOT - A @ np.array([sx, sy, GS.Z_FLOOR]), []
    for i, (g, c, q, sz) in enumerate(GS.boxes()):
        R, m = A @ np.array([[math.cos(q), -math.sin(q), 0], [math.sin(q), math.cos(q), 0], [0, 0, 1.0]]), np.eye(4)
        m[:3, :3], m[3, :3] = (R @ np.diag(sz)).T, o + A @ np.array(c)
        rows.append((f"/World/envs/env_0/gc/{g}_{i}", -1, "Cube", {"axis": 2, "r": 0.0, "h": 0.0, "a": 0.5}, m))
    return RoomShapes.of_rows(rows)


@pytest.fixture
def vial(monkeypatch, ses):  # noqa: F811
    room = sampler()
    f = AR.Finder(AW.body_of(ses.K, KM.ROOT), lambda: room)
    monkeypatch.setattr(AW, "finder", lambda s: f)
    monkeypatch.setattr(AW, "on", lambda: True)
    monkeypatch.setattr(F, "closing", lambda s: C)
    monkeypatch.setattr(F, "shape_points", lambda s: {k: C.grip_from_point(k) for k in ("pinch", "power", "tip", "nip")})
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    monkeypatch.setenv("HOST2_THIN_FACT", "1")
    ses.M, ses.q = {h: np.array(S.PALM_IN_HAND[h]) for h in ("left", "right")}, ses.tgt.copy()
    ses.root_R, ses.root_p = np.eye(3), ses.pAc.copy()
    b = object.__new__(BO.G1D)
    b.hands = lambda bs: ("left", "right")
    up = lambda z: FOOT + np.array([0, 0, z])         # noqa: E731
    return NS(ad=b, bs=ses), {"n": "v", "base": FOOT, "top": up(0.032), "r": 0.0058, "cap": dict(on=True, r=0.006, lo=up(0.025), hi=up(0.032)), "held": None, "tilt": 0.0}


def test_the_sampler_as_run4_told_it_and_the_turned_way_that_took_the_vial_by_hand(monkeypatch, vial):
    s, d = vial
    monkeypatch.setenv(TW.ENV, "1")
    t = TW.line(s, "v", d)
    assert "10 mm under that top (z 1.344) a hand does stand clear" in t and "tip open 50 mm" in t and "nip open 46 mm" in t         # word for word what run4's first messages said: true of the open hand only
    monkeypatch.setenv(TW.ENV, "2")
    two = TW.line(s, "v", d)
    assert "3 mm under that top (z 1.351)" in two and "Left hand" not in two and "Turned about" not in two
    monkeypatch.setenv(TW.ENV, "3")
    t = TW.line(s, "v", d)
    assert t.startswith(two) and " Turned about the vertical a hand stands clear lower, open and while it closes on the 12 mm" in t
    left = t.split("Turned about")[1].split("Left hand: ")[1].split("Right hand")[0]
    assert "yaw_deg 90, pitch_deg 15, roll_deg 0: nip at z 1.346" in left and "yaw_deg 60, pitch_deg 15, roll_deg 0: nip at z 1.347" in left


def test_the_turns_are_asked_only_where_the_hand_comes_no_lower(monkeypatch):
    asked = []
    monkeypatch.setattr(TW, "ways", lambda sess, d, h, z, closing=False: [["fingers forward, palm down", ["tip open 50 mm"]]] if z >= low else [])
    monkeypatch.setattr(TW, "turned", lambda sess, d, h, z: asked.append((h, round(z, 3))) or found)
    monkeypatch.setattr(F, "at", lambda s, p: [float(c) for c in p])
    s = NS(ad=NS(hands=lambda bs: ("left", "right")), bs=None)
    d = {"n": "v", "base": np.array([0.5, 0.2, 0.90]), "top": np.array([0.5, 0.2, 1.00]), "r": 0.01, "cap": None, "held": None, "tilt": 0.0}
    monkeypatch.setenv(TW.ENV, "3")
    low, found = 0.99, []                                                                      # 10 mm under the top: as with 2
    assert "10 mm under" in TW.line(s, "v", d) and not asked
    low = 0.995                                                                                # 5 mm under it: asked, only what is 2 mm lower counts
    assert "5 mm under" in TW.line(s, "v", d) and "Turned" not in TW.line(s, "v", d) and asked[0] == ("left", 0.993)
    low, found = 1.2, [((90.0, 15.0, 0.0), "nip", 0.991, [0.046])]                              # nowhere: the sentence no longer says that no turn was clear
    t = TW.line(s, "v", d)
    assert "3 mm under that top no hand stands clear either, fingers forward or down, not turned about the vertical. Turned about" in t and "yaw_deg 90, pitch_deg 15, roll_deg 0: nip at z 0.991" in t
    found = []
    assert TW.line(s, "v", d).endswith("at none of the turns looked at.")
    found = None                                                                               # a body that does not say
    assert TW.line(s, "v", d).endswith("at none of the turns looked at.")
