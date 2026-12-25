"""HOST2_IC_RECESS_MM (rua/host2/ic_recess.py): the ion chromatograph's finger recess at another width, inside what the maker's photographs allow."""
import copy

import numpy as np
import pytest

from rua.host2 import door_repairs as DR
from rua.host2 import ic_recess as IC

SHELL = ((-0.15, -0.267, 0.039), (-0.138, 0.273, 0.609))           # the asset's left wall (the test_door_repairs_1222)
COLUMN_FRONT_Y = -0.2395                                           # the asset's column compartment, its front face: the nearest thing behind the recess


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(DR, "REPAIRS", copy.deepcopy(DR.REPAIRS))
    monkeypatch.setattr(IC, "STATE", {"done": None})
    monkeypatch.setenv(DR.ENV, "1")
    monkeypatch.delenv(IC.ENV, raising=False)
    return monkeypatch


def test_nothing_without_the_setting(fresh):
    was = copy.deepcopy(DR.REPAIRS)
    for v in (None, "", "0", "wide"):
        fresh.delenv(IC.ENV, raising=False) if v is None else fresh.setenv(IC.ENV, v)
        assert not IC.on() and IC.index() == {"skipped": "nothing asked"} and DR.REPAIRS == was
    assert DR.pull(IC.IID, IC.JOINT)[4] == 0.017


@pytest.mark.parametrize("v", ["16", "17", "20.5", "30"])
def test_only_inside_what_the_photographs_allow(fresh, v):
    was = copy.deepcopy(DR.REPAIRS)
    fresh.setenv(IC.ENV, v)
    assert "outside 17 (as built) .. 20 mm" in IC.index()["skipped"] and DR.REPAIRS == was


def test_it_needs_the_door_repair(fresh):
    was = copy.deepcopy(DR.REPAIRS)
    fresh.setenv(IC.ENV, "19")
    fresh.setenv(DR.ENV, "0")
    assert "is off" in IC.index()["skipped"] and DR.REPAIRS == was


@pytest.mark.parametrize("v, back", [("18", -0.246), ("19", -0.245), ("20", -0.244)])
def test_the_recess_and_its_room(fresh, v, back):
    was = copy.deepcopy(DR.REPAIRS[IC.IID])
    fresh.setenv(IC.ENV, v)
    r = IC.index()
    assert r == {"recess_mm": float(v), "was_mm": 17.0, "back_y": back} and IC.index() == dict(r, again=True)
    now = DR.REPAIRS[IC.IID]
    assert now["cuts"][0] == was["cuts"][0]                                                          # the leaf's corner round the injection port: as it was
    (link, at, lo, hi), (_, _, lo0, hi0) = now["cuts"][1], was["cuts"][1]
    assert link == "left_shell" and lo == lo0 and (hi[0], hi[2]) == (hi0[0], hi0[2]) and hi[1] == pytest.approx(back)
    assert hi[1] - IC.LEAF_BACK_Y == pytest.approx(float(v) / 1000.0) and hi[1] < COLUMN_FRONT_Y - 0.004     # behind the shut leaf; the column compartment is not reached
    assert DR.pull(IC.IID, IC.JOINT)[:4] == was["pull"][IC.JOINT][:4] and DR.pull(IC.IID, IC.JOINT)[4] == pytest.approx(float(v) / 1000.0)
    left = DR.left_over(*SHELL, lo, hi)                                                              # the wall keeps everything but the wider slot
    gone = float(np.prod(np.subtract(SHELL[1], SHELL[0]))) - sum(float(np.prod(b - a)) for a, b in left)
    assert gone == pytest.approx(0.012 * (hi[1] - SHELL[0][1]) * 0.092, rel=1e-6)


def test_the_built_recess_is_the_one_this_was_written_for(fresh):
    link, _at, _lo, hi = DR.REPAIRS[IC.IID]["cuts"][1]
    assert link == "left_shell" and hi[1] == pytest.approx(IC.LEAF_BACK_Y + IC.AS_BUILT_MM / 1000.0)
    DR.REPAIRS[IC.IID] = dict(DR.REPAIRS[IC.IID], cuts=(DR.REPAIRS[IC.IID]["cuts"][0], ("left_shell", _at, _lo, (hi[0], -0.240, hi[2]))))
    fresh.setenv(IC.ENV, "19")
    assert "not the one this was written for" in IC.index()["skipped"]


def _shell_boxes(v, fresh):
    """The left wall's collision boxes of the lab build's own asset after the door repair, in the asset's frame; v: the asked width or None."""
    import os

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from rua.tests.test_door_repairs_1222 import USD

    if not os.path.exists(USD):
        pytest.skip("the lab build is not on this machine")
    if v is not None:
        fresh.setenv(IC.ENV, v)
        assert "recess_mm" in IC.index()
    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + IC.IID
    UsdGeom.Xform.Define(st, root).GetPrim().GetReferences().AddReference(USD)
    assert DR.repair(st, root, IC.IID) == {"main_door": (2, 2), "left_shell": (3, 3)}
    xc, out = UsdGeom.XformCache(), []
    w = xc.GetLocalToWorldTransform(st.GetPrimAtPath(root + "/Geometry/base_link")).GetInverse()
    for p in Usd.PrimRange(st.GetPrimAtPath(root)):
        if p.IsA(UsdGeom.Cube) and p.GetName().startswith("left_shell__collision_") and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
            m = xc.GetLocalToWorldTransform(p) * w
            q = [m.Transform(Gf.Vec3d(a, b, c)) for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)]
            out.append((np.min(q, 0), np.max(q, 0)))
    return out


@pytest.mark.parametrize("v, free_mm", [(None, 17.0), ("19", 19.0), ("20", 20.0)])
def test_on_the_asset_itself(fresh, v, free_mm):
    pytest.importorskip("pxr")
    B = _shell_boxes(v, fresh)
    inside = lambda p: any(np.all(np.asarray(p) > a) and np.all(np.asarray(p) < b) for a, b in B)  # noqa: E731
    x, z = -0.144, 0.264                                                                          # the middle of the wall's thickness, the recess's middle height
    assert not inside((x, IC.LEAF_BACK_Y + free_mm / 1000.0 - 0.0005, z)) and inside((x, IC.LEAF_BACK_Y + free_mm / 1000.0 + 0.0005, z))      # free behind the leaf exactly so far
    assert inside((x, IC.LEAF_BACK_Y + 0.010, 0.215)) and inside((x, IC.LEAF_BACK_Y + 0.010, 0.313))                                        # its height stays 92 mm
