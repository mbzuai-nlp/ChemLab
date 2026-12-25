"""HOST2_DR6000_WIDE=1: the photometer's cover goes back 0.165 m instead of 0.150, so that a hand with a cuvette has room behind the cell.  Default 0: as before.  No simulator."""
import math
import os

import numpy as np
import pytest

from rua.host2 import lid_holds as LH
from rua.host2.labtask import expand as EXP
from rua.tests.test_lid_holds_1222 import USD, planner  # noqa: F401

IID = "hach_dr6000"
KEY = (IID, "lid.set_angle")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for k in [*LH.ENVS.values(), "HOST2_DR6000_WIDE"]:
        monkeypatch.delenv(k, raising=False)


def way(rows):
    return rows[KEY]["scale"] * math.pi / 2


def test_default_is_as_before(monkeypatch):
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    assert not LH.wide() and LH.setting() == IID and LH.repair_of(IID) is LH.REPAIRS[IID]
    assert way(LH.hand_parts(EXP.HAND_PARTS)) == pytest.approx(0.150)


def test_wide_needs_the_sliding_cover(monkeypatch):
    monkeypatch.setenv("HOST2_DR6000_WIDE", "1")
    assert not LH.wide() and LH.setting() == "" and LH.hand_parts(EXP.HAND_PARTS) == {}
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    assert LH.wide() and way(LH.hand_parts(EXP.HAND_PARTS)) == pytest.approx(0.165)
    assert LH.repair_of("jasco_ftir4700") is LH.REPAIRS["jasco_ftir4700"]


def test_the_simulators_word_wins(planner, monkeypatch):      # noqa: F811
    from matterix_tasks.chemlab_embodied import gestures as G
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: {"lid.angle_rad": 0.0})
    op = (IID, {"calls": [{"capability": "lid.set_angle", "arguments": {"angle_rad": math.pi / 2}}], "verb": "open"})
    ask = lambda word: EXP.Expander(world=None, gesture_planner=planner, hand_parts="1", lids=word).instrument_op(*op)[0]      # noqa: E731
    v = ask(f"{IID},{LH.WIDE_WORD}")                          # a driver that has neither setting
    assert v["gesture"]["target"] == pytest.approx(0.165, abs=1e-4) and "0.165 m" in v["instruction"]
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    monkeypatch.setenv("HOST2_DR6000_WIDE", "1")
    assert LH.setting() == f"{IID},{LH.WIDE_WORD}" and LH.on(IID, LH.setting()) and LH.wide(LH.setting())
    assert "0.150 m" in ask(IID)["instruction"]               # a simulator with the shorter way, a driver set to the longer one
    assert "0.165 m" in ask(None)["instruction"]


@pytest.mark.parametrize("wide", ["0", "1"])
def test_on_the_asset_the_cover_is_free_all_the_way(monkeypatch, wide):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    if not os.path.exists(USD[IID]):
        pytest.skip("the build's asset files are not on this machine")
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    monkeypatch.setenv("HOST2_DR6000_WIDE", wide)
    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + IID
    st.DefinePrim(root, "Xform").GetReferences().AddReference(USD[IID])
    prims = lambda: list(Usd.PrimRange(st.GetPrimAtPath(root)))      # noqa: E731

    def boxes(names):
        xc = UsdGeom.XformCache()
        w = xc.GetLocalToWorldTransform(st.GetPrimAtPath(root + "/Geometry/base_link")).GetInverse()
        out = []
        for p in prims():
            if p.IsA(UsdGeom.Cube) and p.IsActive() and p.GetName().startswith(names):
                m = np.array(xc.GetLocalToWorldTransform(p) * w)
                h = 0.5 * np.abs(m[:3, :3]).sum(0) * float(UsdGeom.Cube(p).GetSizeAttr().Get() or 1.0) / 1.0
                out.append((m[3, :3] - h, m[3, :3] + h))
        return out

    back = max(b[1][1] for b in boxes(("chassis__collision_",)))             # the housing's back
    got = LH.repair(st, root, IID)
    travel = 0.165 if wide == "1" else 0.150
    pj = UsdPhysics.PrismaticJoint(next(p for p in prims() if p.GetName() == "lid_hinge"))
    assert got["lid_hinge"]["travel_m"] == travel and pj.GetUpperLimitAttr().Get() == pytest.approx(travel)
    solid = boxes(("top_panel__collision_", "chassis__collision_"))
    inside = lambda q: any(np.all(np.array(q) >= a - 1e-6) and np.all(np.array(q) <= b + 1e-6) for a, b in solid)      # noqa: E731
    s, c = math.sin(LH.SLOPE), math.cos(LH.SLOPE)
    end = -0.1733 + (0.238 + travel) * c                                       # the cover's rear end when it is open
    assert end < back - 0.001                                                 # it does not stand out of the housing
    for go in np.arange(0.0, travel + 1e-9, 0.005):                           # its top and under side, in the middle and near both sides, all along the way
        for along in np.linspace(0.10, 0.238, 24):
            y, top = -0.1733 + (along + go) * c, 0.1659 + (along + go) * s
            for x in (-0.205, -0.105, 0.0):
                assert not inside((x, y, top)) and not inside((x, y, top - 0.012)), (go, along, x)
    assert inside((-0.105, 0.20, 0.17)) and inside((-0.105, 0.21, 0.2045)) and inside((0.10, 0.21, 0.19))      # the wall under the notch, the deck's skin over it, the deck beside it
    assert inside((-0.105, 0.222, 0.185)) == (wide == "0")                    # the notch goes through the rear wall's top only with the longer way
    for p in prims():
        if p.IsA(UsdGeom.Mesh) and p.IsActive() and p.GetName() in ("top_panel", "chassis"):
            m = UsdGeom.Mesh(p)
            n, cn, ix = len(m.GetPointsAttr().Get()), list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get())
            assert sum(cn) == len(ix) and max(ix) < n and min(ix) >= 0
