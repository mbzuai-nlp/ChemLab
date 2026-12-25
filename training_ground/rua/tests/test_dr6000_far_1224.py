"""HOST2_DR6000_WIDE=2: the photometer's cover, 13 mm shorter at its hidden rear end, goes back 0.176 m, so that the root of the index finger passes its edge.  0 and 1: as before.  No simulator."""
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


def test_the_two_values_before_are_untouched(monkeypatch):
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    assert LH.repair_of(IID) is LH.REPAIRS[IID] and "short" not in LH.WIDER and LH.setting() == IID
    monkeypatch.setenv("HOST2_DR6000_WIDE", "1")
    assert LH.wide() and not LH.far() and LH.setting() == f"{IID},{LH.WIDE_WORD}" and way(LH.hand_parts(EXP.HAND_PARTS)) == pytest.approx(0.165)


def test_far_needs_the_sliding_cover_and_the_simulators_word_wins(planner, monkeypatch):      # noqa: F811
    from matterix_tasks.chemlab_embodied import gestures as G
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: {"lid.angle_rad": 0.0})
    monkeypatch.setenv("HOST2_DR6000_WIDE", "2")
    assert not LH.far() and LH.setting() == "" and LH.hand_parts(EXP.HAND_PARTS) == {}
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    assert LH.far() and not LH.wide() and LH.setting() == f"{IID},{LH.FAR_WORD}" and LH.on(IID, LH.setting()) and LH.far(LH.setting())
    assert way(LH.hand_parts(EXP.HAND_PARTS)) == pytest.approx(0.176)
    op = (IID, {"calls": [{"capability": "lid.set_angle", "arguments": {"angle_rad": math.pi / 2}}], "verb": "open"})
    ask = lambda word: EXP.Expander(world=None, gesture_planner=planner, hand_parts="1", lids=word).instrument_op(*op)[0]      # noqa: E731
    assert "0.176 m" in ask(None)["instruction"] and "0.165 m" in ask(f"{IID},{LH.WIDE_WORD}")["instruction"] and "0.150 m" in ask(IID)["instruction"]
    monkeypatch.delenv("HOST2_DR6000_WIDE")
    v = ask(f"{IID},{LH.FAR_WORD}")
    assert v["gesture"]["target"] == pytest.approx(0.176, abs=1e-4) and "0.176 m" in v["instruction"]


def test_a_row_is_cut_at_its_rear_end_only():
    u = np.array([0.0, math.cos(LH.SLOPE), math.sin(LH.SLOPE)])
    row = ((0.0, -0.119, -0.01), (LH.SLOPE, 0.0, 0.0), (0.216, 0.238, 0.016))
    c, rpy, size = LH.shorter_row(row, u, -0.013)
    ends = lambda r: (float(np.dot(r[0], u)) - r[2][1] / 2, float(np.dot(r[0], u)) + r[2][1] / 2)      # noqa: E731
    assert rpy == row[1] and size[0] == 0.216 and size[2] == 0.016 and ends((c, rpy, size))[0] == pytest.approx(ends(row)[0]) and ends((c, rpy, size))[1] == pytest.approx(-0.013)
    assert LH.shorter_row(row, u, 0.1) is row


@pytest.mark.parametrize("value", ["1", "2"])
def test_on_the_asset(monkeypatch, planner, value):      # noqa: F811
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    if not os.path.exists(USD[IID]):
        pytest.skip("the build's asset files are not on this machine")
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    monkeypatch.setenv("HOST2_DR6000_WIDE", value)
    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + IID
    st.DefinePrim(root, "Xform").GetReferences().AddReference(USD[IID])
    s, c = math.sin(LH.SLOPE), math.cos(LH.SLOPE)
    u = np.array([0.0, c, s])
    base = st.GetPrimAtPath(root + "/Geometry/base_link")

    def corners(names, kind):
        """corners of the parts, in the instrument's own frame"""
        xc = UsdGeom.XformCache()
        w = xc.GetLocalToWorldTransform(base).GetInverse()
        out = []
        for p in Usd.PrimRange(st.GetPrimAtPath(root)):
            if not p.IsA(kind) or not p.IsActive() or not p.GetName().startswith(names):
                continue
            m = np.array(xc.GetLocalToWorldTransform(p) * w)
            P = 0.5 * float(UsdGeom.Cube(p).GetSizeAttr().Get() or 1.0) * np.array([[a, b, d] for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]) if kind is UsdGeom.Cube else np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
            out.append(P @ m[:3, :3] + m[3, :3])
        return out

    along = lambda P: (P - np.array([0.0, 0.065, 0.178])) @ u      # noqa: E731 - from the old rear end, back positive
    before = [corners(("sample_lid",), k) for k in (UsdGeom.Cube,)][0]
    back = max(P[:, 1].max() for P in corners(("chassis__collision_",), UsdGeom.Cube))
    got = LH.repair(st, root, IID)
    travel, end = (0.165, 0.0) if value == "1" else (0.176, -0.013)
    pj = UsdPhysics.PrismaticJoint(next(p for p in Usd.PrimRange(st.GetPrimAtPath(root)) if p.GetName() == "lid_hinge"))
    assert got["lid_hinge"]["travel_m"] == travel and pj.GetUpperLimitAttr().Get() == pytest.approx(travel)
    solid = corners(("sample_lid__collision_",), UsdGeom.Cube)
    assert len(solid) == 2 and max(along(P).max() for P in solid) == pytest.approx(end, abs=0.002)
    assert min(along(P).min() for P in solid) == pytest.approx(min(along(P).min() for P in before), abs=1e-6)      # the front edge stands where it stood
    drawn = [P for P in corners((f"{IID}__sample_lid", "sample_lid"), UsdGeom.Mesh)]
    assert drawn and max(along(P).max() for P in drawn) <= end + 0.002
    deck = min(P[:, 1].min() for P in corners(("top_panel__collision_0000",), UsdGeom.Cube))
    top = max(solid, key=lambda P: along(P).max())
    assert top[:, 1].max() > deck + 0.001                                       # shut, its rear end is still under the rear deck's edge
    assert top[:, 1].max() + travel * c < back - (0.0002 if value == "1" else 0.001)                          # open, it does not stand out of the housing
    fixed = [(P.min(0), P.max(0)) for P in corners(("top_panel__collision_", "chassis__collision_"), UsdGeom.Cube)]
    inside = lambda q: any(np.all(q >= a - 1e-6) and np.all(q <= b + 1e-6) for a, b in fixed)      # noqa: E731
    for go in np.arange(0.0, travel + 1e-9, 0.005):                             # nothing of the housing in its way
        for q in np.linspace(0.10, 0.238 + end, 20):
            y, z = -0.1733 + (q + go) * c, 0.1659 + (q + go) * s
            for x in (-0.205, -0.105, 0.0):
                assert not inside(np.array([x, y, z])) and not inside(np.array([x, y, z - 0.012])), (go, q, x)
    edge = min(P[:, 1].min() for P in solid) + travel * c                       # the open cover's edge behind the middle of the cell (y -0.045)
    assert edge + 0.045 == pytest.approx(0.036 if value == "1" else 0.047, abs=0.002)
    assert LH.describe(IID)
    from matterix_tasks.chemlab_embodied import gestures as G
    joints, links = G._urdf(IID)
    if value == "2":                                                            # the description that facts, judge and planner read says the same
        assert joints["lid_hinge_link"]["upper"] == 0.176 and max(float(np.dot(r[0], u)) + r[2][1] / 2 for r in links["sample_lid"]) == pytest.approx(-0.013, abs=1e-6)
    G._urdf.cache_clear() if hasattr(G._urdf, "cache_clear") else None
