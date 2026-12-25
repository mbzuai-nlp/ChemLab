"""HOST2_TURBISCAN_MOUTH: the well's mouth as wide as in the maker's picture, in what is solid, drawn and described; off = nothing changes."""
from rua import where as WH
import math
import os
from pathlib import Path

import numpy as np
import pytest

from rua.host2 import lid_holds as LH
from rua.host2 import turbiscan_mouth as TM

SQUARE = [((-0.084, 0.017, 0.233), (0, 0, 0), (0.092, 0.246, 0.006)), ((0.084, 0.017, 0.233), (0, 0, 0), (0.092, 0.246, 0.006)),
          ((0.0, -0.076, 0.233), (0, 0, 0), (0.076, 0.06, 0.006)), ((0.0, 0.085, 0.233), (0, 0, 0), (0.076, 0.11, 0.006))]


@pytest.fixture
def lid(monkeypatch):
    monkeypatch.setenv("HOST2_TURBISCAN_LID", "1")
    monkeypatch.delenv(TM.ENV, raising=False)
    return monkeypatch


def inside(rows, p):
    for c, rpy, s in rows:
        d = np.asarray(p) - c
        a, b = math.cos(rpy[2]), math.sin(rpy[2])
        if abs(a * d[0] + b * d[1]) < s[0] / 2 and abs(-b * d[0] + a * d[1]) < s[1] / 2 and abs(d[2]) < s[2] / 2:
            return True
    return False


def test_off_is_as_before(lid):
    assert not TM.on() and "mouth" not in LH.repair_of(TM.IID) and TM.WORD not in LH.setting()
    assert LH.repair_of(TM.IID) == LH.REPAIRS[TM.IID] and LH.repair_of(TM.IID)["slide"]["lid_joint"][2] == 0.070


def test_only_with_the_cover(lid):
    lid.setenv(TM.ENV, "1")
    assert TM.on() and TM.WORD in LH.setting().split(",")
    lid.setenv("HOST2_TURBISCAN_LID", "0")
    assert not TM.on() and TM.WORD not in LH.setting()


def test_driver_reads_the_simulators_own_word(lid):
    told = "microtrac_turbiscanlab," + TM.WORD
    k = {("microtrac_turbiscanlab", "lid.set"): {"kind": "slide", "goal": {}}}
    assert LH.hand_parts(k, told)[("microtrac_turbiscanlab", "lid.set")]["scale"] == pytest.approx(0.086 / 0.03)
    assert LH.hand_parts(k, "microtrac_turbiscanlab")[("microtrac_turbiscanlab", "lid.set")]["scale"] == pytest.approx(0.070 / 0.03)


def test_room_round_the_glass_and_no_gap():
    solid = TM.rows("sample_entry", [None] * 16) + TM.rows("thermal_upper", [None] * 16) + TM.rows("top_deck", SQUARE)
    at = lambda r, a, z: (TM.AXIS[0] + r * math.cos(a), TM.AXIS[1] + r * math.sin(a), z)      # noqa: E731
    for a in np.linspace(0, 2 * math.pi, 73):
        assert not any(inside(solid, at(r, a, z)) for r in (0.0145, 0.03, 0.0435) for z in (0.2065, 0.215, 0.2215, 0.235, 0.239))   # free round the glass, 15.5 mm down
        assert not any(inside(solid, at(0.0148, a, z)) for z in (0.2025, 0.204, 0.2055))                                          # the vial's bore stays open ..
        assert all(inside(solid, at(r, a, 0.204)) for r in (0.018, 0.03, 0.0445))                                                # .. and the floor has no hole
        assert all(inside(solid, at(r, a, 0.2335)) for r in (0.0455, 0.052, 0.058, 0.0615))                                         # nor the plate at the corners of its square hole


def test_the_same_boxes_in_the_same_order():
    assert len(TM.rows("top_guide", SQUARE)) == 4 and len(TM.rows("sample_entry", [None] * 16)) == 16
    (c, _r, s), = TM.rows("thermal_block", [((0.02, 0.0, 0.1786), (0, 0, 0.3), (0.0055, 0.0025, 0.0612))])
    assert c[2] + s[2] / 2 == pytest.approx(TM.UNDER) and c[2] - s[2] / 2 == pytest.approx(0.148)
    with pytest.raises(KeyError):
        TM.rows("left_panel", [])


def test_cover_closes_the_mouth_and_frees_it():
    c, r, _h = TM.COVER["lid_top"]
    assert r > TM.MOUTH + 0.002 and TM.WAY - r >= 0.039 - 1e-9                      # shut: over the whole mouth; open: 39 mm free on the vial's left
    k, kr, _h = TM.COVER["lid_grip"]
    assert k[0] + kr <= r


def test_on_the_asset_itself(lid):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    f = WH.SNAPSHOT / "matterix_root/source/matterix_assets/data/chemsim_articulated/microtrac_turbiscanlab/model/model.usda"
    if not f.exists():
        pytest.skip("the asset library is not here")
    lid.setenv(TM.ENV, "1")
    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + TM.IID
    x = st.DefinePrim(root, "Xform")
    x.GetReferences().AddReference(str(f))
    UsdGeom.Xformable(x).AddTranslateOp().Set((1.0, 2.0, 0.9)) if not UsdGeom.Xformable(x).GetOrderedXformOps() else None
    got = LH.repair(st, root, TM.IID)
    assert set(got["mouth"]) == set(TM.LINKS) and got["lid_joint"]["travel_m"] == pytest.approx(TM.WAY)
    frame = st.GetPrimAtPath(f"{root}/Geometry/base_link")
    P, _ = LH._points_in(st.GetPrimAtPath(f"{root}/Geometry/base_link/{TM.IID}__top_guide/{TM.IID}__top_guide"), frame)
    r = np.hypot(P[:, 0] - TM.AXIS[0], P[:, 1] - TM.AXIS[1])
    assert r.min() == pytest.approx(TM.MOUTH, abs=2e-4) and P[:, 0].max() == pytest.approx(0.071, abs=2e-4)
    for link in ("sample_entry", "thermal_upper"):
        want = TM.rows(link, [None] * 16)
        for i in range(16):                                                       # what is solid on the stage = what is described
            row = TM._row(st.GetPrimAtPath(f"{root}/Geometry/base_link/urdf_collision_proxies/{link}__collision_{i:04d}"), frame)
            assert min(np.abs(np.asarray(row[0]) - w[0]).max() + np.abs(np.asarray(row[2]) - w[2]).max() for w in want) < 1e-6
