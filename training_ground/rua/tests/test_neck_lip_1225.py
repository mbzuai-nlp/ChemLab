"""HOST2_NECK_LIP (rua/host2/neck_lip.py): the 2 mL vial's neck has a lip; everything else of the vial stays."""
from rua import where as WH
import os

import numpy as np
import pytest

from rua.host2 import neck_lip as NL

KIND = "agilent_vial_2ml_screw"
DATA = f"{WH.SNAPSHOT}/matterix_root/source/matterix_assets/data/chemsim_labware"


def test_off_by_default_and_only_the_body_file(monkeypatch):
    monkeypatch.delenv(NL.ENV, raising=False)
    assert not NL.on() and NL.kind_of(f"/x/chemsim_labware/{KIND}/body.usda") is None
    for v in ("0", "1", "agilent_hs_vial_20ml"):
        monkeypatch.setenv(NL.ENV, v)
        assert not NL.on()
    monkeypatch.setenv(NL.ENV, KIND)
    assert NL.on() and NL.kind_of(f"/x/chemsim_labware/{KIND}/body.usda") == KIND
    assert NL.kind_of(f"/x/chemsim_labware/{KIND}/cap.usda") is None and NL.kind_of("/x/chemsim_labware/duran_gl45_100ml_clear/body.usda") is None


def test_bevel_moves_only_the_outer_top_edge():
    P = [(x, y, z) for x in (0.0036, 0.0044) for y in (-0.001, 0.001) for z in (0.025, 0.0305)]
    Q = NL.bevel(P, 0.0005, 0.0008)
    assert len(Q) == 10
    top = Q[Q[:, 2] > 0.0304]
    assert top[:, 0].max() == pytest.approx(0.0039) and Q[Q[:, 2] < 0.0298][:, 0].max() == pytest.approx(0.0044)
    assert sorted(set(np.round(Q[:, 2], 5))) == [0.025, 0.0297, 0.0305]
    with pytest.raises(ValueError):
        NL.bevel(P[:6], 0.0005, 0.0008)


def test_the_build_s_vial_gets_a_lip_and_keeps_the_rest():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    f = f"{DATA}/{KIND}/body.usda"
    if not os.path.isfile(f):
        pytest.skip("the build's labware files are not on this machine")
    st = Usd.Stage.CreateInMemory()
    st.DefinePrim("/v", "Xform").GetReferences().AddReference(f)

    def hulls():
        out = {}
        for p in st.Traverse():
            if p.IsA(UsdGeom.Mesh) and "PhysicsCollisionAPI" in p.GetAppliedSchemas():
                g = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float)
                M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
                out[str(p.GetPath())] = (np.c_[g, np.ones(len(g))] @ M)[:, :3]
        return out

    a = hulls()
    r = NL.repair(st, "/v", KIND)
    b = hulls()
    assert r["planks"] == 12 and list(a) == list(b)
    neck = [k for k in a if a[k][:, 2].min() > 0.0249]
    assert len(neck) == 12
    for k in a:
        if k not in neck:
            assert np.array_equal(a[k], b[k])
            continue
        ra, rb = np.hypot(*a[k][:, :2].T), np.hypot(*b[k][:, :2].T)
        assert rb.max() == pytest.approx(ra.max(), abs=2e-6) and rb.min() == pytest.approx(ra.min(), abs=2e-6)      # the thread's width and the mouth stay
        assert b[k][:, 2].max() == pytest.approx(a[k][:, 2].max(), abs=2e-6) and b[k][:, 2].min() == pytest.approx(a[k][:, 2].min(), abs=2e-6)
        assert rb[b[k][:, 2] > 0.0304].max() < ra.max() - 0.0004
    with pytest.raises(RuntimeError):
        NL.repair(st, "/v", KIND)                                                                                     # a neck that is not as shipped is not touched twice
