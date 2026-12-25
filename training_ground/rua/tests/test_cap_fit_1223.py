"""a screw cap has room on its own glass (rua/host2/cap_fit.py, HOST2_CAP_FIT)."""
from rua import where as WH
import math
import os

import numpy as np
import pytest

from rua.host2 import cap_fit as CF

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_labware")
SCINT, VOA, HS = "wheaton_scint_vial_20ml_986546", "chemglass_cg4907_02_voa_vial_40ml", "agilent_hs_vial_20ml"


def ring(n, inner, t, w, h, z=0.0045, a0=0.0):
    rc = inner + t / 2
    return [((rc * math.cos(a0 + 2 * math.pi * k / n), rc * math.sin(a0 + 2 * math.pi * k / n), z), a0 + 2 * math.pi * k / n, (t, w, h)) for k in range(n)]


def test_the_setting(monkeypatch):
    monkeypatch.delenv(CF.ENV, raising=False)
    assert not CF.on() and CF.kinds() == ()
    monkeypatch.setenv(CF.ENV, "0")
    assert not CF.on() and CF.kind_of(f"/x/chemsim_labware/{SCINT}/cap.usda") is None
    monkeypatch.setenv(CF.ENV, "1")
    assert set(CF.kinds()) == {SCINT, VOA}                                   # only the kinds with cited numbers
    assert CF.kind_of(f"/x/chemsim_labware/{SCINT}/cap.usda") == SCINT
    assert CF.kind_of(f"/x/chemsim_labware/{SCINT}/body.usda") is None       # never the glass
    assert CF.kind_of(f"/x/chemsim_labware/{HS}/cap.usda") is None           # no maker's number: not with 1
    assert CF.kind_of(f"/x/chemsim_labware/agilent_vial_2ml_screw/cap.usda") is None
    monkeypatch.setenv(CF.ENV, "2")
    assert set(CF.kinds()) == {SCINT, VOA, HS, "agilent_vial_2ml_screw"}
    monkeypatch.setenv(CF.ENV, f"{HS}, nothing_of_that_name")
    assert CF.kinds() == (HS,)


def test_only_cited_rows_are_called_cited():
    for k, r in CF.FITS.items():
        assert r["basis"] in ("cited", "estimated", "line_to_line") and r["source"] and r["old_sides"] == 12
    assert CF.FITS[HS]["basis"] == "estimated" and CF.FITS[HS]["source"].startswith("ESTIMATED") and "no maker" in CF.FITS[HS]["source"]
    assert CF.FITS[SCINT]["inner_flat_m"] == pytest.approx(0.02210 / 2) and CF.FITS[VOA]["inner_flat_m"] == pytest.approx(0.02400 / 2)


def test_the_plan_keeps_the_outline_and_the_height():
    old = ring(12, 0.010677, 0.00105, 0.006927, 0.0105, z=0.00525, a0=0.3)       # the scintillation vial's cap as shipped
    p = CF.plan(old, 0.01105)
    assert p["n"] == 24 and len(p["planks"]) == 24
    assert p["old"]["inner_flat_m"] == pytest.approx(0.010677, abs=1e-7) and p["old"]["n"] == 12
    for c, a, s in p["planks"]:
        r = math.hypot(c[0], c[1])
        assert r - s[0] / 2 == pytest.approx(0.01105, abs=1e-9)                  # inner face
        assert s[0] == pytest.approx(CF.MIN_WALL_M) and s[2] == pytest.approx(0.0105) and c[2] == pytest.approx(0.00525)
        assert math.atan2(c[1], c[0]) == pytest.approx(math.atan2(math.sin(a), math.cos(a)), abs=1e-9)
        assert math.hypot(r + s[0] / 2, s[1] / 2) <= p["old"]["outer_corner_m"] + CF.OUTLINE_TOL_M
        assert s[1] >= 2 * (r + s[0] / 2) * math.tan(math.pi / 24)               # no slit between neighbours
    assert p["planks"][0][1] == pytest.approx(0.3)


def test_the_plan_takes_more_sides_when_24_leave_the_outline():
    old = ring(12, 0.008754, 0.00105, 0.005796, 0.009)                           # the headspace vial's cap as shipped
    p = CF.plan(old, 0.009138)
    assert p["n"] == 32 and p["outline_passed_m"] <= CF.OUTLINE_TOL_M
    q = CF.plan(old, 0.0098)                                                     # cannot fit at all: the most sides, and it says by how much
    assert q["n"] == 48 and q["outline_passed_m"] > 0.0005


def test_the_plan_refuses_what_is_not_a_ring_or_would_narrow():
    old = ring(12, 0.010677, 0.00105, 0.006927, 0.0105)
    with pytest.raises(ValueError):
        CF.plan(old, 0.0100)                                                     # narrower than it is
    with pytest.raises(ValueError):
        CF.plan(old[:5] + [((0.02, 0.0, 0.0), 0.0, (0.001, 0.006, 0.0105))], 0.01105)
    with pytest.raises(ValueError):
        CF.plan(old[:2], 0.01105)


def test_box_points_and_quaternion():
    P = np.array(CF.box_points((0.00105, 0.006, 0.009)))
    assert P.shape == (8, 3) and np.allclose(P.max(0) - P.min(0), (0.00105, 0.006, 0.009)) and np.allclose(P.mean(0), 0)
    assert P[0].tolist() == pytest.approx([-0.000525, -0.003, 0.0045]) and P[7].tolist() == pytest.approx([0.000525, 0.003, -0.0045])
    w, x, y, z = CF.yaw_quat(math.pi / 3)
    assert (x, y) == (0.0, 0.0) and 2 * math.atan2(z, w) == pytest.approx(math.pi / 3)


# ---------------------------------------------------------------- on a stage (pxr, no simulator)
def _stage(kind):
    pxr = pytest.importorskip("pxr")
    from pxr import Usd

    f = f"{DATA}/{kind}/cap.usda"
    if not os.path.isfile(f):
        pytest.skip("the build's labware files are not on this machine")
    st = Usd.Stage.CreateInMemory()
    top = st.DefinePrim("/World/env_0/Objects_cap", "Xform")
    top.GetReferences().AddReference(f)
    return st, "/World/env_0/Objects_cap"


def _hulls(st, root, file=None):
    from pxr import Usd, UsdGeom

    if file:
        st = Usd.Stage.Open(file)
        root = str(st.GetDefaultPrim().GetPath())
    out = []
    for p in Usd.PrimRange(st.GetPrimAtPath(root)):
        if p.IsA(UsdGeom.Mesh) and "PhysicsCollisionAPI" in p.GetAppliedSchemas():
            M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            P = np.c_[np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), float), np.ones(len(UsdGeom.Mesh(p).GetPointsAttr().Get()))] @ M
            out.append((p, P[:, :3]))
    return out


def _wall(H):
    off = [P for _p, P in H if np.linalg.norm(P.mean(0)[:2]) > 1e-4]
    flat = min(float((P[:, :2] @ (P.mean(0)[:2] / np.linalg.norm(P.mean(0)[:2]))).min()) for P in off)
    return len(off), flat, max(float(np.hypot(P[:, 0], P[:, 1]).max()) for P in off), min(float(P[:, 2].min()) for P in off), max(float(P[:, 2].max()) for P in off)


@pytest.mark.parametrize("kind,sides,room_mm", [(SCINT, 24, (0.23, 0.25)), (VOA, 24, (0.19, 0.22)), (HS, 32, (0.29, 0.31)), ("agilent_vial_2ml_screw", 48, (0.19, 0.21))])
def test_the_build_s_cap_gets_its_room_and_keeps_everything_else(kind, sides, room_mm):
    st, root = _stage(kind)
    H0 = _hulls(st, root)
    n0, flat0, out0, zlo0, zhi0 = _wall(H0)
    lid0 = [P.copy() for _p, P in H0 if np.linalg.norm(P.mean(0)[:2]) <= 1e-4]
    mass0 = st.GetPrimAtPath(root).GetAttribute("physics:mass").Get()
    vis0 = np.array(st.GetPrimAtPath(root + "/visual").GetAttribute("points").Get())
    r = CF.repair(st, root, kind)
    H1 = _hulls(st, root)
    n1, flat1, out1, zlo1, zhi1 = _wall(H1)
    assert (n0, n1) == (12, sides) and r["planks"] == sides and len(H1) == len(H0) + sides - 12
    assert flat1 == pytest.approx(CF.FITS[kind]["inner_flat_m"], abs=2e-7) and flat1 > flat0
    assert out1 <= out0 + CF.OUTLINE_TOL_M + 1e-7                                # the hand meets the same cap
    assert (zlo1, zhi1) == pytest.approx((zlo0, zhi0), abs=1e-7)
    lid1 = [P for _p, P in H1 if np.linalg.norm(P.mean(0)[:2]) <= 1e-4]
    assert len(lid1) == len(lid0) == 1 and np.allclose(lid1[0], lid0[0])         # the lid plank untouched: the cap rests on the rim as before
    assert st.GetPrimAtPath(root).GetAttribute("physics:mass").Get() == mass0
    assert np.array_equal(np.array(st.GetPrimAtPath(root + "/visual").GetAttribute("points").Get()), vis0)        # what is drawn
    keep = None
    for p, P in H1:                                                               # every piece: the same schemas and offsets as before
        assert {"PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"} <= set(p.GetAppliedSchemas())
        assert p.GetAttribute("physics:approximation").Get() == "convexHull" and p.GetAttribute("visibility").Get() == "invisible"
        k = (p.GetAttribute("physxCollision:contactOffset").Get(), p.GetAttribute("physxCollision:restOffset").Get())
        keep = keep or k
        assert k == keep and k[0] is not None
    for _p, P in H1:                                                              # each plank at least as thick as PhysX leaves alone
        if np.linalg.norm(P.mean(0)[:2]) > 1e-4:
            u = P.mean(0)[:2] / np.linalg.norm(P.mean(0)[:2])
            assert np.ptp(P[:, :2] @ u) >= CF.MIN_WALL_M - 1e-7
    # against its own glass: the corner of the glass ring inside the skirt
    G = _hulls(None, None, f"{DATA}/{kind}/body.usda")
    import json

    seat = None
    with open(f"{DATA}/labware_index.json") as f:
        seat = (json.load(f).get("labware." + kind) or {}).get("cap_seat_m")
    if seat is None:                                                              # the scintillation vial's row is added in memory by the build
        seat = [0, 0, 0.0485]
    band = [P for _p, P in G if P[:, 2].max() > seat[2] + zlo1 + 1e-5 and P[:, 2].min() < seat[2] + zhi1 - 1e-5 and np.linalg.norm(P.mean(0)[:2]) > 1e-4]
    corner = max(float(np.hypot(P[:, 0], P[:, 1]).max()) for P in band)
    assert flat0 - corner < 0                                                     # as shipped: the cap's faces inside the glass's corners
    assert room_mm[0] <= 1e3 * (flat1 - corner) <= room_mm[1]
    with pytest.raises(RuntimeError):                                             # a second pass does not find the 12 planks: nothing is done twice
        CF.repair(st, root, kind)


def test_nothing_is_touched_without_the_setting(monkeypatch):
    monkeypatch.setenv(CF.ENV, "0")
    st, root = _stage(SCINT)
    before = st.GetRootLayer().ExportToString()

    class Cfg:
        usd_path = f"{DATA}/{SCINT}/cap.usda"

    assert CF.kind_of(Cfg.usd_path) is None
    CF.RepairPart.on_spawn(root, Cfg, "objects", ())                              # returns before it asks for a stage
    assert st.GetRootLayer().ExportToString() == before


def test_the_push_on_cap_is_set_line_to_line_only_when_asked(monkeypatch):
    NMR = "norell_nmr_tube_5mm_7in"
    assert CF.FITS[NMR]["basis"] == "line_to_line" and CF.FITS[NMR]["inner_flat_m"] == pytest.approx(0.00497 / 2) and CF.FITS[NMR]["source"].startswith("ESTIMATED")
    for v, has in (("0", False), ("1", False), ("2", False), ("3", True), (NMR, True), (HS + "," + NMR, True)):
        monkeypatch.setenv(CF.ENV, v)
        assert (NMR in CF.kinds()) is has, v
    monkeypatch.setenv(CF.ENV, "2")
    assert set(CF.kinds()) == {SCINT, VOA, HS, "agilent_vial_2ml_screw"}                                # the value 2: what it meant, and the 2 mL vial since 12-25
    old = [((0.002717 * math.cos(2 * math.pi * k / 12), 0.002717 * math.sin(2 * math.pi * k / 12), 0.0055), 2 * math.pi * k / 12, (0.00105, 0.001923, 0.011)) for k in range(12)]      # the build's cap file
    pl = CF.plan(old, CF.FITS[NMR]["inner_flat_m"])
    assert pl["n"] == 48 and pl["inner_flat_m"] == pytest.approx(0.002485) and pl["wall_m"] == CF.MIN_WALL_M
    assert pl["old"]["inner_flat_m"] == pytest.approx(0.002192, abs=2e-6) and 0.00010 < pl["outline_passed_m"] < 0.00020      # the wall keeps the importer's thickness: 0.16 mm past the old outline
    assert pl["inner_flat_m"] - 0.0024536 > 0 and pl["inner_flat_m"] <= 0.0025                # clear of the tube's collision corners, not wider than the drawn tube
