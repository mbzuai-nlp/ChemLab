"""the push cap of the 5 mm NMR tube goes onto its glass (rua/host2/cap_push.py, HOST2_CAP_PUSH)."""
from rua import where as WH
import math
import os

import numpy as np
import pytest

from rua.host2 import cap_fit as CF
from rua.host2 import cap_push as CP

DATA = os.path.join(str(WH.SNAPSHOT), "matterix_root/source/matterix_assets/data/chemsim_labware")
NMR = "norell_nmr_tube_5mm_7in"
GLASS_CORNER_M, GLASS_FLAT_M = 0.0024536, 0.0022123          # the build's tube, its top 8 mm: 8 planks


def ring(n, inner, t, w, h, z=0.0055, a0=0.0):
    rc = inner + t / 2
    return [((rc * math.cos(a0 + 2 * math.pi * k / n), rc * math.sin(a0 + 2 * math.pi * k / n), z), a0 + 2 * math.pi * k / n, (t, w, h)) for k in range(n)]


SHIPPED = ring(12, 0.0021925, 0.00105, 0.001923, 0.011)       # the build's cap file


def test_the_setting(monkeypatch):
    monkeypatch.delenv(CP.ENV, raising=False)
    assert CP.spec() is None and not CP.on() and CP.kind_of(f"/x/chemsim_labware/{NMR}/cap.usda") is None
    monkeypatch.setenv(CP.ENV, "0")
    assert not CP.on()
    monkeypatch.setenv(CP.ENV, "1")
    assert CP.spec() == (CP.GIVE_M, CP.LEAD_M) == (0.0003, 0.0015) and CP.on()
    assert CP.kind_of(f"/x/chemsim_labware/{NMR}/cap.usda") == NMR
    assert CP.kind_of(f"/x/chemsim_labware/{NMR}/body.usda") is None                       # the glass is never touched
    assert CP.kind_of("/x/chemsim_labware/agilent_hs_vial_20ml/cap.usda") is None          # nor any other cap
    monkeypatch.setenv(CP.ENV, "0.2:2")
    assert CP.spec() == pytest.approx((0.0002, 0.002))
    for bad in ("3", "yes", "0.3", "0:3", "0.7:3", "0.3:0.5", "0.3:7", "0.3:3:1"):
        monkeypatch.setenv(CP.ENV, bad)
        with pytest.raises(ValueError):
            CP.spec()


def test_the_drawn_bore(monkeypatch):
    """value 2: the wall where the cap's own picture has its sleeve (inner radius 3.015 mm, 0.53 mm of air a side on the cited glass)"""
    monkeypatch.setenv(CP.ENV, "1")
    assert CP.bore(NMR) == CP.BORE_FLAT_M
    monkeypatch.setenv(CP.ENV, "2")
    k = CP.spec()
    assert CP.on() and k == (CP.DRAWN_GIVE_M, CP.DRAWN_LEAD_M) == (0.00005, 0.001) and CP.bore(NMR) == CP.DRAWN_FLAT_M == 0.003015
    assert CP.DRAWN_FLAT_M - CP.TUBE_OD_M / 2 == pytest.approx(0.00053)
    pl = CP.plan(SHIPPED, CP.DRAWN_FLAT_M, *k)
    assert pl["n"] == CP.SIDES == 20 and len(pl["upper"]) == len(pl["lower"]) == 20
    assert min(min(size) for _p, _a, size in [(r[0], r[1], r[-1]) for r in pl["upper"]]) >= 0.00105 - 1e-9


def test_what_is_cited_and_what_is_estimated():
    assert CP.TUBE_OD_M == 0.00497 and CP.TUBE_ID_M == 0.00420                              # the maker's two diameters
    assert CP.BORE_FLAT_M == pytest.approx(0.002485)                                       # the cap's bore when on: the glass's own radius, nothing added
    row = CP.PUSH[NMR]
    assert row["basis"] == "estimated" and "CITED" in row["source"] and "ESTIMATED" in row["source"]
    rim = (CP.TUBE_OD_M - CP.TUBE_ID_M) / 4                                                # half the wall: the most a rim can be rounded
    wall = 0.0068 / 2 - CP.BORE_FLAT_M                                                     # the drawn cap's outside less the tube
    per_n = CP.give_of_ring_m_per_n(200e6, wall, CP.BORE_FLAT_M + wall / 2, CP.LEAD_M)     # of the diameter
    assert rim == pytest.approx(0.0001925) and per_n == pytest.approx(1.98e-4, rel=0.02)
    assert abs(CP.GIVE_M - (rim + 1.0 * per_n / 2)) < 0.00002                              # the estimate is these two, at 1 N, and no more
    edge = math.sqrt((CP.BORE_FLAT_M + wall / 2) * wall) / (3 * (1 - 0.4 ** 2)) ** 0.25     # how far a thin sleeve's opening reaches from its free edge
    assert edge == pytest.approx(0.0013, abs=0.00005) and edge <= CP.LEAD_M <= edge + 0.00025
    assert CP.give_of_ring_m_per_n(130e6, wall, CP.BORE_FLAT_M + wall / 2, CP.LEAD_M) > per_n > CP.give_of_ring_m_per_n(390e6, wall, CP.BORE_FLAT_M + wall / 2, CP.LEAD_M)


def test_the_plan():
    pl = CP.plan(SHIPPED, CP.BORE_FLAT_M, CP.GIVE_M, CP.LEAD_M)
    assert pl["n"] == CP.SIDES == 20 and len(pl["upper"]) == len(pl["lower"]) == 20
    assert pl["old"]["n"] == 12 and pl["old"]["inner_flat_m"] == pytest.approx(0.0021925, abs=1e-7)
    assert pl["bore_flat_m"] == pytest.approx(0.002485) and pl["mouth_flat_m"] == pytest.approx(0.002785) and pl["z_m"] == pytest.approx((0.0, 0.011))
    c, a, (t, w, h) = pl["upper"][0]
    assert math.hypot(c[0], c[1]) - t / 2 == pytest.approx(0.002485) and t == CF.MIN_WALL_M and (c[2] - h / 2, c[2] + h / 2) == pytest.approx((0.0015, 0.011))
    assert min(t, w, h) >= CF.MIN_WALL_M                                                   # no side of a plank under what PhysX leaves alone (the importer's rule), the width too
    assert 2 * (0.002485 + t) * math.tan(math.pi / 22) * CF.EDGE < CF.MIN_WALL_M           # and with 22 sides the width would be
    c, a, pts = pl["lower"][0]
    P = np.array(pts) + [math.hypot(c[0], c[1]), 0.0, c[2]]                                # plank 0 stands on the x axis
    top, bot = P[P[:, 2] > 0.00075], P[P[:, 2] < 0.00075]
    assert (P[:, 2].min(), P[:, 2].max()) == pytest.approx((0.0, 0.0015))
    assert top[:, 0].min() == pytest.approx(0.002485) and bot[:, 0].min() == pytest.approx(0.002785)          # the inner face leans out to the mouth
    lean = math.atan2(0.0003, 0.0015)
    assert pl["lean_deg"] == pytest.approx(math.degrees(lean)) and np.ptp(top[:, 0]) * math.cos(lean) == pytest.approx(CF.MIN_WALL_M)     # as thick, square to its face, as PhysX leaves alone
    assert np.ptp(bot[:, 0]) == pytest.approx(np.ptp(top[:, 0])) and np.ptp(bot[:, 1]) > np.ptp(top[:, 1]) >= CF.MIN_WALL_M
    assert [CP.flat_at(pl, z) for z in (0.0, 0.00075, 0.0015, 0.008)] == pytest.approx([0.002785, 0.002635, 0.002485, 0.002485])
    assert 0.00019 < pl["outline_passed_m"] < 0.00021 and 0.00051 < pl["outline_passed_mouth_m"] < 0.00054
    # against the build's glass: clear of its corners everywhere, never wider than the cited tube where the cap sits when on
    assert 0.0 < pl["bore_flat_m"] - GLASS_CORNER_M < 0.00004 and pl["mouth_flat_m"] - GLASS_CORNER_M == pytest.approx(0.00033, abs=0.00001)
    assert pl["old"]["inner_flat_m"] - GLASS_CORNER_M == pytest.approx(-0.00026, abs=0.00001) and pl["old"]["inner_flat_m"] < GLASS_FLAT_M      # as shipped: inside the glass at every turn
    # the same from a wall that cap_fit has already set line to line
    again = CP.plan(ring(48, 0.002485, 0.00105, 0.000472, 0.011), CP.BORE_FLAT_M, CP.GIVE_M, CP.LEAD_M)
    assert np.allclose([u[0] for u in again["upper"]], [u[0] for u in pl["upper"]]) and np.allclose([u[2] for u in again["upper"]], [u[2] for u in pl["upper"]])
    assert np.allclose([l[2] for l in again["lower"]], [l[2] for l in pl["lower"]])


def test_the_plan_refuses():
    with pytest.raises(ValueError):
        CP.plan(SHIPPED[:5] + ring(7, 0.004, 0.00105, 0.001, 0.011), CP.BORE_FLAT_M, CP.GIVE_M, CP.LEAD_M)       # not one ring
    with pytest.raises(ValueError):
        CP.plan(ring(12, 0.0026, 0.00105, 0.001923, 0.011), CP.BORE_FLAT_M, CP.GIVE_M, CP.LEAD_M)               # a wall wider than the bore: nothing is narrowed
    with pytest.raises(ValueError):
        CP.plan(SHIPPED, CP.BORE_FLAT_M, CP.GIVE_M, 0.0105)                                                     # the mouth part would be the whole wall
    with pytest.raises(ValueError):
        CP.plan(SHIPPED, CP.BORE_FLAT_M, 0.0, CP.LEAD_M)


# ---------------------------------------------------------------- on a stage (pxr, no simulator)
def _stage():
    pytest.importorskip("pxr")
    from pxr import Usd

    f = f"{DATA}/{NMR}/cap.usda"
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


def _flat(P, zlo, zhi):
    """The inner face's distance from the axis of the piece's points between two heights."""
    u = P.mean(0)[:2] / np.linalg.norm(P.mean(0)[:2])
    m = (P[:, 2] >= zlo - 1e-7) & (P[:, 2] <= zhi + 1e-7)
    return float((P[m][:, :2] @ u).min()) if m.any() else None


def _check(st, root, H0, lid0, mass0, vis0, give, lead):
    H1 = _hulls(st, root)
    wall = [P for _p, P in H1 if np.linalg.norm(P.mean(0)[:2]) > 1e-4]
    assert len(wall) == 40 and len(H1) == 41
    up = [P for P in wall if P[:, 2].min() > lead - 1e-6]
    low = [P for P in wall if P[:, 2].max() < lead + 1e-6]
    assert len(up) == len(low) == 20
    for P in up:
        assert _flat(P, 0, 1) == pytest.approx(CP.BORE_FLAT_M, abs=2e-7) and (P[:, 2].min(), P[:, 2].max()) == pytest.approx((lead, 0.011), abs=1e-6)
    for P in low:
        assert _flat(P, lead, lead) == pytest.approx(CP.BORE_FLAT_M, abs=2e-7) and _flat(P, 0.0, 0.0) == pytest.approx(CP.BORE_FLAT_M + give, abs=2e-7)
        u = P.mean(0)[:2] / np.linalg.norm(P.mean(0)[:2])
        top = P[P[:, 2] > lead / 2]
        assert np.ptp(top[:, :2] @ u) * math.cos(math.atan2(give, lead)) >= CF.MIN_WALL_M - 1e-7
    for P in up:
        u = P.mean(0)[:2] / np.linalg.norm(P.mean(0)[:2])
        assert np.ptp(P[:, :2] @ u) >= CF.MIN_WALL_M - 1e-7
    lid1 = [P for _p, P in H1 if np.linalg.norm(P.mean(0)[:2]) <= 1e-4]
    assert len(lid1) == len(lid0) == 1 and np.allclose(lid1[0], lid0[0])                    # the lid plank untouched
    assert st.GetPrimAtPath(root).GetAttribute("physics:mass").Get() == mass0
    assert np.array_equal(np.array(st.GetPrimAtPath(root + "/visual").GetAttribute("points").Get()), vis0)        # what is drawn
    keep = None
    for p, _P in H1:                                                                         # every piece: the same schemas and offsets as before
        assert {"PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"} <= set(p.GetAppliedSchemas())
        assert p.GetAttribute("physics:approximation").Get() == "convexHull" and p.GetAttribute("visibility").Get() == "invisible"
        k = (p.GetAttribute("physxCollision:contactOffset").Get(), p.GetAttribute("physxCollision:restOffset").Get())
        keep = keep or k
        assert k == keep and k[0] is not None
    return wall


@pytest.mark.parametrize("give,lead", [(CP.GIVE_M, CP.LEAD_M), (0.0003, 0.003)])
def test_the_build_s_cap_gets_its_bore_and_mouth_and_keeps_everything_else(give, lead):
    st, root = _stage()
    H0 = _hulls(st, root)
    wall0 = [P for _p, P in H0 if np.linalg.norm(P.mean(0)[:2]) > 1e-4]
    lid0 = [P.copy() for _p, P in H0 if np.linalg.norm(P.mean(0)[:2]) <= 1e-4]
    mass0 = st.GetPrimAtPath(root).GetAttribute("physics:mass").Get()
    vis0 = np.array(st.GetPrimAtPath(root + "/visual").GetAttribute("points").Get())
    assert len(wall0) == 12 and _flat(wall0[0], 0, 1) == pytest.approx(0.0021925, abs=2e-7)
    r = CP.repair(st, root, give, lead)
    assert r["planks"] == 40 and r["planks_before"] == 12 and r["bore_flat_mm"] == 2.485 and r["mouth_flat_mm"] == pytest.approx(2.485 + 1e3 * give) and r["basis"] == "estimated"
    _check(st, root, H0, lid0, mass0, vis0, give, lead)
    # against its own glass (the build's tube file): the corner of the glass ring that is inside the cap when it is on
    G = _hulls(None, None, f"{DATA}/{NMR}/body.usda")
    band = [P for _p, P in G if P[:, 2].max() > 0.1779 and np.linalg.norm(P.mean(0)[:2]) > 1e-4]
    corner = max(float(np.hypot(P[:, 0], P[:, 1]).max()) for P in band)
    assert len(band) == 8 and corner == pytest.approx(GLASS_CORNER_M, abs=1e-7)
    assert _flat(wall0[0], 0, 1) - corner < 0 < CP.BORE_FLAT_M - corner < 0.00004           # as shipped inside the glass; now clear of it, and no room to speak of
    with pytest.raises(ValueError):                                                          # a second pass does not find one ring: nothing is done twice
        CP.repair(st, root, give, lead)


def test_after_cap_fit_s_line_to_line_the_result_is_the_same():
    if NMR not in CF.FITS:
        pytest.skip("this tree's cap_fit.py has no row for the push cap")
    st, root = _stage()
    H0 = _hulls(st, root)
    lid0 = [P.copy() for _p, P in H0 if np.linalg.norm(P.mean(0)[:2]) <= 1e-4]
    mass0 = st.GetPrimAtPath(root).GetAttribute("physics:mass").Get()
    vis0 = np.array(st.GetPrimAtPath(root + "/visual").GetAttribute("points").Get())
    CF.repair(st, root, NMR)
    r = CP.repair(st, root)
    assert r["planks_before"] == 48 and r["inner_flat_before_mm"] == 2.485
    a = _check(st, root, H0, lid0, mass0, vis0, CP.GIVE_M, CP.LEAD_M)
    st2, root2 = _stage()
    CP.repair(st2, root2)
    b = [P for _p, P in _hulls(st2, root2) if np.linalg.norm(P.mean(0)[:2]) > 1e-4]
    key = lambda P: (round(float(P[:, 2].min()), 6), round(math.atan2(P.mean(0)[1], P.mean(0)[0]), 4))
    for P, Q in zip(sorted(a, key=key), sorted(b, key=key)):
        assert np.allclose(np.sort(P, axis=0), np.sort(Q, axis=0), atol=2e-7)


def test_nothing_is_touched_without_the_setting(monkeypatch):
    monkeypatch.setenv(CP.ENV, "0")
    st, root = _stage()
    before = st.GetRootLayer().ExportToString()

    class Cfg:
        usd_path = f"{DATA}/{NMR}/cap.usda"

    CP.RepairPart.on_spawn(root, Cfg, "objects", ())                                        # returns before it asks for a stage
    assert st.GetRootLayer().ExportToString() == before


def test_the_scene_names_the_part_after_cap_fit_s():
    import inspect

    SC = pytest.importorskip("rua.host2.scene")

    src = inspect.getsource(SC)
    if "cap_push" not in src:
        pytest.skip("this tree's scene.py does not name the part yet")
    assert src.index('("host2_cap_fit", _CF.RepairPart)') < src.index('("host2_cap_push", _CPU.RepairPart)')
