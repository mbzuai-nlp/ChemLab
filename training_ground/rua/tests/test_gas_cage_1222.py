"""rua/host2/gas_cage.py: the cage gate of lab 5 as two hinged leaves standing open, the hydrogen cylinder behind the leaf the task opens,
lab 3's cylinder cart out of the only way to the argon cylinder.  Offline: the room's tables and the stage as pxr reads it."""
import math

import numpy as np
import pytest

from rua.host2 import bodies as B
from rua.host2 import gas_cage as GC
from rua.host2.room import LABS
from rua.host2.room import nav as N
from rua.host2.room.tables import Room
from rua.tests import needs


def room(name, monkeypatch, on):
    needs.lab()
    monkeypatch.setenv(GC.ENV, "1" if on else "0")
    return Room(LABS[name])


def body():
    ad = B.get("unitree_g1d_dex3")
    fp = ad.footprint_m(None)
    return ad, fp, max(-fp[2], fp[3]) + 0.03


def test_off_changes_nothing(monkeypatch):
    for lab in ("lab1", "lab3", "lab5"):
        r = room(lab, monkeypatch, False)
        assert r.gas_cage is None and not any("gas_cage" in str(c.get("name")) for c in r.colliders)
    assert room("lab1", monkeypatch, True).gas_cage is None


def test_lab5_gate_open_and_a_way_in(monkeypatch):
    r = room("lab5", monkeypatch, True)
    names = [c["name"] for c in r.colliders]
    assert not any(n.startswith("sv_gate_") for n in names) and {"gas_cage_leaf_l", "gas_cage_leaf_r"} <= set(names)
    ad, fp, rad = body()
    occ = N.Occupancy(r)
    st = N.stations_for_body(r, occ, ad, rad, fp)
    g = st["gas_cabinet_flammable"]
    assert g["frame_xy"][0] < 1.6 and abs(g["facing_yaw"] - math.pi) < 1e-3                  # inside the cage, facing the cabinet
    assert occ.path(st["fridge_4c"]["frame_xy"], g["approach_xy"], rad)["ok"] and occ.path_outline(st["fridge_4c"]["approach_xy"], g["approach_xy"], fp)["ok"]
    g0 = GC.GATES["lab5"]
    clear = (g0["leaves"]["leaf_r"][1] - 0.005) - (g0["leaves"]["leaf_l"][1] + 0.005)          # between the posts
    assert clear > 2 * rad + 0.4                                                              # the body and 0.2 m on either side
    for n in g0["leaves"]:                                                                    # the open leaves lie along the fence, outside it, clear of posts and panels
        lo, hi = GC.outline(g0, n)
        assert lo[0] > 2.03 and hi[0] < 2.25 and (hi[1] < 3.05 or lo[1] > 4.19)
    lo, hi = GC.outline(g0, "leaf_l", 0.0)
    assert 1.98 < lo[0] and lo[1] > 3.05 and hi[1] < 3.62                                     # shut: in the fence line, its own half of the opening


def test_lab5_hydrogen_cylinder_behind_the_left_leaf(monkeypatch):
    r = room("lab5", monkeypatch, True)
    p = r.stage_poses(["/World/L6/Labware/cyl_h2_1", "/World/L6/Labware/cyl_h2ar_1", "/World/L6/Labware/cyl_n2_rb"])
    r0 = room("lab5", monkeypatch, False)
    p0 = r0.stage_poses(["/World/L6/Labware/cyl_h2_1", "/World/L6/Labware/cyl_h2ar_1", "/World/L6/Labware/cyl_n2_rb"])
    a, b = "/World/L6/Labware/cyl_h2_1", "/World/L6/Labware/cyl_h2ar_1"
    assert np.allclose(p[a][0][:2], p0[b][0][:2]) and np.allclose(p[b][0][:2], p0[a][0][:2]) and p[a][0][2] == p0[a][0][2] and p[a][1] == p0[a][1]
    assert p["/World/L6/Labware/cyl_n2_rb"] == p0["/World/L6/Labware/cyl_n2_rb"]
    assert p[a][0][1] < 7.3 < p0[a][0][1]                                                     # the cabinet's middle: the left leaf's half (the robot faces -x)


def test_lab3_cart_parked_and_the_stand_in_the_nook(monkeypatch):
    r = room("lab3", monkeypatch, True)
    from rua.host2.room.tables import aabb_of

    it = r.items["truck_01"]
    lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
    assert hi[0] < 3.0 and lo[1] > 2.55 and hi[1] < 4.05 and lo[0] > 2.2                       # at the island's west end, off it
    others = [aabb_of(i["M"], i["bmin"], i["bmax"]) for i in r.layout["items"] if i["name"] != "truck_01"] + [(np.array(c["lo"]), np.array(c["hi"])) for c in r.colliders]
    assert not any(a[0] < hi[0] and b[0] > lo[0] and a[1] < hi[1] and b[1] > lo[1] and a[2] < hi[2] and b[2] > 0.02 for a, b in others)
    ad, fp, rad = body()
    occ = N.Occupancy(r)
    st = N.stations_for_body(r, occ, ad, rad, fp)
    g = st["cylinder_wall_f1"]
    assert abs(g["frame_xy"][0] - 0.375) < 0.01 and 6.5 < g["frame_xy"][1] < 6.6 and g["approach_v_m"] == pytest.approx(ad.v_default)
    assert all(v is not None and v.get("approach_xy") is not None for v in st.values())
    assert occ.path(st["carbolite_tf1_12_60_300"]["frame_xy"], g["approach_xy"], rad)["ok"]
    cyl = r.items["cyl_ar_10l_tf1"]["M"]
    assert math.hypot(cyl[0][3] - g["frame_xy"][0], cyl[1][3] - g["frame_xy"][1]) < 0.66      # was 1.12 m


def test_stage_build(monkeypatch):
    needs.lab()
    from pxr import Usd, UsdGeom, UsdPhysics

    monkeypatch.setenv(GC.ENV, "1")
    st = Usd.Stage.Open(LABS["lab5"]["stage"])
    st.SetEditTarget(st.GetSessionLayer())
    out = GC.build(st, "/World", LABS["lab5"])
    assert set(out["leaves"]) == {"leaf_l", "leaf_r"} and GC.leaf_angles(st, "/World") == {"leaf_l": 170.0, "leaf_r": 170.0}
    assert not st.GetPrimAtPath("/World/L6/Colliders/sv_gate_3_05").IsActive() and not st.GetPrimAtPath("/World/L6/Services/geo_safety_yellow").IsActive()
    for n in ("leaf_l", "leaf_r"):
        p = st.GetPrimAtPath(f"/World/GasCage/{n}")
        assert p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.MassAPI(p).GetMassAttr().Get() == GC.MASS_KG
        j = UsdPhysics.RevoluteJoint(st.GetPrimAtPath(f"/World/GasCage/hinge_{n}"))
        lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
        assert hi - lo == GC.LIMIT_DEG and (lo == 0.0 or hi == 0.0) and j.GetBody1Rel().GetTargets() == [p.GetPath()]
        assert sum(1 for c in p.GetChildren() if c.HasAPI(UsdPhysics.CollisionAPI)) == 8 and UsdGeom.Mesh(st.GetPrimAtPath(f"/World/GasCage/{n}/drawn")).GetPointsAttr().Get()
    st3 = Usd.Stage.Open(LABS["lab3"]["stage"])
    st3.SetEditTarget(st3.GetSessionLayer())
    assert GC.build(st3, "/World", LABS["lab3"])["moved_to"]["truck_01"][:2] == [2.6144, 3.3]
    monkeypatch.setenv(GC.ENV, "0")
    assert GC.build(Usd.Stage.Open(LABS["lab5"]["stage"]), "/World", LABS["lab5"]) is None


def test_switch_names_labs(monkeypatch):
    needs.lab()
    monkeypatch.setenv(GC.ENV, "lab5")
    assert Room(LABS["lab3"]).gas_cage is None and Room(LABS["lab5"]).gas_cage is not None and GC.on() and GC.on("lab5") and not GC.on("lab3")
    monkeypatch.setenv(GC.ENV, "lab3,lab5")
    assert Room(LABS["lab3"]).gas_cage is not None and Room(LABS["lab5"]).gas_cage is not None
    monkeypatch.setenv(GC.ENV, "0")
    assert not GC.on() and not GC.on("lab5")


def test_lab3_alicat_on_its_stand(monkeypatch):
    from pxr import Usd, UsdGeom, UsdPhysics

    from rua.host2.room.tables import aabb_of

    r0 = room("lab3", monkeypatch, False)
    path = "/World/L6/Instruments/alicat_mc_1slpm_rev6_01"
    z0 = r0.stage_poses([path])[path][0][2]
    assert sum(1 for c in r0.colliders if "_mfc_" in c["name"]) == 8
    r = room("lab3", monkeypatch, True)
    k = GC.RAISED["lab3"]
    (x, y, z), q = r.stage_poses([path])[path]
    assert z == pytest.approx(z0 + 0.25) and (x, y) == r0.stage_poses([path])[path][0][:2] and q == r0.stage_poses([path])[path][1]
    it = r.items[k["unit"]]
    lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
    top = max(b[1][2] for b in k["stand"])
    assert lo[2] == pytest.approx(top) and top == pytest.approx(0.900 + k["dz"])                # it stands on the stand's top plate, the stand on the bench top
    for a, b in k["stand"]:                                                                    # the stand under it, on the bench, no wider than 20 mm round its box
        assert a[0] > lo[0] - 0.02 and b[0] < hi[0] + 0.02 and a[1] > lo[1] - 0.02 and b[1] < hi[1] + 0.02 and a[2] >= 0.9
    names = [c["name"] for c in r.colliders]
    assert not any("sv_gl_F1_mfc" in n for n in names) and "gas_cage_mfc_stand" in names and len(r.colliders) == len(r0.colliders) - 7
    st = Usd.Stage.Open(LABS["lab3"]["stage"])
    st.SetEditTarget(st.GetSessionLayer())
    faces = len(UsdGeom.Mesh(st.GetPrimAtPath("/World/L6/Services/geo_pu_green")).GetFaceVertexCountsAttr().Get())
    out = GC.build(st, "/World", LABS["lab3"])["raised"]
    assert out["colliders_off"] == 8 and list(out["faces_cut"]) == ["geo_pu_green"] and out["own_copy_lifted"]
    g = UsdGeom.Mesh(st.GetPrimAtPath("/World/L6/Services/geo_pu_green"))
    cnt, idx = g.GetFaceVertexCountsAttr().Get(), g.GetFaceVertexIndicesAttr().Get()
    assert len(cnt) == faces - out["faces_cut"]["geo_pu_green"] and sum(cnt) == len(idx) and 0 < len(cnt)
    assert not st.GetPrimAtPath("/World/L6/Colliders/sv_gl_F1_mfc_in_s3").IsActive() and st.GetPrimAtPath("/World/L6/Colliders/sv_grommet_alicat_mc_1slpm_rev6_01_0").IsActive()
    assert sum(1 for c in st.GetPrimAtPath("/World/GasCage/mfc_stand").GetChildren() if c.HasAPI(UsdPhysics.CollisionAPI)) == 3
    assert GC.build(st, "/World", LABS["lab3"])["raised"] is None                                # once


def test_lab3_alicat_on_a_lab_jack(monkeypatch):
    """HOST2_ALICAT_FIX: the laboratory jack (Atom Scientific 167-EA-003, 150 x 150 mm, set to 250 mm) in place of the shop-made stand; default off."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from rua.host2.room.tables import aabb_of

    k = GC.RAISED["lab3"]
    j, path = k["jack"], "/World/L6/Instruments/alicat_mc_1slpm_rev6_01"
    monkeypatch.delenv(GC.STAND_ENV, raising=False)
    r0 = room("lab3", monkeypatch, True)
    assert not GC.jack_on() and GC._stand(k) == tuple(k["stand"])                                # default: the stand as it was
    c0 = next(c for c in r0.colliders if c["name"] == "gas_cage_mfc_stand")
    assert c0["lo"] == [min(b[0][i] for b in k["stand"]) for i in range(3)]
    monkeypatch.setenv(GC.STAND_ENV, "1")
    r = room("lab3", monkeypatch, True)
    assert GC.jack_on() and GC._stand(k) == tuple(j["collision"]) and len(j["collision"]) == 5 and len(j["bars"]) == 8
    assert r.stage_poses([path]) == r0.stage_poses([path])                                      # the instrument where the stand held it
    base, top = j["collision"][:2]
    for lo, hi in (base, top):                                                                 # the product's plates: 150 x 150 mm
        assert hi[0] - lo[0] == pytest.approx(0.150) and hi[1] - lo[1] == pytest.approx(0.150)
    assert base[0][2] == pytest.approx(0.900) and top[1][2] == pytest.approx(0.900 + k["dz"]) and 0.060 <= k["dz"] <= 0.275      # on the bench top, inside the jack's range
    it = r.items[k["unit"]]
    lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
    assert lo[2] == pytest.approx(top[1][2]) and top[0][0] <= lo[0] and hi[0] <= top[1][0] and top[0][1] <= lo[1] and hi[1] <= top[1][1]      # it stands on the top plate
    assert 0.0 < top[1][0] - hi[0] < 0.010                                                     # its face at the plate's front edge: nothing before the keys
    c = next(c for c in r.colliders if c["name"] == "gas_cage_mfc_stand")
    assert c["lo"] == [min(b[0][i] for b in j["collision"]) for i in range(3)] and c["hi"] == [max(b[1][i] for b in j["collision"]) for i in range(3)]
    for o in r.colliders:                                                                      # nothing of the room inside the jack (the bench grommet beside it)
        if o["name"] != "gas_cage_mfc_stand":
            assert not all(o["lo"][i] < c["hi"][i] - 1e-9 and o["hi"][i] > c["lo"][i] + 1e-9 for i in range(3)), o["name"]
    assert len(r.colliders) == len(r0.colliders)
    st = Usd.Stage.Open(LABS["lab3"]["stage"])
    st.SetEditTarget(st.GetSessionLayer())
    out = GC.build(st, "/World", LABS["lab3"])["raised"]
    assert out["stand"] == "jack" and out["stand_boxes"] == 5
    assert sum(1 for p in st.GetPrimAtPath("/World/GasCage/mfc_stand").GetChildren() if p.HasAPI(UsdPhysics.CollisionAPI)) == 5
    m = UsdGeom.Mesh(st.GetPrimAtPath("/World/GasCage/mfc_stand/drawn"))
    assert len(m.GetFaceVertexCountsAttr().Get()) == 6 * (len(j["drawn"]) + 8) and len(m.GetPointsAttr().Get()) == 8 * (len(j["drawn"]) + 8)
    ext = m.GetExtentAttr().Get()
    assert ext[0][2] == pytest.approx(0.900, abs=1e-4) and ext[1][2] == pytest.approx(1.150, abs=1e-4)
    monkeypatch.delenv(GC.STAND_ENV, raising=False)
    st = Usd.Stage.Open(LABS["lab3"]["stage"])
    st.SetEditTarget(st.GetSessionLayer())
    out = GC.build(st, "/World", LABS["lab3"])["raised"]
    assert "stand" not in out and out["stand_boxes"] == 3                                       # off: as it was
