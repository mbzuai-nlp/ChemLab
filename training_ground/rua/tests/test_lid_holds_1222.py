"""rua/host2/lid_holds.py: the FTIR lid's band and scoop, the photometer cover that slides, the Turbiscan well's cover.  No simulator."""
from rua import where as WH
import math
import os

import numpy as np
import pytest

from rua.host2 import lid_holds as LH
from rua.host2.labtask import expand as EXP

DATA = f"{WH.SNAPSHOT}/matterix_root/source/matterix_assets/data/chemsim_articulated"
USD = {"jasco_ftir4700": f"{DATA}/jasco_ftir4700/model_4/model.usda", "hach_dr6000": f"{DATA}/hach_dr6000/model_5/model.usda",
       "microtrac_turbiscanlab": f"{DATA}/microtrac_turbiscanlab/model/model.usda"}
BUILD = f"{WH.SNAPSHOT}"


@pytest.fixture(scope="module")
def planner():
    if not os.path.isdir(BUILD):
        pytest.skip("default build not on this machine")
    from rua.isaac import index as IX
    return IX._ops()


def test_each_lid_has_a_setting_of_its_own_and_both_are_off(monkeypatch):
    for k in LH.ENVS.values():
        monkeypatch.delenv(k, raising=False)
    assert not LH.on() and not LH.on("jasco_ftir4700") and not LH.on("hach_dr6000")
    assert LH.hand_parts(EXP.HAND_PARTS) == {}                                   # off: the hand's verb as it is
    monkeypatch.setenv("HOST2_FTIR_LID", "1")
    assert LH.on() and LH.on("jasco_ftir4700") and not LH.on("hach_dr6000")
    assert LH.hand_parts(EXP.HAND_PARTS) == {}                                   # the FTIR lid stays a hinge
    assert set(LH.ENVS) == set(LH.REPAIRS)
    monkeypatch.setenv("HOST2_TURBISCAN_LID", "1")
    assert LH.setting() == "jasco_ftir4700,microtrac_turbiscanlab"               # what the simulator tells its driver
    assert LH.on("hach_dr6000", "hach_dr6000") and not LH.on("jasco_ftir4700", "hach_dr6000") and not LH.on(None, "")       # the simulator's word wins
    assert list(LH.hand_parts(EXP.HAND_PARTS, "hach_dr6000")) == [("hach_dr6000", "lid.set_angle")] and LH.hand_parts(EXP.HAND_PARTS, "") == {}


def test_the_driver_expands_a_lid_as_its_simulator_has_it(planner, monkeypatch):
    from matterix_tasks.chemlab_embodied import gestures as G
    for k in LH.ENVS.values():
        monkeypatch.delenv(k, raising=False)
    state = {"lid.angle_rad": 0.0, "lid.lift_m": 0.0}
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: dict(state))
    dr = ("hach_dr6000", {"calls": [{"capability": "lid.set_angle", "arguments": {"angle_rad": math.pi / 2}}], "verb": "open"})
    tb = ("microtrac_turbiscanlab", {"calls": [{"capability": "lid.set", "arguments": {"opened": True}}], "verb": "open"})
    off = EXP.Expander(world=None, gesture_planner=planner, hand_parts="1")
    def asbuilt(r, target):                                                      # off: the verb as it is, or (12-23 expand.HAND_PARTS_WAIT) no verb: the lab moves the lid itself
        return r == [] or (r[0]["gesture"]["kind"] != "slide" or target == 0.03) and r[0]["gesture"]["target"] == pytest.approx(target, abs=1e-4)
    assert asbuilt(off.instrument_op(*dr), math.pi / 2) and asbuilt(off.instrument_op(*tb), 0.03)
    on = EXP.Expander(world=None, gesture_planner=planner, hand_parts="1", lids="hach_dr6000,microtrac_turbiscanlab")
    v = on.instrument_op(*dr)[0]
    assert v["gesture"]["kind"] == "slide" and v["gesture"]["target"] == pytest.approx(LH.TRAVEL, abs=1e-4) and v["gesture"]["start"] == 0.0 and f"{LH.TRAVEL:.3f} m" in v["instruction"]
    v = on.instrument_op(*tb)[0]
    assert v["gesture"]["kind"] == "slide" and v["gesture"]["target"] == pytest.approx(LH.WELL_WAY) and "0.070 m" in v["instruction"]
    state["lid.lift_m"] = 0.03                                                   # the text world's "open"
    v = on.instrument_op("microtrac_turbiscanlab", {"calls": [{"capability": "lid.set", "arguments": {"opened": False}}], "verb": "load"})[0]
    assert v["gesture"]["start"] == pytest.approx(LH.WELL_WAY) and v["gesture"]["target"] == 0.0
    monkeypatch.setenv("HOST2_DR6000_LID", "1")                                  # the driver's own setting does not count against the simulator's word
    assert asbuilt(EXP.Expander(world=None, gesture_planner=planner, hand_parts="1", lids="").instrument_op(*dr), math.pi / 2)
    assert EXP.Expander(world=None, gesture_planner=planner, hand_parts="1").instrument_op(*dr)[0]["gesture"]["kind"] == "slide"      # no word (an older simulator): its own


def test_the_photometer_cover_is_a_slide_for_the_hand(monkeypatch):
    for k in LH.ENVS.values():
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    rows = LH.hand_parts(EXP.HAND_PARTS)
    assert list(rows) == [("hach_dr6000", "lid.set_angle")]
    r, was = rows[("hach_dr6000", "lid.set_angle")], EXP.HAND_PARTS[("hach_dr6000", "lid.set_angle")]
    assert r["kind"] == "slide" and r["joint"] == was["joint"] == "lid_hinge" and r["state"] == was["state"]
    assert r["scale"] * math.pi / 2 == pytest.approx(LH.TRAVEL)                  # the text world's fully open = the whole way
    assert was["kind"] == "swing" and "scale" not in was                         # the table itself is not written to
    way = LH.REPAIRS["hach_dr6000"]["slide"]["lid_hinge"][1]
    assert np.linalg.norm(way) == pytest.approx(1.0) and way[1] > 0.99 and way[2] > 0     # back, up the cover's own slope


def test_the_turbiscan_cover_slides_for_the_hand(monkeypatch):
    for k in LH.ENVS.values():
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOST2_TURBISCAN_LID", "1")
    rows = LH.hand_parts(EXP.HAND_PARTS)
    assert list(rows) == [("microtrac_turbiscanlab", "lid.set")]
    r, was = rows[("microtrac_turbiscanlab", "lid.set")], EXP.HAND_PARTS[("microtrac_turbiscanlab", "lid.set")]
    assert r["kind"] == "slide" and r["joint"] == "lid_joint" and r["scale"] * 0.03 == pytest.approx(LH.WELL_WAY)
    assert r["goal"]["open"] == pytest.approx(LH.WELL_WAY) and r["goal"]["shut"] == 0.0 and r["goal"]["arg"] == "opened"
    assert was["goal"]["open"] == 0.03 and "scale" not in was                    # the table itself is not written to
    c = LH.REPAIRS["microtrac_turbiscanlab"]["cover"]["parts"]
    (cc, cr, ch), (kc, kr, kh) = c["lid_top"], c["lid_grip"]
    assert cr > 0.027 and LH.WELL_WAY >= cr + 0.027                              # the cover closes the 54 mm well and, pushed aside, leaves it free
    assert kc[2] - kh / 2 == pytest.approx(cc[2] + ch / 2) and abs(kc[0]) + kr <= cr       # the knob stands on the cover, inside its edge
    assert kh >= 0.018 and 2 * kr >= 0.014                                       # a knob a finger meets from the side (the asset's: 13 x 12 mm, sunk level with the deck)


def test_the_ftir_band_and_scoop():
    r = LH.REPAIRS["jasco_ftir4700"]
    link, _at, c, size = r["hold"]
    lo, hi = np.array(c) - np.array(size) / 2, np.array(c) + np.array(size) / 2
    hinge = np.array([0.0, 0.06, 0.28])                                          # the lid's frame in the asset
    lo_a, hi_a = lo + hinge, hi + hinge
    (_l1, _a1, s_lo, s_hi), (_l2, _a2, c_lo, c_hi) = r["cuts"]
    assert link == "lid_handle" and hi_a[2] - lo_a[2] == pytest.approx(0.0335)
    assert s_lo[2] == pytest.approx(lo_a[2]) and s_lo[1] <= lo_a[1] and s_hi[1] >= hi_a[1]      # the wall ends where the band begins
    assert c_hi[2] >= s_lo[2] and c_hi[0] - c_lo[0] == pytest.approx(0.070) and s_lo[2] - c_lo[2] == pytest.approx(0.035)    # the scoop right under the band
    assert c_hi[1] < hi_a[1]                                                     # a back stays behind the scoop: the compartment is not opened


@pytest.mark.parametrize("iid", sorted(USD))
def test_on_the_asset_itself(iid):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    if not os.path.exists(USD[iid]):
        pytest.skip("the build's asset files are not on this machine")
    st, root = Usd.Stage.CreateInMemory(), "/World/envs/env_0/Articulations_Equipment_" + iid
    x = UsdGeom.Xform.Define(st, root)
    x.GetPrim().GetReferences().AddReference(USD[iid])
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 90)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(3.0, 2.0, 0.9)))
    got = LH.repair(st, root, iid)
    xc = UsdGeom.XformCache()
    w = xc.GetLocalToWorldTransform(st.GetPrimAtPath(root + "/Geometry/base_link")).GetInverse()

    def box(p):
        m = np.array(xc.GetLocalToWorldTransform(p) * w)
        h = 0.5 * np.abs(m[:3, :3]).sum(0)
        return m[3, :3] - h, m[3, :3] + h

    prims = list(Usd.PrimRange(st.GetPrimAtPath(root)))
    if iid == "jasco_ftir4700":
        assert got["lid_handle"] == ("hold", 1) and got["sample_chamber cuts"][0] >= 4 and got["sample_chamber cuts"][1] >= 4
        lo, hi = box(next(p for p in prims if p.GetName() == "lid_handle__collision_0000"))
        assert np.allclose(lo, (-0.1135, -0.3095, 0.219), atol=1e-4) and np.allclose(hi, (0.1135, -0.2885, 0.2525), atol=1e-4)
        walls = [box(p) for p in prims if p.IsA(UsdGeom.Cube) and p.GetName().startswith("sample_chamber__collision_")]
        inside = lambda q: any(np.all(q >= a - 1e-6) and np.all(q <= b + 1e-6) for a, b in walls)      # noqa: E731
        assert not inside(np.array([0.0, -0.300, 0.200]))                        # the scoop: free under the band's middle
        assert inside(np.array([0.0, -0.290, 0.200]))                            # its back
        assert inside(np.array([0.08, -0.300, 0.200]))                           # the wall beside it
        assert not inside(np.array([0.08, -0.300, 0.230]))                       # where the band is, no wall
        for p in prims:                                                          # what is drawn: sound meshes
            if p.IsA(UsdGeom.Mesh) and p.GetName() in ("lid_handle", "sample_chamber"):
                m = UsdGeom.Mesh(p)
                n, c, ix = len(m.GetPointsAttr().Get()), list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get())
                assert sum(c) == len(ix) and max(ix) < n and min(ix) >= 0
                for s in UsdGeom.Subset.GetAllGeomSubsets(m):
                    assert all(0 <= i < len(c) for i in s.GetIndicesAttr().Get())
        assert LH.repair  # (a second call is kept away by the mark on the asset's prim: RepairPart.on_spawn)
    elif iid == "microtrac_turbiscanlab":
        assert got["lid_joint carried by"] == "base_link" and got["lid_joint"]["travel_m"] == pytest.approx(LH.WELL_WAY)
        lid = st.GetPrimAtPath(root + "/Geometry/base_link/sample_cell/lid")
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.guide])
        base = st.GetPrimAtPath(root + "/Geometry/base_link")
        want = {"lid_top": ((-0.031, -0.039, 0.240), (0.031, 0.023, 0.243)), "lid_grip": ((0.014, -0.016, 0.243), (0.030, 0.0, 0.263))}
        for link, (lo, hi) in want.items():                                      # solid and drawn, the same box (the housing's frame)
            for q in (lid.GetChild("urdf_collision_proxies").GetChild(link + "__collision_0000"), lid.GetChild(f"{iid}__{link}")):
                b = bc.ComputeRelativeBound(q, base).ComputeAlignedRange()
                assert q.IsActive() and np.allclose(list(b.GetMin()), lo, atol=2e-4) and np.allclose(list(b.GetMax()), hi, atol=2e-4), (link, q.GetPath())
        on_now = [q.GetName() for q in list(lid.GetAllChildren()) + list(lid.GetChild("urdf_collision_proxies").GetAllChildren()) if q.IsActive()]
        assert sorted(on_now) == sorted(["urdf_collision_proxies", "lid_top__collision_0000", "lid_grip__collision_0000", f"{iid}__lid_top", f"{iid}__lid_grip"])     # the vial's cap ring, seal, label, barcode stay off
        j = st.GetPrimAtPath(root + "/Physics/lid_joint")
        assert [t.name for t in j.GetRelationship("physics:body0").GetTargets()] == ["base_link"] and [t.name for t in j.GetRelationship("physics:body1").GetTargets()] == ["lid"]
        assert np.allclose(list(j.GetAttribute("physics:localPos0").Get()), (0.0, -0.008, 0.2295), atol=1e-6)
        q = j.GetAttribute("physics:localRot0").Get()
        d = Gf.Rotation(Gf.Quatd(q.GetReal(), Gf.Vec3d(*q.GetImaginary()))).TransformDir(Gf.Vec3d(1, 0, 0))
        assert np.allclose(list(d), (-1.0, 0.0, 0.0), atol=1e-6) and j.GetAttribute("physics:localRot1").Get() == q
        pj = UsdPhysics.PrismaticJoint(j)
        assert pj.GetAxisAttr().Get() == "X" and pj.GetLowerLimitAttr().Get() == 0.0 and pj.GetUpperLimitAttr().Get() == pytest.approx(LH.WELL_WAY)
    else:
        j = next(p for p in prims if p.GetName() == "lid_hinge")
        cubes = [box(p) for p in prims if p.IsA(UsdGeom.Cube) and p.IsActive() and p.GetName().startswith(("top_panel__collision_", "chassis__collision_", "lid_hardware__collision_"))]
        inside = lambda q: any(np.all(np.array(q) >= a - 1e-6) and np.all(np.array(q) <= b + 1e-6) for a, b in cubes)      # noqa: E731
        s, c = math.sin(LH.SLOPE), math.cos(LH.SLOPE)
        for y in (0.055, 0.10, 0.15, 0.21):                                      # the pushed-back cover's top face (front edge top at y -0.1733, z 0.1659 when shut) and its under side
            top = 0.1659 + LH.TRAVEL * s + (y - (-0.1733 + LH.TRAVEL * c)) * s / c
            assert not inside((-0.105, y, top)) and not inside((-0.105, y, top - 0.012)) and not inside((-0.205, y, top)) and not inside((0.0, y, top))      # (the asset's left rail lies 4 mm in the cover's way, shut or open: not this repair's)
            assert inside((-0.105, y, 0.204)) and inside((0.10, y, top))             # the deck's skin over the pocket; the deck beside it
        assert inside((-0.105, 0.222, 0.185)) and inside((-0.105, 0.20, 0.17))   # the back wall behind the cover's end; the wall under the notch
        assert not inside((-0.185, 0.065, 0.167)) and got["lid_hardware gone"] == 5 and got["top_panel cuts"][0] >= 10 and got["chassis cuts"] == (4, 4)
        assert not any(p.IsActive() for p in prims if p.GetName().startswith("lid_hardware__collision_")) and -0.1733 + 0.238 * c + LH.TRAVEL * c < 0.2155
        for p in prims:
            if p.IsA(UsdGeom.Mesh) and p.IsActive() and p.GetName() in ("top_panel", "chassis"):
                m = UsdGeom.Mesh(p)
                n, cn, ix = len(m.GetPointsAttr().Get()), list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get())
                assert sum(cn) == len(ix) and max(ix) < n and min(ix) >= 0
        assert got["lid_hinge"]["was"] == "PhysicsRevoluteJoint" and j.IsA(UsdPhysics.PrismaticJoint) and not j.IsA(UsdPhysics.RevoluteJoint)
        pj = UsdPhysics.PrismaticJoint(j)
        assert pj.GetAxisAttr().Get() == "X" and pj.GetLowerLimitAttr().Get() == 0.0 and pj.GetUpperLimitAttr().Get() == pytest.approx(LH.TRAVEL)
        q = j.GetAttribute("physics:localRot0").Get()
        d = Gf.Rotation(Gf.Quatd(q.GetReal(), Gf.Vec3d(*q.GetImaginary()))).TransformDir(Gf.Vec3d(1, 0, 0))
        assert np.allclose(list(d), (0.0, math.cos(LH.SLOPE), math.sin(LH.SLOPE)), atol=1e-5)      # the way in the housing's frame
        assert j.GetAttribute("physics:localRot1").Get() == q and "PhysicsDriveAPI:linear" in j.GetAppliedSchemas() and "PhysicsDriveAPI:angular" not in j.GetAppliedSchemas()


def test_the_end_comparison_reads_a_lids_record_in_the_lids_own_unit(planner, monkeypatch):
    from matterix_tasks.chemlab_embodied import gestures as G

    from rua.host2.labtask import expand as EXP
    for k in LH.ENVS.values():
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: {"lid.angle_rad": 1.5708, "lid_angle_rad": 1.5708, "lid.angle": 1.5708, "lid_open": True, "lid.open": True, "lid.state": True})
    row = EXP.HAND_PARTS[("hach_dr6000", "lid.set_angle")]
    monkeypatch.setattr(G, "runtime_state", lambda world, iid: {row["state"]: 1.5708})
    assert EXP.recorded_joint(None, "hach_dr6000", "lid_hinge")[0] == pytest.approx(1.5708)                        # off: the angle, as before
    assert EXP.recorded_joint(None, "hach_dr6000", "lid_hinge", "hach_dr6000")[0] == pytest.approx(LH.TRAVEL, abs=1e-4)   # the simulator's word: the slide's metres
    assert EXP.recorded_joint(None, "hach_dr6000", "lid_hinge", "")[0] == pytest.approx(1.5708)                    # its word "none" wins over this process's switches
    monkeypatch.setenv("HOST2_DR6000_LID", "1")
    assert EXP.recorded_joint(None, "hach_dr6000", "lid_hinge")[0] == pytest.approx(LH.TRAVEL, abs=1e-4)


def test_the_ftir_lid_weighs_what_a_shell_weighs(monkeypatch):
    import copy
    import importlib.util
    import sys
    import types
    d = BUILD + "/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied/"
    if not os.path.exists(d + "phys1214_gravity.py"):
        pytest.skip("default build not on this machine")
    pkg = sys.modules.get("matterix_tasks.chemlab_embodied") or types.ModuleType("matterix_tasks.chemlab_embodied")
    monkeypatch.setitem(sys.modules, "matterix_tasks", sys.modules.get("matterix_tasks") or types.ModuleType("matterix_tasks"))
    monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied", pkg)
    mods = {}
    for name in ("phys1214_gravity", "phys1214_partmass"):                      # the build's own table modules, as the simulator has them
        spec = importlib.util.spec_from_file_location(name + "_of_the_build", d + name + ".py")
        mods[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[name])
        monkeypatch.setitem(sys.modules, "matterix_tasks.chemlab_embodied." + name, mods[name])
        monkeypatch.setattr(pkg, name, mods[name], raising=False)
    for k in LH.ENVS.values():
        monkeypatch.delenv(k, raising=False)
    row = mods["phys1214_gravity"].table()["instrument.jasco_ftir4700"]["joints"]["joint_sample_lid"]
    part = mods["phys1214_partmass"].table()["instrument.jasco_ftir4700"]["links"]["/Geometry/base_link/joint_sample_lid_link"]
    was, wasp = copy.deepcopy(row), copy.deepcopy(part)
    assert LH.weigh() == {} and row == was and part == wasp                      # off: the build's rows as they are
    monkeypatch.setenv("HOST2_FTIR_LID", "1")
    new = LH.weigh()["jasco_ftir4700"]["joint_sample_lid"]
    k = 0.6 / wasp["mass_kg"]
    assert part["mass_kg"] == 0.6 and part["com"] == wasp["com"] and part["inertia_diag"] == pytest.approx([v * k for v in wasp["inertia_diag"]], rel=1e-4)
    assert new["mass_kg"] == 0.6 and new["load"] == pytest.approx(was["load"] * k, abs=1e-4) and row["mass_kg"] == 0.6
    assert new["friction"] / new["load"] == pytest.approx(was["friction"] / was["load"], abs=1e-4) == pytest.approx(1.25, abs=1e-3)      # the build's own rule
    assert row["dynamic"] == row["friction"] and row["damping"] == pytest.approx(was["damping"] * k, abs=1e-4) and row["joint_inertia"] == pytest.approx(was["joint_inertia"] * k, abs=1e-5)
    assert 5.5 < new["hand_at_edge_N"] < 6.5 and row["host2_lid_holds"]["friction"] == was["friction"] and row["element"] == "friction"
    assert LH.weigh()["jasco_ftir4700"]["joint_sample_lid"] == new               # a second call changes nothing


def _g(grip_c, grip_h, proud):
    ax = [np.array(v, float) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    return {"leaf": {"c": np.zeros(3), "ax": ax, "h": [0.116, 0.179, 0.009]}, "grip": {"c": np.array(grip_c, float), "ax": ax, "h": list(grip_h)}, "out": np.array([0.0, 0.0, 1.0]), "proud": proud, "gap": None}


def test_a_grip_that_hangs_before_the_leaf_is_said_so(monkeypatch):
    from rua.skills import _facts as F
    monkeypatch.setattr(F, "at", lambda sess, p: [round(float(v), 3) for v in p])
    monkeypatch.setattr(F, "way", lambda sess, d, k=2: [round(float(v), k) + 0.0 for v in d])
    band, inlay, knob = _g((0, -0.1815, -0.030), (0.1135, 0.0105, 0.01675), -0.02), _g((0, -0.07, 0.002), (0.029, 0.009, 0.007), 0.0), _g((0, 0, 0.019), (0.008, 0.008, 0.010), 0.020)
    monkeypatch.delenv("HOST2_HANG_FACT", raising=False)
    old = "flush with the leaf's outer face (or set into it)"
    assert old in F.grip_line(None, band) and old in F.grip_line(None, inlay) and "standing 20 mm out of the leaf" in F.grip_line(None, knob)       # off: the words as they were
    monkeypatch.setenv("HOST2_HANG_FACT", "1")
    t = F.grip_line(None, band)
    assert old not in t and "not on the leaf's outer face: it reaches 38 mm behind the leaf's inner face and 13 mm past the leaf's edge toward [0.0, -1.0, 0.0]" in t
    assert old in F.grip_line(None, inlay) and "standing 20 mm out of the leaf" in F.grip_line(None, knob) and F.hang_text(None, inlay) == ""         # a grip in the leaf, a knob on it: unchanged
    for w in ("should", "must", "try", "use ", "better"):                        # what is there, no advice
        assert w not in t


def test_the_description_follows(planner, monkeypatch):
    from matterix_tasks.chemlab_embodied import gestures as G
    for iid in LH.REPAIRS:
        joints, links = G._urdf(iid)
        if links is None:
            pytest.skip("no asset description on this machine")
    import copy
    keep = {iid: copy.deepcopy(G._urdf(iid)) for iid in LH.REPAIRS}
    try:
        assert LH.describe("jasco_ftir4700") and LH.describe("hach_dr6000")
        _j, links = G._urdf("jasco_ftir4700")
        assert links["lid_handle"] == [((0.0, -0.359, -0.04425), (0.0, 0.0, 0.0), (0.227, 0.021, 0.0335))]
        assert len(links["sample_chamber"]) > len(keep["jasco_ftir4700"][1]["sample_chamber"])
        hb = G.handle_box("jasco_ftir4700", "joint_sample_lid")
        assert hb["link"] == "lid_handle" and tuple(hb["size"]) == (0.227, 0.021, 0.0335)          # the hand's hold of the lid: the band
        _j, dl = G._urdf("hach_dr6000")
        assert dl["lid_hardware"] == [] and len(dl["top_panel"]) > len(keep["hach_dr6000"][1]["top_panel"]) and len(dl["chassis"]) > len(keep["hach_dr6000"][1]["chassis"])
        ji = G.joint_info("hach_dr6000", "lid_hinge")
        assert ji["type"] == "prismatic" and ji["upper"] == pytest.approx(LH.TRAVEL) and ji["lower"] == 0.0
        f0, f1 = G.link_frames("hach_dr6000", {"lid_hinge": 0.0})["lid_hinge_link"], G.link_frames("hach_dr6000", {"lid_hinge": LH.TRAVEL})["lid_hinge_link"]
        assert np.allclose(np.array(f1[0]) - np.array(f0[0]), LH.TRAVEL * np.array([0.0, math.cos(LH.SLOPE), math.sin(LH.SLOPE)]), atol=1e-6)
        assert np.allclose(f1[1], f0[1])                                         # it slides, it does not turn
        assert LH.describe("microtrac_turbiscanlab")
        j, links = G._urdf("microtrac_turbiscanlab")
        assert j["lid"]["parent"] == "housing" and links["lid"] == [] and links["cap_seal"] == [] and len(links["lid_top"]) == 1
        ji = G.joint_info("microtrac_turbiscanlab", "lid_joint")
        assert ji["type"] == "prismatic" and ji["upper"] == pytest.approx(LH.WELL_WAY)
        up = {"sample_cell_joint": 0.105}                                        # the vial lift does not carry the cover any more
        f0, f1 = G.link_frames("microtrac_turbiscanlab", up)["lid"], G.link_frames("microtrac_turbiscanlab", dict(up, lid_joint=LH.WELL_WAY))["lid"]
        assert np.allclose(f0[0], (0.0, -0.008, 0.2295), atol=1e-6) and np.allclose(np.array(f1[0]) - np.array(f0[0]), (-LH.WELL_WAY, 0.0, 0.0), atol=1e-6)
        hb = G.handle_box("microtrac_turbiscanlab", "lid_joint")
        assert hb["link"] == "lid_grip" and sorted(hb["size"]) == [0.016, 0.016, 0.02]
    finally:
        for iid, (joints, links) in keep.items():                                # the description is one object per process: as it was for the other tests
            j, l = G._urdf(iid)
            j.clear(); j.update(joints); l.clear(); l.update(links)
