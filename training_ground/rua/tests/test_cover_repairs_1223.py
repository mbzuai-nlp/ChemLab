"""12-23: the DMA-80's dust cover as the real one lies, the Parr's heater goes down with the cylinder, the Autosorb's shield turns outward (HOST2_COVER_REPAIR, rua/host2/cover_repairs.py)."""
from rua import where as WH
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rua.host2 import cover_repairs as C

DATA = WH.SNAPSHOT / "matterix_root/source/matterix_assets/data/chemsim_articulated"
FILES = {C.DMA: "milestone_dma80/model/model.usda", C.PARR: "_asset1/parr_4591/model_a1/model.usda", C.AUTO: "antonpaar_autosorb6100/model/model.usda"}


def _turn(a):
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def _points(rows, n=(21, 3, 7)):
    g = np.stack(np.meshgrid(*[np.linspace(-.5, .5, k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    return np.concatenate([(g * np.array(s)) @ _turn(a).T + np.array(c) for c, a, s in rows])


def _deepest(P, rows):
    return max(float((np.array(s) / 2 - np.abs((P - np.array(c)) @ _turn(a))).min(1).max()) for c, a, s in rows)


def _asset_hood():
    """The hood's boxes as the asset has them: front, the curve in small steps, top (cut down to what matters here)."""
    cy, cz, r = -0.355, -0.051, 0.055
    rows = [((0, -0.41, -0.1715), 0.0, (0.792, 0.004, 0.021)), ((-0.169, -0.41, -0.106), 0.0, (0.454, 0.004, 0.11)), ((0.384, -0.41, -0.106), 0.0, (0.024, 0.004, 0.11))]
    for k in range(24):
        a = (k + 0.5) * math.pi / 48
        rows.append(((0, cy - r * math.cos(a), cz + r * math.sin(a)), -a, (0.792, 0.004, 0.0036)))
    return rows + [((0, -0.1785, 0.001), 0.0, (0.792, 0.357, 0.006))]


def test_off_as_shipped(monkeypatch):
    monkeypatch.delenv(C.ENV, raising=False)
    assert not C.on() and not C.on(C.DMA)
    monkeypatch.setenv(C.ENV, "1")
    assert C.on() and C.on(C.DMA) and C.on(C.PARR)
    monkeypatch.setenv(C.ENV, "parr_4591")
    assert C.on() and C.on(C.PARR) and not C.on(C.DMA)


def test_the_sheet_lies_on_the_hood_and_opens_free_of_it():
    H = C.hood(_asset_hood())
    P = _points(C.sheet())
    for v in (0.0, 0.02, 0.05, 0.1, 0.3):
        Q = P @ _turn(-v).T + np.array(C.HINGE)
        assert _deepest(Q, H) < 1e-4, v
    Q = P + np.array(C.HINGE)
    # shut: over the opening's edges by the photograph's measures, half a millimetre from the hood's face
    assert Q[:, 0].min() == pytest.approx(C.OPEN_X[0] - 0.006) and Q[:, 0].max() == pytest.approx(C.OPEN_X[1] + 0.010) and Q[:, 2].min() == pytest.approx(C.SILL_Z - 0.013)
    front = Q[Q[:, 2] < -0.06]
    assert front[:, 1].max() == pytest.approx(-0.4125) and front[:, 1].min() == pytest.approx(-0.4165)


def test_the_opening_goes_over_the_curve_to_the_hinge():
    H = C.hood(_asset_hood())
    g = np.stack(np.meshgrid(np.linspace(C.OPEN_X[0] + .002, C.OPEN_X[1] - .002, 15), np.linspace(-0.42, C.HINGE[1] - .001, 25), np.linspace(C.SILL_Z + .002, 0.02, 30), indexing="ij"), -1).reshape(-1, 3)
    assert _deepest(g, H) <= 0.0                                          # nothing of the hood in the opening
    c, s = math.cos(math.pi * 10.5 / 48), math.sin(math.pi * 10.5 / 48)
    behind = np.array([[0.2, C.HINGE[1] + 0.01, 0.001], [0.0, -0.355 - 0.055 * c, -0.051 + 0.055 * s], [0.385, -0.41, -0.1]])      # the top behind the hinge, the curve and the front beside it
    assert all(_deepest(p[None], H) > 0 for p in behind)                  # and the rest of it stands


def test_a_push_up_at_the_curve_opens_it():
    # the hinge lies behind the front face by more than the sheet's lean: a drag up the front face turns the cover (in the asset it was 8 mm: nothing to pull at)
    assert C.HINGE[1] - (-0.4165) > 0.075
    kg, mid, J = C.mass_of(C.sheet())
    assert 0.3 < kg < 0.45 and mid[1] < 0 and np.all(np.linalg.eigvalsh(J) > 0)


def _fake_build(monkeypatch, joints, links):
    G = types.ModuleType("matterix_tasks.chemlab_embodied.gestures")
    G._urdf = lambda iid: (joints, links)
    pk, ce = types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    pk.chemlab_embodied, ce.gestures = ce, G
    for n, m in (("matterix_tasks", pk), ("matterix_tasks.chemlab_embodied", ce), ("matterix_tasks.chemlab_embodied.gestures", G)):
        monkeypatch.setitem(sys.modules, n, m)


def test_the_heater_goes_with_the_cylinder_in_the_description_once(monkeypatch):
    joints = {"vessel": {"parent": "base_link", "origin": ((0.0, -0.085, 0.272), (0.0, 0.0, 0.0))}, "heater": {"parent": "base_link", "origin": ((0.0, -0.085, 0.258), (0.0, 0.0, 0.0))},
              "heater_element": {"parent": "base_link", "origin": ((0.0, -0.085, 0.262), (0.0, 0.0, 0.0))}, "heater_support": {"parent": "base_link", "origin": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))}}
    _fake_build(monkeypatch, joints, {"heater": []})
    for _ in range(2):
        assert C.describe(C.PARR)
        assert joints["heater"]["parent"] == "vessel" and joints["heater"]["origin"][0] == pytest.approx((0.0, 0.0, -0.014))
        assert joints["heater_support"]["origin"][0] == pytest.approx((0.0, 0.085, -0.272))


def _stage(iid):
    Usd = pytest.importorskip("pxr.Usd")
    if not (DATA / FILES[iid]).is_file():
        pytest.skip("the asset is not on this machine")
    s = Usd.Stage.Open(str(DATA / FILES[iid]))
    s.SetEditTarget(s.GetSessionLayer())                                  # nothing is ever saved
    return s


def test_the_dma80_on_the_stage_is_what_the_numbers_say():
    s = _stage(C.DMA)
    C.repair_dma(s, "/milestone_dma80")
    main = s.GetPrimAtPath("/milestone_dma80/Geometry/base_link/main_cover")
    dust = s.GetPrimAtPath(f"{main.GetPath()}/dust_cover")
    got = [C._row_of(p) for p in C._cubes(s, dust, "dust_cover") if p.IsActive()]
    assert len(got) == len(C.sheet())
    for (c, a, z), (c1, a1, z1) in zip(got, C.sheet()):
        assert c == pytest.approx(c1, abs=1e-6) and a == pytest.approx(a1, abs=1e-6) and z == pytest.approx(z1, abs=1e-6)
    assert not [p for n in ("window_rim_0", "window_rim_1") for p in C._cubes(s, main, n)] and not C._cubes(s, dust, "dust_handle")
    H = [C._row_of(p) for p in C._cubes(s, main, "main_cover")] + [C._row_of(p) for p in C._cubes(s, main, "window_lower_lip")]
    assert _deepest(_points(C.sheet()) + np.array(C.HINGE), H) < 1e-4
    # a finger's room under the cover's edge: nothing of the base in front of the hood's face from 34 mm below that edge up to it
    base = main.GetParent()
    front = [(n, C._row_of(p)) for n in C.PROUD for p in C._cubes(s, base, n)]
    assert front and all(c[1] - z[1] / 2 >= -0.205 - 1e-6 or c[2] + z[2] / 2 <= 0.088 + 1e-6 for _n, (c, _a, z) in front)
    assert min(c[1] - z[1] / 2 for _n, (c, _a, z) in front) == pytest.approx(-0.210)      # below that it stands as it stood
    assert tuple(s.GetPrimAtPath("/milestone_dma80/Physics/dust_cover_joint").GetAttribute("physics:localPos0").Get()) == pytest.approx(C.HINGE, abs=1e-6)


def test_the_parrs_heater_hangs_on_the_cylinder_where_it_stood():
    from pxr import Usd, UsdGeom, UsdPhysics
    s = _stage(C.PARR)

    def boxes():
        bc, out = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"]), {}
        for p in Usd.PrimRange(s.GetPrimAtPath("/parr_4591")):
            if p.GetName().split("__collision_")[0] in C.RIDES and "__collision_" in p.GetName():
                b = bc.ComputeWorldBound(p).ComputeAlignedRange()
                out[p.GetName()] = (str(p.GetParent().GetParent().GetName()), list(b.GetMin()) + list(b.GetMax()), p.HasAPI(UsdPhysics.CollisionAPI))
        return out
    was = boxes()
    C.repair_parr(s, "/parr_4591")
    now = boxes()
    assert len(was) == 123 and set(now) == set(was)
    for n, (body, at, solid) in now.items():
        assert was[n][0] == "base_link" and body == "vessel" and solid and at == pytest.approx(was[n][1], abs=1e-5)


def test_the_autosorbs_shield_tilts_up_about_its_top_edge():
    """the shield hangs from the two brackets by its top front edge; its lower edge goes to the front and up."""
    from pxr import Gf, UsdGeom, UsdPhysics
    s = _stage(C.AUTO)
    got = C.repair_autosorb(s, "/antonpaar_autosorb6100")
    j = UsdPhysics.RevoluteJoint(s.GetPrimAtPath("/antonpaar_autosorb6100/Physics/guard_joint"))
    axis = Gf.Quatf(j.GetLocalRot0Attr().Get()).Transform(Gf.Vec3f(1, 0, 0))
    assert j.GetAxisAttr().Get() == "X" and tuple(axis) == pytest.approx(C.SHIELD_AXIS, abs=1e-6)
    assert tuple(Gf.Quatf(j.GetLocalRot1Attr().Get()).Transform(Gf.Vec3f(1, 0, 0))) == pytest.approx(C.SHIELD_AXIS, abs=1e-6)
    # at +90 deg about that axis the lower edge (-z of the hinge) stands to the front (-y); the sides (+y) hang down from it
    R = Gf.Rotation(Gf.Vec3d(axis), 90.0)
    assert tuple(R.TransformDir(Gf.Vec3d(0, 0, -1))) == pytest.approx((0, -1, 0), abs=1e-6) and tuple(R.TransformDir(Gf.Vec3d(0, 1, 0))) == pytest.approx((0, 0, -1), abs=1e-6)
    guard = next(p for p in s.Traverse() if p.GetName() == "guard")
    at = UsdGeom.Xformable(guard).GetLocalTransformation().ExtractTranslation()
    assert tuple(at) == pytest.approx((-0.37, -0.32, 0.800), abs=1e-4) and tuple(j.GetLocalPos0Attr().Get()) == pytest.approx(tuple(at), abs=1e-6) and got["hinge"] == pytest.approx(list(at), abs=1e-4)
    assert [C._row_of(p)[2] for p in C._cubes(s, guard, "guard") if p.IsActive()] == [pytest.approx(r[2], abs=1e-6) for r in C.shield()]
    assert not [p for n in C.FRAME for p in C._cubes(s, guard, n) if p.IsActive()]
    # it ends above the dewar's mouth (0.425 m) and under the upper housing (0.809 m); nothing of it stands above the hinge line or before the front sheet
    assert at[2] + C.SHIELD_Z[0] > 0.425 and at[2] + C.SHIELD_Z[1] < 0.809
    lo = [min(c[i] - 0.5 * z[i] for c, _a, z in C.shield()) for i in range(3)]
    hi = [max(c[i] + 0.5 * z[i] for c, _a, z in C.shield()) for i in range(3)]
    assert hi[2] == pytest.approx(0.0, abs=1e-9) and lo[1] == pytest.approx(-0.5 * C.SHIELD_T, abs=1e-9) and lo[2] == pytest.approx(-0.365, abs=1e-9)
    ma = UsdPhysics.MassAPI(guard)
    assert ma.GetMassAttr().Get() == pytest.approx(got["kg"], abs=1e-3) and 0.5 < got["kg"] < 1.0 and min(ma.GetDiagonalInertiaAttr().Get()) > 0
    with pytest.raises(RuntimeError):                      # a second time: the joint is not the asset's any more
        C.repair_autosorb(s, "/antonpaar_autosorb6100")


def test_the_shields_holding_row_follows_the_builds_rule():
    r = C.shield_hold()
    kg, mid, _J = C.mass_of(C.shield())
    assert r["element"] == "friction" and r["unit"] == "N.m" and r["set_disable_gravity"] is False and r["link"] == "/Geometry/base_link/guard"
    assert r["load"] == pytest.approx(kg * 9.81 * abs(mid[1] * math.cos(1.5) + mid[2] * math.sin(1.5)), rel=1e-3)          # largest where it is lifted level
    assert r["friction"] == pytest.approx(C.SHIELD_HOLD * r["load"], rel=1e-4) and r["dynamic"] == r["friction"] and C.SHIELD_HOLD == 1.25
    assert r["torque_at_lower"] < 0.25 * r["load"] and 3.0 < r["hand_at_edge_N"] < 12.0 and r["joint_inertia"] > kg * mid[2] ** 2


def test_the_parrs_row_moves_the_cylinder_only_when_repaired(monkeypatch):
    from rua.host2.labtask import expand as E
    for cap, goal in (("lid.open", 0.2), ("lid.close", 0.0)):
        row = E.HAND_PARTS[(C.PARR, cap)]
        assert row["joint"] == "lid_joint" and row["repaired"]["joint"] == "vessel_joint"
        now = {**row, **row["repaired"]}
        assert now["goal"]["value"] == goal and 0.12 * now["scale"] == pytest.approx(0.2)      # the state still counts the asset's 0.12 m of lift


def test_the_driver_follows_the_simulators_word(monkeypatch):
    """12-23: the driver is another process than the simulator; it asked for the head (lid_joint) while the simulator had the repaired cylinder (vessel_joint)."""
    from rua.host2 import cover_repairs as CR
    from rua.host2.labtask import executor as EX, expand as EXP, run as LR

    monkeypatch.setenv(CR.ENV, "0")
    assert CR.on("parr_4591", "milestone_dma80,parr_4591") and not CR.on("parr_4591", "milestone_dma80") and not CR.on("parr_4591")
    monkeypatch.setenv(CR.ENV, "1")
    assert CR.on("parr_4591") and not CR.on("parr_4591", "") and not CR.on(None, "") and CR.setting() == ",".join(sorted(CR.REPAIRS))
    monkeypatch.setenv(CR.ENV, "parr_4591")
    assert CR.setting() == "parr_4591"

    class Host:
        def __init__(self, health):
            self.health = health

        def get(self, path):
            if self.health is None:
                raise RuntimeError("a stand-in")
            return self.health
    monkeypatch.setenv(CR.ENV, "0")
    for health, want in (({"ok": True, "covers": "parr_4591"}, True), ({"ok": True, "covers": ""}, False), ({"ok": True}, False), (None, False)):
        r = LR.HostRunner(Host(health), lambda s: None)
        r.start = lambda task_id, world, st: {}
        ex = EX.LabTaskExecutor(runner=r)
        ex.start_episode("t", None, None, {})
        assert EXP._cover_on("parr_4591", ex.ex.covers) is want, health
