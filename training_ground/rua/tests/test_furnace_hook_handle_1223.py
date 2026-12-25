"""HOST2_FURNACE_HOOK_HANDLE, the handle on the tube furnace's hook (rua/host2/furnace_hook.py).  No simulator."""
import math

import numpy as np
import pytest

from rua.host2 import furnace_hook as FH


@pytest.fixture()
def handle(monkeypatch):
    monkeypatch.setenv(FH.ENV, "1")
    monkeypatch.setenv(FH.ENV_LINE, "1")
    monkeypatch.setenv(FH.ENV_HANDLE, "1")


@pytest.fixture()
def physx(monkeypatch):
    """Outside the simulator pxr has no PhysxSchema: a stand-in whose Apply(..).Create*Attr(..) do nothing (the PhysX-only settings are not what these tests read)."""
    pxr = pytest.importorskip("pxr")
    if not hasattr(pxr, "PhysxSchema"):
        class _Api:
            def __getattr__(self, name):
                return lambda *a, **k: None

        class _Schema:
            def __getattr__(self, name):
                return type(name, (), {"Apply": staticmethod(lambda prim: _Api())})
        monkeypatch.setattr(pxr, "PhysxSchema", _Schema(), raising=False)
    return pxr


def test_off_is_the_plain_bar_and_it_needs_the_hook(monkeypatch):
    monkeypatch.setenv(FH.ENV_LINE, "1")
    monkeypatch.setenv(FH.ENV, "1")
    monkeypatch.delenv(FH.ENV_HANDLE, raising=False)
    plain = FH.layout()
    assert not FH.handle() and FH.com_from_bend() == FH.COM_FROM_BEND_M
    monkeypatch.setenv(FH.ENV_HANDLE, "1")
    monkeypatch.setenv(FH.ENV, "0")
    assert not FH.handle() and FH.layout() == plain                                  # the handle's switch alone does nothing
    monkeypatch.setenv(FH.ENV, "1")
    L = FH.layout()                                                                  # the same bar, 40 mm nearer the bench's front (the jack behind it), the rest under the new centre of mass
    assert FH.handle() and L["bend"][0] == plain["bend"][0] and L["plain"][0] == plain["plain"][0] and L["axis_z"] == plain["axis_z"]
    assert L["bend"][1] == pytest.approx(plain["bend"][1] - 0.040) and L["plain"][1] == pytest.approx(plain["plain"][1] - 0.040)
    assert L["rest"][0] == pytest.approx(plain["rest"][0] - 0.0995, abs=0.001) and L["rest"][1] == pytest.approx(plain["rest"][1] - 0.040)
    monkeypatch.setenv(FH.ENV_LINE, "0")
    assert FH.layout()["bend"][1] == FH.LINE_Y_M                                     # the front line (HOOK_LINE 0) is not moved


def test_a_hand_sized_handle_inside_the_670_mm_marked_as_estimated(handle):
    H = FH.HANDLE
    assert 0.110 <= H["length_m"] <= 0.130 and 0.025 <= H["diameter_m"] <= 0.032
    assert "ESTIMATED" in H["note"] and "no handle size" in H["note"] and H["material"]
    vol = (math.pi * (H["diameter_m"] / 2) ** 2 - FH.BAR_M ** 2) * H["length_m"]
    assert H["mass_kg"] == pytest.approx(720.0 * vol, abs=0.002)                      # beech sleeve round the 6 mm bar
    r, n = FH.handle_radius(), H["sides"]
    assert n / 2 * math.sin(2 * math.pi / n) * r * r == pytest.approx(math.pi * (H["diameter_m"] / 2) ** 2)      # the prism has the circle's area
    assert r * math.cos(math.pi / n) < H["diameter_m"] / 2 < r


def test_the_rest_carries_the_hook_with_its_handle(handle):
    L = FH.layout()
    com = FH.com_from_bend()
    assert com == pytest.approx((0.153 * 0.328 + 0.050 * 0.610) / 0.203, abs=1e-6) and 0.39 < com < 0.40
    lo, hi = L["rest"][0] - FH.REST_M[0] / 2, L["rest"][0] + FH.REST_M[0] / 2
    com_x = L["bend"][0] - com
    assert com_x - lo == pytest.approx(FH.COM_INSIDE_REST_HANDLE_M) and hi - com_x > 0.09                 # the centre of mass 50 mm inside the rest, on the handle's side
    h_hi = L["plain"][0] + FH.HANDLE["length_m"]                                      # the handle's inner end
    assert lo - h_hi > 0.09                                                           # 0.1 m of bare bar between the rest and the handle: the handle hangs free
    assert L["axis_z"] - FH.handle_radius() > 0.04                                    # ... 46 mm over the bench: fingers go under it
    assert abs(L["bend"][0] - L["plain"][0] - FH.LENGTH_M) < 1e-9                     # the handle is inside the 670 mm


def test_drawn_and_colliding_alike_each_part_with_its_mass(handle, physx):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    rep = FH.author(stage, np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), parked=True)
    hp = stage.GetPrimAtPath(FH.ROOT + "/hook/handle")
    assert hp.IsValid() and hp.IsA(UsdGeom.Mesh) and hp.HasAPI(UsdPhysics.CollisionAPI)                   # one prim: what is seen is what collides
    assert UsdPhysics.MeshCollisionAPI(hp).GetApproximationAttr().Get() == "convexHull"
    pts = np.array(UsdGeom.Mesh(hp).GetPointsAttr().Get())
    assert len(pts) == 2 * FH.HANDLE["sides"] and pts[:, 0].min() == pytest.approx(0.550) and pts[:, 0].max() == pytest.approx(0.670)
    assert np.hypot(pts[:, 1], pts[:, 2]).max() == pytest.approx(FH.handle_radius(), abs=1e-6)
    counts, idx = list(UsdGeom.Mesh(hp).GetFaceVertexCountsAttr().Get()), list(UsdGeom.Mesh(hp).GetFaceVertexIndicesAttr().Get())
    assert sum(counts) == len(idx) and counts.count(4) == FH.HANDLE["sides"] and max(idx) == len(pts) - 1
    m = {p: UsdPhysics.MassAPI(stage.GetPrimAtPath(f"{FH.ROOT}/hook/{p}")).GetMassAttr().Get() for p in ("rod", "hook", "handle")}
    assert m["handle"] == pytest.approx(0.050) and m["rod"] + m["hook"] == pytest.approx(0.153)
    assert UsdPhysics.MassAPI(stage.GetPrimAtPath(FH.ROOT + "/hook")).GetMassAttr().Get() == pytest.approx(0.203)
    assert rep["mass_kg"] == pytest.approx(0.203) and rep["bar_mass_kg"] == pytest.approx(0.153) and rep["handle"]["from_bend_m"] == [pytest.approx(0.55), pytest.approx(0.67)]
    assert "ESTIMATED" in rep["handle"]["note"] and rep["com_from_bend_m"] == pytest.approx(0.3975, abs=0.001)


def test_without_the_switch_the_stage_is_the_old_one(monkeypatch, physx):
    from pxr import Usd, UsdPhysics

    monkeypatch.setenv(FH.ENV, "1")
    monkeypatch.setenv(FH.ENV_LINE, "1")
    monkeypatch.delenv(FH.ENV_HANDLE, raising=False)
    stage = Usd.Stage.CreateInMemory()
    rep = FH.author(stage, np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), parked=True)
    assert not stage.GetPrimAtPath(FH.ROOT + "/hook/handle").IsValid() and not stage.GetPrimAtPath(FH.ROOT + "/wood").IsValid()
    assert "handle" not in rep and rep["mass_kg"] == pytest.approx(0.153)
    assert not stage.GetPrimAtPath(FH.ROOT + "/hook/rod").HasAPI(UsdPhysics.MassAPI)                      # the bar's parts as on 12-22: no masses of their own


def test_the_fact_names_the_handle_and_where_it_is(handle, monkeypatch):
    rep = {"length_m": 0.67, "bar_m": 0.006, "bend_m": 0.014, "mass_kg": 0.203, "handle": {"length_m": 0.12, "diameter_m": 0.028}}
    monkeypatch.setitem(FH.STATE, "report", rep)
    monkeypatch.setattr(FH, "pose", lambda: (np.array([1.0, 0.0, 1.0]), np.array([0.33, 0.0, 1.0]), None))
    (s,) = FH.facts(lambda p: "[%.2f, %.2f, %.2f]" % tuple(p), FH.IID)
    assert "round wooden handle 28 mm thick" in s and "last 120 mm" in s and "203 g in all" in s and "the handle's middle at [0.39, 0.00, 1.00]" in s and "it lies level" in s
    assert not any(w in s for w in ("grip it", "should", "take it"))                 # a fact, no recipe
    monkeypatch.setitem(FH.STATE, "report", {k: v for k, v in rep.items() if k != "handle"})
    (s,) = FH.facts(lambda p: "p", FH.IID)
    assert "handle" not in s and "203 g, 14 mm of one end bent square" in s            # without a handle: the 12-22 sentence
