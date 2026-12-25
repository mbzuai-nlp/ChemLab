"""HOST2_FURNACE_HOOK_REST, the cradle with two notches under the tube furnace's hook, and HOST2_FURNACE_HOOK_OVAL, its oval handle
(rua/host2/furnace_hook.py).  No simulator."""
import math

import numpy as np
import pytest

from rua.host2 import furnace_hook as FH

O, EX, EY = np.array([0.0, 0.0, 0.9]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


@pytest.fixture()
def hook(monkeypatch):
    monkeypatch.setenv(FH.ENV, "1")
    monkeypatch.setenv(FH.ENV_LINE, "1")
    monkeypatch.setenv(FH.ENV_HANDLE, "1")
    monkeypatch.delenv(FH.ENV_REST, raising=False)
    monkeypatch.delenv(FH.ENV_OVAL, raising=False)


@pytest.fixture()
def physx(monkeypatch):
    """Outside the simulator pxr has no PhysxSchema: a stand-in whose Apply(..).Create*Attr(..) do nothing."""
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


def _stage(pxr):
    from pxr import Usd, UsdGeom

    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    return st, FH.author(st, O, EX, EY)


def test_off_is_the_box_and_the_cradle_needs_the_hook(hook, monkeypatch, physx):
    assert not FH.cradle()
    st, rep = _stage(physx)
    assert [p.GetName() for p in st.GetPrimAtPath(FH.ROOT + "/rest").GetChildren()] == ["box"] and "cradle" not in rep
    monkeypatch.setenv(FH.ENV_REST, "1")
    assert FH.cradle()
    monkeypatch.setenv(FH.ENV, "0")
    assert not FH.cradle()


def test_the_hook_lies_where_it_lay(hook, monkeypatch, physx):
    _st, box = _stage(physx)
    monkeypatch.setenv(FH.ENV_REST, "1")
    _st, cr = _stage(physx)
    assert cr["home"] == box["home"] and cr["home_quat_xyzw"] == box["home_quat_xyzw"] and cr["mass_kg"] == box["mass_kg"]
    assert FH.CRADLE["floor_z_m"] == FH.REST_M[2]                      # the notches' floors at the box's top: the bar's axis at the same height


def test_two_notched_uprights_drawn_and_colliding_alike(hook, monkeypatch, physx):
    from pxr import UsdGeom, UsdPhysics

    monkeypatch.setenv(FH.ENV_REST, "1")
    st, rep = _stage(physx)
    kids = {p.GetName(): p for p in st.GetPrimAtPath(FH.ROOT + "/rest").GetChildren()}
    assert sorted(kids) == ["cheek_0_a", "cheek_0_b", "cheek_1_a", "cheek_1_b", "upright_0", "upright_1"] and rep["cradle"]["parts"] == 6
    for n, p in kids.items():
        assert p.HasAPI(UsdPhysics.CollisionAPI), n
        if n.startswith("cheek"):
            assert p.GetTypeName() == "Mesh" and UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() == "convexHull"
            pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
            assert len(pts) == 10 and len(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()) == 7      # a prism over five corners (floor, outside, top, slope, wall)
            ring = pts[:5, 1:]                                                                        # convex: its hull is itself
            turn = [float(np.cross(ring[(k + 1) % 5] - ring[k], ring[(k + 2) % 5] - ring[(k + 1) % 5])) for k in range(5)]
            assert all(v > 0 for v in turn) or all(v < 0 for v in turn), (n, turn)
    assert not st.GetPrimAtPath(FH.ROOT + "/rest/box").IsValid()


def test_the_bar_fits_the_notch_and_cannot_leave_it(hook, monkeypatch):
    monkeypatch.setenv(FH.ENV_REST, "1")
    C, L = FH.CRADLE, FH.layout()
    assert FH.BAR_M + 0.006 <= C["slot_m"] <= FH.BAR_M + 0.008         # lies flat on the floor with 3 .. 4 mm of play a side (a bar 0.5 deg off its line: 3 mm at the first upright)
    assert C["wall_m"] >= FH.BAR_M + 0.002 - 1e-9                      # upright walls higher than the lying bar: a push from the side meets a wall, not a slope
    assert C["mouth_m"] / 2 >= 0.018 + FH.BAR_M / 2 and C["mouth_m"] < C["width_m"] - 0.010   # a bar let go 18 mm beside its line still comes down between the sides
    rise, run = C["top_z_m"] - C["floor_z_m"] - C["wall_m"], (C["mouth_m"] - C["slot_m"]) / 2
    slope = math.degrees(math.atan2(rise, run))
    assert math.degrees(math.atan(FH.FRICTION[0])) + 15 < slope < 45   # it slides down the sloping sides (steel on steel 0.40: 21.8 deg)
    assert C["top_z_m"] - C["floor_z_m"] >= 0.020 - 1e-9                   # to leave sideways the bar has to be lifted 8 mm and then climb 12 mm more
    assert abs(L["axis_z"] - (C["floor_z_m"] + FH.BAR_M / 2)) <= 0.001


def test_it_cannot_slide_off_along_its_line(hook, monkeypatch):
    monkeypatch.setenv(FH.ENV_REST, "1")
    (a0, a1), (b0, b1) = FH.CRADLE["uprights_from_bend_m"]
    hd = FH.HANDLE
    assert 0.005 <= a0 - FH.BAR_M <= 0.012                             # the bent end (the bar's own section, hanging down) meets the first upright after 9 mm
    assert FH.BEND_M > FH.BAR_M / 2 + 0.0005                           # ... because it reaches below the notch's floor
    assert 0.015 <= (FH.LENGTH_M - hd["length_m"]) - b1 <= 0.025       # the handle's shoulder meets the second upright after 20 mm
    assert hd["diameter_m"] / 2 > FH.BAR_M / 2 + 0.0005 and FH.CRADLE["floor_z_m"] + FH.BAR_M / 2 - hd["diameter_m"] / 2 > 0.040   # the handle hangs free, 47 mm over the bench
    assert a1 < FH.com_from_bend() < b0                                # the centre of mass between the two uprights
    assert (FH.LENGTH_M - hd["length_m"] / 2) - b1 > 0.060             # the hand's middle on the handle is 80 mm from the upright


def test_marked_as_estimated(hook):
    assert FH.CRADLE["note"].startswith("ESTIMATED") and "uiuc_procedure" in FH.CRADLE["note"]


def test_the_oval_needs_the_handle_and_off_is_the_round_one(hook, monkeypatch, physx):
    from pxr import UsdGeom

    assert not FH.oval() and FH.handle_mass() == FH.HANDLE["mass_kg"]
    st, rep = _stage(physx)
    assert len(UsdGeom.Mesh(st.GetPrimAtPath(FH.ROOT + "/hook/handle")).GetPointsAttr().Get()) == 2 * FH.HANDLE["sides"] and "oval" not in rep["handle"]
    monkeypatch.setenv(FH.ENV_OVAL, "1")
    assert FH.oval()
    monkeypatch.setenv(FH.ENV_HANDLE, "0")
    assert not FH.oval()


def test_the_oval_is_the_round_handle_between_two_flats(hook, monkeypatch, physx):
    from pxr import UsdGeom, UsdPhysics

    monkeypatch.setenv(FH.ENV_OVAL, "1")
    ring = np.array(FH.oval_ring())
    assert np.isclose(np.ptp(ring[:, 0]), 0.028, atol=5e-4) and np.isclose(np.ptp(ring[:, 1]), 0.020, atol=1e-9)          # 28 mm wide, 20 mm between the flats
    assert np.all(np.hypot(ring[:, 0], ring[:, 1]) <= 0.014 + 1e-9)                                                    # inside the round handle's circle
    nxt = np.roll(ring, -1, axis=0) - ring
    assert np.all(np.cross(nxt, np.roll(nxt, -1, axis=0)) > 0)                                                         # convex, counter-clockwise: its hull is itself
    flat = [k for k in range(len(ring)) if abs(nxt[k][1]) < 1e-12]
    assert len(flat) == 2 and all(abs(nxt[k][0]) > 0.019 for k in flat)                                                # two flats 19.6 mm wide, normal to the bend's direction (z)
    area = 0.5 * abs(float(np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])))
    assert abs((area - 36e-6) * 0.120 * 720 - FH.OVAL["mass_kg"]) < 0.001                                              # beech: 41 g
    st, rep = _stage(physx)
    m = st.GetPrimAtPath(FH.ROOT + "/hook/handle")
    pts = np.array(UsdGeom.Mesh(m).GetPointsAttr().Get())
    assert len(pts) == 2 * len(ring) and UsdPhysics.MeshCollisionAPI(m).GetApproximationAttr().Get() == "convexHull"   # drawn and colliding alike
    assert np.isclose(pts[:, 0].min(), 0.550) and np.isclose(pts[:, 0].max(), 0.670) and np.isclose(np.ptp(pts[:, 2]), 0.020, atol=1e-6)
    assert np.isclose(rep["mass_kg"], FH.MASS_KG + 0.041) and rep["handle"]["oval"]["note"].startswith("ESTIMATED")
    assert abs(rep["com_from_bend_m"] - 0.3876) < 0.0005                                                               # 10 mm nearer the bent end than with the round handle (0.3975)


def test_the_fact_names_the_oval(hook, monkeypatch, physx):
    monkeypatch.setenv(FH.ENV_OVAL, "1")
    _st, rep = _stage(physx)
    monkeypatch.setitem(FH.STATE, "report", rep)
    bend = np.array(rep["home"])
    monkeypatch.setattr(FH, "pose", lambda: (bend, bend - np.array([0.67, 0.0, 0.0]), bend - np.array([0.0, 0.0, 0.014])))
    line = FH.facts(lambda p: [round(float(c), 3) for c in p])[0]
    assert "an oval wooden handle 28 mm wide and 20 mm thick (two flat sides" in line and "194 g in all" in line and "round" not in line
