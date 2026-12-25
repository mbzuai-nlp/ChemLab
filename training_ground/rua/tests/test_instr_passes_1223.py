"""HOST2_INSTR_PASSES (default 0): only things with joints, only downwards, never the robot, nothing at 0"""
import os
import pathlib
import sys

import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402

for d in (pathlib.Path(os.environ["RUA_LIVE"]) if os.environ.get("RUA_LIVE") else pathlib.Path(__file__).resolve().parents[2], ):
    sys.path.insert(0, str(d))
if pathlib.Path(__file__).resolve().parents[1].joinpath("rua_host2").is_dir():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "rua_host2"))
    import instr_passes as IP  # noqa: E402
else:
    from rua.host2 import instr_passes as IP  # noqa: E402


def stage():
    s = Usd.Stage.CreateInMemory()
    E = "/World/envs/env_0/"
    for n, art, val in (("Articulations_turbi/Geometry", True, None), ("Articulations_fridge", True, 32), ("Articulations_small", True, 8), ("RigidObjects_rack", False, None), ("Articulations_robot_twohand/AGV", True, 8)):
        p = s.DefinePrim(E + n, "Xform")
        UsdPhysics.RigidBodyAPI.Apply(p)
        if art:
            UsdPhysics.ArticulationRootAPI.Apply(p)
        if val:
            p.CreateAttribute(IP.POS, Sdf.ValueTypeNames.Int, False).Set(val)
    return s, E


def at(s, p):
    a = s.GetPrimAtPath(p).GetAttribute(IP.POS)
    return a.Get() if a and a.HasAuthoredValue() else None


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(IP.ENV, raising=False)
    assert not IP.on() and IP.passes() == 0
    monkeypatch.setenv(IP.ENV, "x")
    assert not IP.on()


def test_only_downwards_and_only_joints():
    s, E = stage()
    got = {}
    for n in ("Articulations_turbi", "Articulations_fridge", "Articulations_small", "RigidObjects_rack"):
        got.update(IP.lower(s, E + n, 16))
    assert got == {E + "Articulations_turbi/Geometry": (32, 16), E + "Articulations_fridge": (32, 16)}
    assert at(s, E + "Articulations_small") == 8 and at(s, E + "RigidObjects_rack") is None
    assert IP.lower(s, E + "Articulations_turbi", 16) == {}            # a second time changes nothing
    assert IP.lower(s, E + "nowhere", 16) == {}


def test_never_the_robot():
    assert IP.is_robot("/World/envs/env_.*/Articulations_robot_twohand") and IP.is_robot("/World/envs/env_0/Articulations_robot")
    assert not IP.is_robot("/World/envs/env_0/Articulations_microtrac_turbiscanlab")


def test_furniture_keeps_its_number(monkeypatch):
    E = "/World/envs/env_0/Articulations_"
    for n in ("Storage_fridge_4c", "Storage_flammables_cabinet", "Storage_gas_cabinet_flammable", "Equipment_esco_efa5uduvw"):
        assert IP.is_furniture(E + n), n
    for n in ("Equipment_microtrac_turbiscanlab", "Equipment_mt_xpr204e", "Equipment_magritek_spinsolve80", "Equipment_agilent_gc8890b", "Equipment_parr_4591"):
        assert not IP.is_furniture(E + n), n


def test_on_spawn_leaves_furniture_alone(monkeypatch):
    """the part itself, with the simulator's two look-ups replaced: the instrument is lowered, hood, fridge and robot are not"""
    import types
    s = Usd.Stage.CreateInMemory()
    E = "/World/envs/env_0/"
    names = ("Articulations_Equipment_turbi", "Articulations_Equipment_esco_efa5uduvw", "Articulations_Storage_fridge_4c", "Articulations_robot_twohand")
    for n in names:
        UsdPhysics.ArticulationRootAPI.Apply(s.DefinePrim(E + n, "Xform"))
    sim, top = types.ModuleType("isaaclab.sim"), types.ModuleType("isaaclab")
    sim.get_current_stage, sim.find_matching_prim_paths, top.sim = (lambda: s), (lambda p: [p]), sim
    monkeypatch.setitem(sys.modules, "isaaclab", top)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim)
    monkeypatch.setenv(IP.ENV, "16")
    for n in names:
        IP.RepairPart.on_spawn(E + n, None, "articulations", None)
    assert [at(s, E + n) for n in names] == [16, None, None, None]
    monkeypatch.setenv(IP.ENV, "0")
    UsdPhysics.ArticulationRootAPI.Apply(s.DefinePrim(E + "Articulations_Equipment_b", "Xform"))
    IP.RepairPart.on_spawn(E + "Articulations_Equipment_b", None, "articulations", None)
    assert at(s, E + "Articulations_Equipment_b") is None


def test_no_other_attribute():
    s, E = stage()
    before = {(str(p.GetPath()), a.GetName()): a.Get() for p in s.Traverse() for a in p.GetAttributes()}
    IP.lower(s, E + "Articulations_turbi", 16)
    after = {(str(p.GetPath()), a.GetName()): a.Get() for p in s.Traverse() for a in p.GetAttributes()}
    assert {k for k in after if after[k] != before.get(k)} == {(E + "Articulations_turbi/Geometry", IP.POS)}
