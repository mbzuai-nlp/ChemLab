"""HOST2_SPATULA_PASSES (host2/spatula_passes.py): a free spatula is solved with more passes, set at its spawn.  No simulator."""
import re
from pathlib import Path

import pytest

from rua.host2 import spatula_passes as SP
from rua.tests import needs

ROOT = Path(__file__).resolve().parents[1]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(SP.ENV, raising=False)
    assert not SP.on() and SP.passes() == 0
    for v, n in (("64", 64), ("0", 0), ("x", 0), ("900", 255)):
        monkeypatch.setenv(SP.ENV, v)
        assert SP.passes() == n and SP.on() == (n > 0)


@pytest.mark.parametrize("name,yes", [("tool_longspatula_characterization", True), ("RigidObjects_Labware_tool_microspatula_bench", True), ("tool_spoon_fume_hood", True), ("tool_spoonrest_fume_hood", False),
                                      ("holder_tool_longspatula_characterization", False), ("tool_tongs_furnace", False), ("bet_ref_alumina", False)])
def test_which_things(name, yes):
    assert SP.is_one(name) is yes


def test_the_number_on_the_stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    try:
        from pxr import PhysxSchema
    except ImportError:
        pytest.skip("no PhysxSchema here")
    st = Usd.Stage.CreateInMemory()
    for n, fixed in (("tool_spatula_a", False), ("tool_spatula_fixed", True), ("tool_spatula_none", None)):
        p = UsdGeom.Xform.Define(st, f"/w/{n}").GetPrim()
        if fixed is not None:
            UsdPhysics.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr().Set(fixed)
    a = PhysxSchema.PhysxRigidBodyAPI.Apply(st.GetPrimAtPath("/w/tool_spatula_a"))
    a.CreateSolverPositionIterationCountAttr().Set(16)
    assert SP.set_on(st, "/w/tool_spatula_a", 64) == (16, 64)
    assert SP.set_on(st, "/w/tool_spatula_a", 32) == (64, 64)              # never fewer than it has
    assert SP.set_on(st, "/w/tool_spatula_fixed", 64) is None and SP.set_on(st, "/w/tool_spatula_none", 64) is None


def test_it_is_in_the_start_script_and_the_part_list():
    up = (ROOT / "rl_lab" / "host_up.sh").read_text()
    assert re.search(r"HOST2_SPATULA_PASSES=\$\{HOST2_SPATULA_PASSES:-[\w:,]+\}", up)
    assert needs.noted("HOST2_SPATULA_PASSES")
    assert "_SPP.PassesPart" in (ROOT / "host2" / "scene.py").read_text()


def test_a_kind_alone(monkeypatch):
    """longspatula:64: the short and the micro spatula and the spoons keep the build's own number"""
    asked = []
    monkeypatch.setattr(SP, "set_on", lambda stage, root, n: asked.append((root.rsplit("/", 1)[-1], n)) or None)
    import sys
    import types
    sim = types.SimpleNamespace(get_current_stage=lambda: None, find_matching_prim_paths=lambda p: [p])
    monkeypatch.setitem(sys.modules, "isaaclab", types.SimpleNamespace(sim=sim))
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim)
    names = ["RigidObjects_Labware_tool_longspatula_characterization", "RigidObjects_Labware_tool_spatula_bench", "tool_microspatula_bench", "tool_spoon_fume_hood", "bet_ref_alumina", "tool_spatula"]
    for v, want in (("longspatula:64", [(names[0], 64)]), ("64", [(n, 64) for n in names if "alumina" not in n]), ("0", []), ("spatula:32,longspatula:64", [(names[0], 64), (names[1], 32), (names[5], 32)]),
                    ("x:y", []), ("16,longspatula:64", [(names[0], 64), (names[1], 16), (names[2], 16), (names[3], 16), (names[5], 16)])):
        monkeypatch.setenv(SP.ENV, v)
        asked.clear()
        for n in names:
            SP.PassesPart.on_spawn("/World/envs/env_0/" + n, None, "objects", ())
        assert asked == want, v
        assert SP.on() == bool(want)
