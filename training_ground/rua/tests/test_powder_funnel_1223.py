"""the weighing funnels and the powder funnel as parts (rua/host2/powder_funnel.py, HOST2_POWDER_FUNNEL, default 0).  Not for any version: nothing reads
the file but these tests."""
from rua import where as WH
import json
import math
import os
import subprocess

import pytest

from rua.host2 import powder_funnel as PF

TUBE, VIAL, VESSEL = 0.0102, 0.0126, 0.0254            # the three mouths under 30 mm a powder goes into in the ten tasks (the lab build's own numbers, checked below)
BUILD = os.path.join(str(WH.SNAPSHOT), "")


def test_off_by_default_and_read_by_nothing(monkeypatch):
    monkeypatch.delenv(PF.ENV, raising=False)
    assert not PF.on() and PF.parts() == {} and PF.author(None, "/World/x", "weighing_funnel_s") is None
    monkeypatch.setenv(PF.ENV, "1")
    assert sorted(PF.parts()) == ["powder_funnel_33", "weighing_funnel_m", "weighing_funnel_s"]
    rua = os.path.dirname(os.path.dirname(os.path.abspath(PF.__file__)))
    hit = subprocess.run(["grep", "-rlE", "powder_funnel|HOST2_POWDER_FUNNEL", rua, "--include=*.py", "--include=*.sh", "--include=*.json", "--include=*.md"],
                         capture_output=True, text=True).stdout.split()
    assert sorted(os.path.relpath(p, rua) for p in hit) == ["host2/powder_funnel.py", "tests/test_powder_funnel_1223.py"]      # no room, no list, no start script, no card


@pytest.mark.parametrize("name, length, top, neck", [("weighing_funnel_s", 43.18, 22.86, 7.62), ("weighing_funnel_m", 62.5, 35.0, 10.0), ("powder_funnel_33", 50.0, 33.0, 10.0)])
def test_the_shell_has_the_printed_sizes(name, length, top, neck):
    s = PF.shape(name)
    assert (s["length"], s["top_od"], s["neck_od"]) == pytest.approx((length / 1e3, top / 1e3, neck / 1e3))
    assert s["neck"][0] == 0.0 and s["neck"][1] == s["cone"][0] and s["cone"][1] == s["body"][0] and s["body"][1] == pytest.approx(length / 1e3)
    assert PF.r_out(name, 0.0) == pytest.approx(neck / 2e3) and PF.r_out(name, length / 1e3) == pytest.approx(top / 2e3)
    corners = [math.hypot(c[0] + sx * 0.5 * z[0] * math.cos(yaw) - sy * 0.5 * z[1] * math.sin(yaw), c[1] + sx * 0.5 * z[0] * math.sin(yaw) + sy * 0.5 * z[1] * math.cos(yaw))
               - PF.r_out(name, c[2] - 0.5 * z[2]) for c, z, yaw in PF.boxes(name) for sx in (-1, 1) for sy in (-1, 1)]
    assert max(corners) == pytest.approx(0.0, abs=1e-9)                                  # no collision piece sticks out of the shell: what passes on paper passes on the stage
    zs = [v for c, z, _ in PF.boxes(name) for v in (c[2] - 0.5 * z[2], c[2] + 0.5 * z[2])]
    assert min(zs) == pytest.approx(0.0) and max(zs) == pytest.approx(length / 1e3)
    assert 0.6 * neck / 1e3 < PF.bore_m(name) < neck / 1e3                               # the neck is open
    m = PF.mass_props(name)
    assert 0.001 < m["mass_kg"] < 0.010 and 0.4 * length / 1e3 < m["com_z_m"] < 0.75 * length / 1e3


def test_every_estimate_is_named():
    for p in PF.ALL.values():
        assert set(p["published"]) <= {"length_m", "top_od_m", "neck_od_m", "solid_ml", "liquid_ml"} and set(p["estimated"]) <= set(PF.WHY_ESTIMATED) and p["source"] in PF.__doc__


def test_what_fits_which_mouth():
    T = PF.table({"tube": TUBE, "vial": VIAL, "vessel": VESSEL})
    assert {(n, k): f["passes"] for n, r in T.items() for k, f in r.items()} == {
        ("weighing_funnel_s", "tube"): True, ("weighing_funnel_s", "vial"): True, ("weighing_funnel_s", "vessel"): True,
        ("weighing_funnel_m", "tube"): False, ("weighing_funnel_m", "vial"): True, ("weighing_funnel_m", "vessel"): True,
        ("powder_funnel_33", "tube"): False, ("powder_funnel_33", "vial"): True, ("powder_funnel_33", "vessel"): True}
    s = T["weighing_funnel_s"]
    assert s["tube"]["play_m"] == pytest.approx(0.00129) and s["vial"]["play_m"] == pytest.approx(0.00249)
    assert s["tube"]["seats"] and not s["vessel"]["seats"]                               # 22.86 mm across in a 25.4 mm mouth: it falls in unless it is held
    m = T["weighing_funnel_m"]["vial"]
    assert m["seats"] and m["in_m"] == pytest.approx(0.014 + 0.0013 / math.tan(math.radians(30))) and m["top_above_rim_m"] == pytest.approx(0.0625 - m["in_m"])
    assert m["lift_off_m"] == pytest.approx(m["in_m"] + 0.005) and 5.0 < m["lean_deg"] < 15.0
    assert T["weighing_funnel_m"]["tube"]["play_m"] == pytest.approx(0.0001)             # 10.0 in 10.2: not a fit
    assert T["powder_funnel_33"]["vessel"]["top_above_rim_m"] < 0.010                    # it nearly vanishes in the pressure vessel's mouth


def test_what_a_hand_can_hold():
    f = PF.finger()
    assert (round(f["thick_m"], 4), round(f["wide_m"], 4)) == (0.0177, 0.026)
    by = {n: {h["where"].split(",")[0]: h for h in PF.holds(n)} for n in PF.ALL}
    assert by["weighing_funnel_s"]["body"]["pad"] == "thick" and by["weighing_funnel_m"]["body"]["pad"] == "wide"       # 20 and 27 mm of straight wall
    assert by["powder_funnel_33"]["body"]["pad"] is None and by["powder_funnel_33"]["neck"]["pad"] == "wide"            # a bare cone: only its stem, which is in the mouth
    assert not by["powder_funnel_33"]["neck"]["free_when_seated"]
    assert by["powder_funnel_33"]["wall at the wide end"]["covers_opening"] == pytest.approx(0.59, abs=0.005)          # a finger in it takes over half the opening
    # a 20 mL vial (16.1 g, foot 11.4 mm) with the M funnel seated, pushed at the funnel's top: a tap tips it
    top = 0.075 + PF.fit("weighing_funnel_m", VIAL)["top_above_rim_m"]
    assert PF.tip_force_n(0.01612, 0.01138, top, PF.mass_props("weighing_funnel_m")["mass_kg"]) == pytest.approx(0.018, abs=0.002)


@pytest.mark.skipif(not os.path.isdir(BUILD), reason="the lab build is not on this machine")
def test_the_three_mouths_are_the_builds():
    with open(os.path.join(BUILD, "matterix_root/source/matterix_assets/data/chemsim_articulated/instrument_parts_index.json"), encoding="utf-8") as f:
        parts = json.load(f)["parts"]
    assert 2 * parts["instrument_part.autosorb_tube_2"]["opening"]["radius_m"] == pytest.approx(TUBE)
    assert 2 * parts["instrument_part.parr_4591_cylinder"]["opening"]["radius_m"] == pytest.approx(VESSEL)
    with open(os.path.join(BUILD, "matterix_root/source/matterix_assets/data/chemsim_labware/labware_index.json"), encoding="utf-8") as f:
        assert 2 * json.load(f)["labware.agilent_hs_vial_20ml"]["neck_radius_m"] == pytest.approx(VIAL)


@pytest.mark.parametrize("name", sorted(PF.ALL))
def test_a_body_on_a_stage(monkeypatch, name):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    monkeypatch.setenv(PF.ENV, "1")
    st = Usd.Stage.CreateInMemory()
    got = PF.author(st, "/World/" + name, name)
    root = st.GetPrimAtPath("/World/" + name)
    assert root.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(PF.mass_props(name)["mass_kg"])
    assert "not for any version" in root.GetAttribute("host2:article").Get() and PF.ALL[name]["article"] in root.GetAttribute("host2:article").Get()
    cubes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Cube)]
    assert len(cubes) == got["boxes"] == len(PF.boxes(name)) and all(p.HasAPI(UsdPhysics.CollisionAPI) for p in cubes)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide]).ComputeWorldBound(root).ComputeAlignedRange()
    P = PF.ALL[name]["published"]
    assert box.GetMin()[2] == pytest.approx(0.0, abs=1e-6) and box.GetMax()[2] == pytest.approx(P["length_m"], abs=1e-6)
    assert box.GetMax()[0] - box.GetMin()[0] == pytest.approx(P["top_od_m"], abs=1e-6)
    assert not st.GetPrimAtPath(f"/World/{name}/shell").HasAPI(UsdPhysics.CollisionAPI)
