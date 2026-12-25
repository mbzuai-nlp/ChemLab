"""HOST2_REG_GAUGE, default 0: the regulator's two gauges without a simulator: the knob's line, what is read, where the needles point, the override layer."""
from rua import where as WH
import math
import pathlib
import sys
import types

import numpy as np
import pytest

from rua.host2 import reg_gauge as RG

NS = types.SimpleNamespace
BUILD = pathlib.Path(str(WH.SNAPSHOT.parent))


def _usd():
    return next(iter(BUILD.glob("*/matterix_root/source/matterix_tasks/matterix_tasks/chemlab_embodied/assets/gas_cylinder_valve_head.usda")), None)


def _build(monkeypatch, joints, usd="/nowhere.usda"):
    """The build's valve head module as far as reg_gauge reads it; joints: {(cid, part): rad}."""
    C = types.ModuleType("matterix_tasks.chemlab_embodied.cyl_valve_head")
    C.USD, C.art_name, C.joint_value = str(usd), (lambda c: "valvehead_" + c), (lambda inner, c, part: joints.get((c, part)))
    P, E = types.ModuleType("matterix_tasks"), types.ModuleType("matterix_tasks.chemlab_embodied")
    E.cyl_valve_head, P.chemlab_embodied = C, E
    for m in (P, E, C):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    return C


# ------------------------------------------------------------------------------------------------ the switch
def test_off_unless_asked(monkeypatch):
    monkeypatch.delenv(RG.ENV, raising=False)
    assert not RG.on() and RG.fact_line(NS(), "cyl_a") is None and RG.after_words(NS(), "cyl_a") == ""
    monkeypatch.setenv(RG.ENV, "0")
    assert not RG.on()
    monkeypatch.setenv(RG.ENV, "1")
    assert RG.on()


# ------------------------------------------------------------------------------------------------ the knob's line and the needle, at five points
@pytest.mark.parametrize("knob,bar,needle", [(0.0, 0.0, 0.0), (180.0, 1.0, 270.0 / 19), (360.0, 2.0, 2 * 270.0 / 19), (900.0, 5.0, 5 * 270.0 / 19), (1800.0, 10.0, 10 * 270.0 / 19)])
def test_the_outlet_needle_follows_the_knob(knob, bar, needle):
    st = RG.readings(knob, 180.0, 200.0)
    assert st["outlet_bar"] == pytest.approx(bar) and st["outlet_reads"] == pytest.approx(bar) and st["outlet_needle_deg"] == pytest.approx(needle, abs=0.01)
    # the needle's tip, turned as the pictures' pose turns it, stands on the dial's own mark of that pressure
    P, _T = RG.needle_shape("outlet")
    tip = np.array([0.5 * (P[1][0] + P[2][0]), 0.0, 0.5 * (P[1][1] + P[2][1])])
    x, y, z, w = RG.turned((0.0, 0.0, 0.0, 1.0), st["outlet_needle_deg"])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    t = R @ tip
    assert math.degrees(math.atan2(t[2], t[0])) % 360 == pytest.approx(RG.dial_deg(bar, RG.OUT_LO, RG.OUT_HI) % 360, abs=0.02) and abs(t[1]) < 1e-9
    assert RG.knob_deg_for(bar) == pytest.approx(knob)


def test_ends_and_the_cylinder_valve():
    assert RG.outlet_bar(2500.0, 180.0) == 10.0 and RG.outlet_bar(-3.0, 180.0) == 0.0                      # never past the range, nothing below the stop
    assert RG.outlet_bar(900.0, 5.0) == 0.0 and RG.inlet_bar(5.0) == 0.0                                   # the cylinder valve on its seat: both gauges at 0
    assert RG.outlet_bar(900.0, 5.1) == 5.0 and RG.inlet_bar(5.1, 187.0) == 187.0                          # off the seat: the cylinder's own pressure
    assert RG.outlet_bar(1800.0, 180.0, 6.0) == 6.0                                                        # a nearly empty cylinder gives what it has
    st = RG.readings(1800.0, 180.0, 400.0)
    assert st["inlet_bar"] == 315.0 and st["inlet_needle_deg"] == 270.0                                    # the needle stops at the scale's end
    assert RG.readings(0.0, 180.0, 200.0)["inlet_needle_deg"] == pytest.approx(270.0 * 200 / 315, abs=0.01)
    from rua.skills.valve.judge import READ_RAD
    assert math.degrees(READ_RAD) == pytest.approx(RG.SHUT_DEG)                                            # "on its seat" is the valve judge's own band


@pytest.mark.parametrize("bar,mark,read", [(3.4, 0.5, 3.5), (3.37, 0.5, 3.25), (0.12, 0.5, 0.0), (0.13, 0.5, 0.25), (9.875, 0.5, 10.0), (198.0, 10.0, 200.0), (197.0, 10.0, 195.0), (0.0, 10.0, 0.0)])
def test_read_to_half_a_mark(bar, mark, read):
    assert RG.reads(bar, mark) == pytest.approx(read)


def test_the_line_says_what_is_read_and_nothing_else():
    s = RG.line("cyl_a", RG.readings(630.0, 180.0, 187.0))
    assert "outlet gauge" in s and "reads 3.5 bar" in s and "reads 185 bar" in s and "half a mark" in s and "-1 to 18 bar" in s and "0 to 315 bar" in s and s.count("\n") == 0
    for word in ("turn", "clockwise", "must", "should", "need", "enough", "done", "success", "until", "deg"):                  # no way to do it, no verdict
        assert word not in s.lower(), word


# ------------------------------------------------------------------------------------------------ the numbers against the build and the text world
def test_the_numbers_are_the_builds():
    usd = _usd()
    if usd is None:
        pytest.skip("no build on this machine")
    t = usd.read_text()
    j = t[t.index('"regulator_knob_joint"'):]
    assert float(j[j.index("physics:upperLimit = ") + 21:].split()[0]) == RG.KNOB_FULL_DEG and "float physics:lowerLimit = 0\n" in j
    assert "double3 xformOp:translate = (0.0, -0.095, 0.055)" in t and "double3 xformOp:translate = (0.04, 0.0, 0.055)" in t and "double3 xformOp:translate = (-0.04, 0.0, 0.055)" in t
    g = t[t.index('def Cylinder "gauge_outlet"'):]
    assert "double height = 0.03" in g[:300] and "double radius = 0.025" in g[:300] and RG.FRONT_Y == pytest.approx(-0.095 - 0.015) and RG.DIAL_M == 0.05
    gas = next(iter(BUILD.glob("*/chemsim/chemlab/chemlab/world/gas.py")), None)
    if gas is not None:
        assert "REG_MIN_GAUGE_PA, REG_MAX_GAUGE_PA = 1.0e5, 10.0e5" in gas.read_text() and (RG.OUT_MIN_BAR, RG.OUT_MAX_BAR) == (1.0, 10.0)


# ------------------------------------------------------------------------------------------------ the dials
def test_dials():
    assert len(RG.marks("outlet")) == 39 and len(RG.marks("inlet")) == 33
    assert RG.numbers("outlet") == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18] and RG.numbers("inlet") == [0, 50, 100, 150, 200, 250, 300]
    assert [k for v, k in RG.marks("outlet") if v in (-1.0, 0.0, 0.5, 1.0, 2.0)] == ["mid", "major", "minor", "mid", "major"]
    assert RG.dial_deg(RG.OUT_LO, RG.OUT_LO, RG.OUT_HI) == 225.0 and RG.dial_deg(RG.OUT_HI, RG.OUT_LO, RG.OUT_HI) == -45.0
    for name in RG.GAUGES:
        sh = RG.dial_shapes(name)
        for part in ("face", "marks"):
            P, T = sh[part]
            assert max(math.hypot(x, z) for x, z in P) <= RG.R_FACE + 1e-9 and RG.R_FACE <= 0.5 * RG.DIAL_M               # all of it on the housing's own front
            assert all(0 <= i < len(P) for t in T for i in t)
            for a, b, c in T:                                                                                               # every triangle faces who looks at the dial
                assert (P[b][0] - P[a][0]) * (P[c][1] - P[a][1]) - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0]) > 0
        P, T = RG.needle_shape(name)
        assert max(math.hypot(x, z) for x, z in P) < RG.R_OUT
    assert 0 < RG.FACE_M < RG.MARKS_M < RG.NEEDLE_M <= 0.0015                                                              # the layers lie apart, all within 1.5 mm of the housing


# ------------------------------------------------------------------------------------------------ the override layer
def test_the_layer_adds_dials_and_needles_and_nothing_that_collides(tmp_path, monkeypatch):
    usd = _usd()
    if usd is None:
        pytest.skip("no build on this machine")
    pxr = pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    monkeypatch.setenv("HOST2_REG_GAUGE_DIR", str(tmp_path))
    path = RG.write_usd(str(usd))
    assert RG.write_usd(str(usd)) == path and pathlib.Path(path).parent == tmp_path                                         # the same text, the same file
    before, after = Usd.Stage.Open(str(usd)), Usd.Stage.Open(path)
    old = {str(p.GetPath()) for p in before.Traverse()}
    new = [p for p in after.Traverse() if str(p.GetPath()) not in old]
    assert old <= {str(p.GetPath()) for p in after.Traverse()} and after.GetDefaultPrim().GetName() == "gas_cylinder_valve_head"
    names = sorted(str(p.GetPath()) for p in new)
    root = "/gas_cylinder_valve_head"
    assert names == sorted([f"{root}/valve/regulator/gauge_{g}_{part}" for g in RG.GAUGES for part in ("face", "marks")] +
                           [f"{root}/gauge_{g}_needle{tail}" for g in RG.GAUGES for tail in ("", "/needle_visual")])
    for p in new:
        assert not p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsA(UsdPhysics.Joint)                                        # nothing a hand can catch on, no new joint
    for g, (cx, cz) in RG.CENTRES.items():
        n = after.GetPrimAtPath(f"{root}/gauge_{g}_needle")
        assert n.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(n).GetRigidBodyEnabledAttr().Get() is False    # a body for the pictures, none for PhysX
        m = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(n))
        assert m[3, :3] == pytest.approx([cx, RG.FRONT_Y - RG.NEEDLE_M, cz]) and np.allclose(m[:3, :3], np.eye(3))
        h = before.GetPrimAtPath(f"{root}/valve/regulator/gauge_{g}")                                                         # the housing it sits on: its front and its middle
        hm = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(h))
        assert hm[3, 0] == pytest.approx(cx) and hm[3, 2] == pytest.approx(cz) and hm[3, 1] - 0.5 * h.GetAttribute("height").Get() == pytest.approx(RG.FRONT_Y)
        for part in ("face", "marks"):
            pts = np.array(UsdGeom.Mesh(after.GetPrimAtPath(f"{root}/valve/regulator/gauge_{g}_{part}")).GetPointsAttr().Get())
            w = pts @ np.array(UsdGeom.XformCache().GetLocalToWorldTransform(after.GetPrimAtPath(f"{root}/valve/regulator")))[:3, :3] + np.array([0.0, -0.095, 0.055])
            assert np.hypot(w[:, 0] - cx, w[:, 2] - cz).max() <= h.GetAttribute("radius").Get() and RG.FRONT_Y - 0.0015 <= w[:, 1].min() and w[:, 1].max() < RG.FRONT_Y
    joints = lambda s: sorted((str(p.GetPath()), p.GetAttribute("physics:upperLimit").Get()) for p in s.Traverse() if p.IsA(UsdPhysics.RevoluteJoint))      # noqa: E731
    bodies = lambda s: sorted(str(p.GetPath()) for p in s.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False)      # noqa: E731
    assert joints(before) == joints(after) and len(joints(after)) == 2 and bodies(before) == bodies(after)                 # the simulated valve head is the build's own
    assert usd.read_bytes() == _usd().read_bytes() and pxr is not None


def test_index_points_the_build_at_the_layer_once(tmp_path, monkeypatch):
    usd = _usd()
    if usd is None:
        pytest.skip("no build on this machine")
    C = _build(monkeypatch, {}, usd)
    monkeypatch.setenv("HOST2_REG_GAUGE_DIR", str(tmp_path))
    monkeypatch.setattr(RG, "STATE", dict(RG.STATE, usd=None, source=None))
    from rua.host2.vision import poses as P
    monkeypatch.setattr(P, "read", lambda bodies, pose0: (np.array(pose0, np.float32, copy=True), 2))
    r = RG.index()
    assert C.USD == r["usd"] and r["over"] == str(usd) and r["poses"] is True and str(usd) in pathlib.Path(r["usd"]).read_text()
    assert RG.index() == {"usd": r["usd"], "again": True} and C.USD == r["usd"]                                          # never a layer over itself
    C.USD = "/nowhere.usda"
    monkeypatch.setattr(RG, "STATE", dict(RG.STATE, usd=None))
    assert "skipped" in RG.index() and C.USD == "/nowhere.usda"


# ------------------------------------------------------------------------------------------------ the pictures' poses
def test_the_pictures_poses_carry_the_needles(monkeypatch):
    joints = {("cyl_a", "knob"): math.radians(630.0), ("cyl_a", "handwheel"): math.radians(180.0)}
    _build(monkeypatch, joints)
    gas = types.ModuleType("fake_gas")
    gas.P_ATM = 101325.0
    monkeypatch.setitem(sys.modules, "fake_gas", gas)
    Cy = type("Cylinder", (), {"__module__": "fake_gas", "p_pa": lambda self, net: 101325.0 + 150e5})
    world = NS(gas=NS(cylinders={"cyl_a": Cy()}))
    scene = {"valvehead_cyl_a": NS(cfg=NS(prim_path="/World/envs/env_.*/valvehead_cyl_a")), "valvehead_cyl_b": NS(cfg=NS(prim_path="/World/envs/env_.*/valvehead_cyl_b"))}
    inner = NS(world=world, env_index=0, scene=NS(cylinders={"cyl_a": ("x", 1), "cyl_b": ("x", 2), "cyl_c": ("x", 3)}), env=NS(scene=scene))
    from rua.host2 import scene as SC
    from rua.host2.vision import poses as P
    monkeypatch.setitem(SC.STATE, "inner", inner)
    monkeypatch.setattr(RG, "STATE", dict(RG.STATE, key=None, at={}, error=None, reads=0))
    bodies = ["/World/envs/env_0/valvehead_cyl_a/valve", "/World/envs/env_0/valvehead_cyl_a/gauge_outlet_needle", "/World/envs/env_0/valvehead_cyl_a/gauge_inlet_needle",
              "/World/envs/env_0/valvehead_cyl_b/valve", "/World/envs/env_0/table"]
    h = math.sqrt(0.5)
    pose0 = np.array([[1, 2, 3, 0, 0, h, h]] * 5, np.float32)                                   # the cylinder stands a quarter turn about z
    monkeypatch.setattr(P, "read", lambda bodies, pose0: (np.array(pose0, np.float32, copy=True), 2))
    assert RG.wrap_poses() is True and RG.wrap_poses() is False
    out, missing = P.read(bodies, pose0)
    assert missing == 0 and RG.STATE["error"] is None and RG.STATE["placed"] == 2
    assert np.array_equal(out[[0, 3, 4]], pose0[[0, 3, 4]]) and np.array_equal(out[:, :3], pose0[:, :3])                 # only the needles' turn changes
    st = RG.state(inner, "cyl_a")
    assert st["outlet_reads"] == 3.5 and st["inlet_reads"] == 150.0 and st["cylinder_from"] == "text world"
    for row, deg in ((1, st["outlet_needle_deg"]), (2, st["inlet_needle_deg"])):
        assert out[row, 3:] == pytest.approx(RG.turned(pose0[row, 3:], deg), abs=1e-6) and np.linalg.norm(out[row, 3:]) == pytest.approx(1.0, abs=1e-6)
    joints[("cyl_a", "handwheel")] = 0.0                                                         # the cylinder valve shut: both back at 0, where the stage has them
    out, _ = P.read(bodies, pose0)
    assert out[1:3, 3:] == pytest.approx(pose0[1:3, 3:], abs=1e-6)
    moved = np.array(pose0, np.float32, copy=True)                                               # the head stands 0.5 m further along x and a half turn about z: the needles ride with it
    moved[0] = [1.5, 2, 3, 0, 0, -h, h]
    pose1 = np.array(pose0, np.float32, copy=True)
    pose1[1], pose1[2] = [1.0, 2.1, 3.2, 0, 0, h, h], [1.0, 1.9, 3.2, 0, 0, h, h]                  # the needles 0.1 m to the head's sides, 0.2 above
    got = np.array(moved, np.float32, copy=True)
    assert RG.place(bodies, pose1, got) == 2
    assert got[1, :3] == pytest.approx([1.5, 1.9, 3.2], abs=1e-5) and got[2, :3] == pytest.approx([1.5, 2.1, 3.2], abs=1e-5) and got[1, 3:] == pytest.approx([0, 0, -h, h], abs=1e-5)
    assert RG.rides(pose1[0], pose1[1], pose1[0]) == pytest.approx(pose1[1], abs=1e-6)
    inner.world = None                                                                           # no text world: the asset's own fill
    joints[("cyl_a", "handwheel")] = math.radians(90.0)
    assert RG.state(inner, "cyl_a")["inlet_reads"] == RG.FILL_BAR and RG.state(inner, "cyl_a")["cylinder_from"] == "asset" and RG.state(inner, "cyl_c") is None
    monkeypatch.setenv(RG.ENV, "1")
    assert RG.fact_line(inner, "cyl_a") == RG.line("cyl_a", RG.state(inner, "cyl_a")) and RG.after_words(inner, "cyl_a") == " (the outlet gauge reads 3.5 bar now)"
    assert RG.fact_line(inner, "cyl_c") is None


# ------------------------------------------------------------------------------------------------ the proposal's rule (installed nowhere)
@pytest.mark.parametrize("asked,knob,ok,code", [(10.0, 1800.0, True, "OK"), (10.0, 1710.0, True, "OK"), (10.0, 1660.0, False, "READS_LOW"), (10.0, 72.0, False, "READS_LOW"), (2.0, 360.0, True, "OK"),
                                                (2.0, 72.0, False, "READS_LOW"), (2.0, 480.0, False, "READS_HIGH"), (0.0, 4.0, True, "OK"), (0.0, 20.0, False, "NOT_BACKED_OFF")])
def test_the_proposed_rule(asked, knob, ok, code):
    r = RG.proposed_done(asked, RG.readings(knob, 180.0, 200.0))
    assert (r["success"], r["code"]) == (ok, code)
    shut = RG.proposed_done(asked, RG.readings(knob, 0.0, 200.0))                                 # the cylinder valve on its seat: no pressure can be read; backing off needs no reading
    assert (shut["success"], shut["code"]) == ((ok, code) if asked == 0.0 else (False, "VALVE_SHUT"))


@pytest.mark.parametrize("asked,lo,hi", [(10.0, 1755.0, 1800.0), (2.0, 315.0, 405.0), (1.0, 135.0, 225.0)])
def test_the_proposed_rule_on_the_needle(asked, lo, hi):
    """half a mark on the needle itself."""
    done = lambda k: RG.proposed_done_needle(asked, RG.readings(k, 180.0, 200.0))                    # noqa: E731
    assert done(lo)["success"] and done(hi)["success"] and done(lo)["tolerance_bar"] == 0.25
    assert (done(lo - 1.0)["success"], done(lo - 1.0)["code"]) == (False, "READS_LOW")
    if hi < 1800.0:
        assert (done(hi + 1.0)["success"], done(hi + 1.0)["code"]) == (False, "READS_HIGH")
    assert RG.proposed_done_needle(asked, RG.readings(lo, 0.0, 200.0))["code"] == "VALVE_SHUT"
    assert RG.proposed_done_needle(0.0, RG.readings(4.0, 0.0, 200.0))["success"] and RG.proposed_done_needle(0.0, RG.readings(20.0, 180.0, 200.0))["code"] == "NOT_BACKED_OFF"


def test_one_bar_from_67_deg_is_the_corner_the_needle_rule_closes():
    """a case: at 67.5 deg the needle stands at 0.375 bar and READS 0.5: with one mark on the reading "1 bar" would be done there, before today's 72 deg."""
    st = RG.readings(67.5, 180.0, 200.0)
    assert st["outlet_bar"] == pytest.approx(0.375) and st["outlet_reads"] == 0.5
    assert RG.proposed_done(1.0, st)["success"] and not RG.proposed_done(1.0, RG.readings(67.0, 180.0, 200.0))["success"]       # the reading rule: looser than 72 deg
    r = RG.proposed_done_needle(1.0, st)
    assert (r["success"], r["code"], r["needle_bar"]) == (False, "READS_LOW", 0.375)
    assert not RG.proposed_done_needle(1.0, RG.readings(72.0, 180.0, 200.0))["success"] and RG.proposed_done_needle(1.0, RG.readings(135.0, 180.0, 200.0))["success"]


# ------------------------------------------------------------------------------------------------ the pack's facts: nothing without the switch
def test_the_facts_carry_the_line_only_with_the_switch(monkeypatch):
    from rua.skills.regulator import facts as F
    from rua.skills.valve import facts as VF

    joints = {("cyl_a", "knob"): math.radians(135.0), ("cyl_a", "handwheel"): math.radians(180.0)}
    _build(monkeypatch, joints)
    sess = NS(inner=NS(world=None), ctx={"cylinder": "cyl_a", "part": "knob", "joint0": math.radians(90.0), "sense": 1})
    monkeypatch.delenv(RG.ENV, raising=False)
    assert F.after_call(sess, 0.0, {}) == VF.after_call(sess, 0.0, {}) and F.after_call(sess, 0.0, {})["part"]["unit"] == "deg"
    assert F._gauges(["a"], sess, "cyl_a") == ["a"] and F._gauges(None, sess, "cyl_a") is None
    monkeypatch.setenv(RG.ENV, "1")
    d = F.after_call(sess, 0.0, {})["part"]
    assert d["unit"] == "deg (the outlet gauge reads 0.75 bar now)" and (d["was"], d["now"]) == (0.0, 45.0)
    L = F._gauges(["a"], sess, "cyl_a")
    assert len(L) == 2 and "reads 0.75 bar" in L[1] and "reads 200 bar" in L[1]
    assert F._gauges(["a"], sess, "cyl_none") == ["a"] and F.after_call(NS(inner=sess.inner, ctx={}), 0.0, {}) == {}
    from rua.host2 import step_session as SS
    assert SS._part_moved({"part": d}) == "; in this call the adjusting knob's turn went from 0 to 45 deg (the outlet gauge reads 0.75 bar now)"
