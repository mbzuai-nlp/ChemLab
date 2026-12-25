"""12-22: a door that is to be opened, and that this body's hand has opened in the lab, stands in front of the body as it stood then (HOST2_DOOR_STANDS, rua/bodies/<body>/door_stands.json)."""
import json
import math
from pathlib import Path

import pytest

from rua.host2.labtask import stand_clear as ST

BODIES = Path(ST.__file__).resolve().parents[2] / "bodies"


def test_the_body_goes_where_the_hinge_stands_as_it_stood():
    # lab 5's oven, 12-22: hinge at [0.449, 0.454] from u 0.0, v 0.06; opened with it at [0.652, 0.149]: from u -0.305, v 0.263 (u grows to the robot's right)
    t, b = ST.to_bring((0.449, 0.454), (0.652, 0.149), 0.0, 0.0)
    assert (t, b) == (pytest.approx(0.305), pytest.approx(0.203))
    # and there it stays: asked again from the new place, the way is none
    assert ST.to_bring((0.652, 0.149), (0.652, 0.149), t, b) == (pytest.approx(t), pytest.approx(b))
    # lab 4's fridge, hinged on the right: from u 0.0, v 0.46 (0.40 behind the walk's place) to u -0.321, v 0.36
    t, b = ST.to_bring((0.898, -0.301), (0.798, -0.622), 0.0, 0.40)
    assert (t, b) == (pytest.approx(0.321), pytest.approx(0.30))


def test_off_unless_it_is_asked_for(monkeypatch):
    monkeypatch.delenv(ST.DOORS, raising=False)
    assert not ST.stands_on()
    monkeypatch.setenv(ST.DOORS, "1")
    assert ST.stands_on()


def test_every_named_door_has_a_hinge_in_front_of_the_body_and_its_evidence():
    files = sorted(BODIES.glob("*/door_stands.json"))
    assert files
    for f in files:
        d = json.loads(f.read_text())
        assert d["body"] == f.parent.name and set(ST.proven(d["body"])) == set(d["open"])
        for name, e in d["open"].items():
            x, y = e["hinge"]
            assert name.count(":") == 1 and 0.5 <= x <= 1.0 and abs(y) <= 0.7 and "k " in e["evidence"] or "campaign" in e["evidence"], name


def test_a_body_without_the_file_keeps_the_rule():
    assert ST.proven("no_such_body") == {}


def _lab(monkeypatch, things, robot_r=0.25):
    """A stand-in for the simulator: the lab's things are cubes on a real stage, the robot a disc of robot_r; a query meets what its box really covers."""
    pytest.importorskip("pxr.Usd")
    import sys
    import types

    import numpy as np
    from pxr import Gf, Usd, UsdGeom

    stage, here = Usd.Stage.CreateInMemory(), (3.0, -2.0, math.radians(90.0))
    for path, (c, size) in things.items():
        UsdGeom.Xform.Define(stage, path.rsplit("/", 1)[0])
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTransformOp().Set(Gf.Matrix4d().SetScale(Gf.Vec3d(*size)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*c)))
    asked = []

    class Q:
        def overlap_box(self, half, pos, q, report, _any):
            asked.append((half, pos))
            a = 2.0 * math.atan2(q[2], q[3])
            inv = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
            for path, (c, size) in things.items():               # (things stand square to the room: corner test is enough for these cases)
                g = np.array([[c[0] + sx * size[0] / 2, c[1] + sy * size[1] / 2] for sx in np.linspace(-1, 1, 21) for sy in np.linspace(-1, 1, 21)]) - np.array(pos[:2])
                if np.any(np.all(np.abs(g @ inv.T) <= np.array(half[:2]) + 1e-9, axis=1)):
                    report(types.SimpleNamespace(collision=path, rigid_body=""))
            d = np.abs(inv @ (np.array(here[:2]) - np.array(pos[:2]))) - np.array(half[:2])
            if math.hypot(*np.maximum(d, 0.0)) <= robot_r:
                report(types.SimpleNamespace(collision="/World/Robot/chassis", rigid_body="/World/Robot"))
    carb = types.ModuleType("carb")
    carb.Float3 = carb.Float4 = lambda *a: tuple(a)
    omni, phx = types.ModuleType("omni"), types.ModuleType("omni.physx")
    phx.get_physx_scene_query_interface, phx.get_physx_interface = lambda: Q(), lambda: None
    mods = {"carb": carb, "omni": omni, "omni.physx": phx}
    for n in ("isaaclab", "isaaclab.sim", "isaaclab.sim.utils", "isaaclab.sim.utils.stage"):
        mods[n] = types.ModuleType(n)
    mods["isaaclab.sim.utils.stage"].get_current_stage = lambda: stage
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
    ad = types.SimpleNamespace(body_path=lambda _s: "/World/Robot", base_xy_yaw=lambda _s: here)
    sc = types.SimpleNamespace(STATE={"adapter": ad}, env_origin=lambda _i: [0.0, 0.0, 0.0], body_footprint=lambda: (-0.30, 0.30, -0.30, 0.30))
    return types.SimpleNamespace(SC=sc, body=[object()], _inner=lambda: None), asked


def test_a_corner_of_the_square_is_not_the_body(monkeypatch):
    # the robot (a disc of 0.25 m) would stand at (10, 5) facing the other way; a cabinet's corner reaches 4 cm into its square there, 12 cm past the round body's own edge on the diagonal
    port, asked = _lab(monkeypatch, {"/World/L6/freezer/door": ((10.26 + 0.2, 5.26 + 0.2, 0.9), (0.4, 0.4, 1.4))})
    assert ST._shapes_free(port, 10.0, 5.0, math.radians(180.0)) and ST._shapes_free.met == [] and len(asked) == 2
    # the same cabinet 0.1 m along the wall: in front of the round side, 3 cm into the body
    port, _ = _lab(monkeypatch, {"/World/L6/freezer/door": ((10.22 + 0.2, 5.0, 0.9), (0.4, 0.4, 1.4))})
    assert not ST._shapes_free(port, 10.0, 5.0, math.radians(180.0))
    assert ST._shapes_free.met == [["/World/L6/freezer/door", "/World/Robot/chassis"]]
    # nothing in the square: one question is enough
    port, asked = _lab(monkeypatch, {"/World/L6/freezer/door": ((12.0, 5.0, 0.9), (0.4, 0.4, 1.4))})
    assert ST._shapes_free(port, 10.0, 5.0, 0.0) and len(asked) == 1


def test_the_robots_name_is_matched_whole(monkeypatch):
    port, _ = _lab(monkeypatch, {"/World/Robot_stand/box": ((10.2, 5.0, 0.5), (0.3, 0.3, 1.0))})      # a thing of the lab whose path begins like the robot's
    assert not ST._shapes_free(port, 10.0, 5.0, 0.0)


def test_without_a_simulator_the_map_stands():
    assert not ST._shapes_free(None, 0.0, 0.0, 0.0)
