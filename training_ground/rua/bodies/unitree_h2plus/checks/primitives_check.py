"""Checks of the Unitree H2 Plus primitives (../session.py) in a small test scene.  Physics on the CPU, headless.

Scene: floor; a solid bench box (top 0.857 m, 0.75 m deep, 1.5 m wide), the robot's toes at the body's own standing distance from its
front face (spec.BASE_V_DEFAULT_M = 0.14 m since 12-19: at 0.06 m, where this check stood until then, the hands of the standing pose rest
at the bench edge and the every-link contact rule stops whole-body moves on them); one station line along that front.  Test objects (cylinders with the real diameter, height and mass of three lab bottles; a crate for two hands; a
spring-loaded button) are parked away from the work spot and placed there by the test that uses them.

  python primitives_check.py --headless --device cpu --enable_cameras [--tests a,c,d,...] [--no-render]
Writes primitives_result.json (a rerun with --tests replaces only those entries) and pose_*.png.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--tests", default="k,c0,c,a,d,f,b,e,g,h,j,i,l")
ap.add_argument("--no-render", action="store_true")
ap.add_argument("--probe", default=None, help="development aid: a Python file run inside this scene as test x")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "..")))
from rua.bodies.unitree_h2plus import session as SES  # noqa: E402
from rua.bodies.unitree_h2plus import spec as S  # noqa: E402

OUT = os.path.join(HERE, os.environ.get("H2_CHECK_OUT") or "primitives_result.json")      # H2_CHECK_OUT: another file name in this folder (a trial run)
TOP = 0.857
FRONT = S.FOOT_X_M[1] + S.BASE_V_DEFAULT_M       # bench front face in the action frame at the start (toes at the body's standing distance from it)
# Real labware of the lab build pt1214_c16d (chemlab_embodied/phys1214_lwmass.json: body + cap mass; phys1214_lwsize.json: radius, height
# with cap).  Modelled as plain cylinders of that diameter, overall height and mass (empty bottles; the neck is not modelled).
BOTTLES = {
    "bottle_100ml": {"id": "labware.duran_gl45_100ml_clear", "radius": 0.028, "height": 0.105, "mass": 0.160},
    "bottle_250ml": {"id": "labware.duran_gl45_250ml_clear", "radius": 0.035, "height": 0.143, "mass": 0.235},
    "bottle_1000ml": {"id": "labware.duran_gl45_1000ml_clear", "radius": 0.0505, "height": 0.230, "mass": 0.505},
}
# friction: that build's material table (phys1214_materials.json): borosilicate glass 0.75 / 0.40, epoxy worktop 0.50 / 0.42, stainless
# steel 0.60 / 0.42, ABS key 0.40 / 0.34, all with combine mode "min"; robot links have no material there and keep PhysX's 0.5 / 0.5,
# so finger - glass = 0.5 static / 0.4 kinetic.  The fingertip elastomer's own friction is not in the URDF: not modelled.
MAT = {"glass": (0.75, 0.40), "epoxy": (0.50, 0.42), "steel": (0.60, 0.42), "abs": (0.40, 0.34)}
CRATE = {"width_y": 0.30, "depth_x": 0.20, "floor": 0.010, "wall_h": 0.050, "wall_t": 0.012, "mass": 1.0}      # test prop (ours)
BUTTON = {"size": (0.04, 0.04, 0.01), "mass": 0.02, "spring_n_per_m": 400.0, "damping": 2.0, "travel": 0.015, "top_above_bench": 0.040}  # test prop (ours)
PARK = {"bottle_100ml": (0.90, -0.68), "bottle_250ml": (0.90, -0.55), "bottle_1000ml": (0.90, 0.60)}
CRATE_PARK, BUTTON_XY = (-1.6, 0.0, 0.0), (0.62, 0.0)        # the button stands clear of every place a test puts a bottle or the crate
FAR_KEYS = "m" in args.tests.split(",")          # test m's two keys stand where test a moves a hand: m runs in its own process (--tests m)
FAR_X, FAR_ABOVE, FAR_Y = FRONT + 0.733, 0.03, {"button_far": -0.20, "key_panel": 0.20}   # the far operating point: behind the bench front, above its top
# ---- round 4 fixtures (test props, ours unless a source is named).  n: handles on joints, standing in free space away from the bench (the robot is
# put in front of each: fixture coordinates below are in the action frame of that standing place); p: hand tools at the bench; o needs no fixture.
ARC, TOOLS = "n" in args.tests.split(","), "p" in args.tests.split(",")
BAR = {"thick": 0.025, "off": 0.04, "length": 0.20, "post": 0.015}      # bar handle: square bar this thick, standing this far off its panel on two posts
ARC_AT = {"door": 2.5, "drawer": 4.5, "sash": 6.5}                      # world y of each fixture's standing place
DOOR = {"width": 0.30, "height": 0.40, "thick": 0.02, "mass": 1.5, "hinge_xy": (0.60, 0.15), "handle_from_hinge": 0.26, "handle_z": 1.10,
        "friction_nm": 0.3, "open_deg": 90.0}                           # vertical hinge on the robot's left, opens towards the robot
DRAWER = {"front": (0.02, 0.30, 0.15), "box": (0.30, 0.28, 0.13), "mass": 1.0, "handle_xyz": (0.55, -0.25, 0.94), "travel": 0.30, "friction_n": 5.0}
SASH = {"panel": (0.02, 0.40, 0.50), "mass": 2.0, "handle_xyz": (0.40, -0.25, 0.94), "travel": 0.46, "friction_n": 22.0}   # the lab's fume hood sash:
#        travel 0.459 m, handle from 0.94 to 1.40 m (given); 22 N of joint friction holds the 2 kg panel (19.6 N) where it is left
# tools: sizes and masses of the lab build pt1214_c16d.  Spatula: labware.bochem_spatula_3340 (phys1214_lwsize.json footprint 0.150 x 0.009 m, height
# 0.0035 m, raised 0.0252 m; phys1214_lwmass.json 0.00855 kg).  Pipette: tool.eppendorf_research_plus_1000ul is in phys1214_lwmass.json (0.081 kg) but
# not in phys1214_lwsize.json: its sizes are the build's asset file assets/eppendorf_research_plus_1000ul.usda (tip to z 0.080, shaft r 0.006 to
# 0.162, handle 0.030 x 0.026 x 0.115, finger hook, push button r 0.007 from 0.277 to 0.304 m), modelled as boxes.  Beaker: labutopia.beaker_250ml
# (radius 0.0438, inner 0.0358, height 0.095 m, 0.110 kg), modelled as four walls and a floor.
REST_H = 0.06                                    # ours: the pipette's rest.  (The lab table has the spatula raised 0.0252 m.)
SPATULA = {"size": (0.150, 0.009, 0.0035), "mass": 0.00855, "at": (0.45, -0.12), "tip": (0.075, 0.0, 0.0), "axis": (1.0, 0.0, 0.0), "pinch": (-0.05, 0.0, 0.0),
           "rest_x": (-0.025, 0.075), "rest_height": 0.16}    # lies along x, tip away from the robot; the rest is high enough for the hand below the handle (ours)
LATERAL_POINT_IN_PALM = S.LATERAL_POINT_IN_PALM
# the same spatula on a rest as low as the lab table has it (raised_m 0.0252 in phys1214_lwsize.json): lies along y, tip to the right
SPATULA_LOW = {"size": (0.009, 0.150, 0.0035), "mass": 0.00855, "at": (0.40, 0.08), "tip": (0.0, -0.075, 0.0), "axis": (0.0, -1.0, 0.0), "pinch": (0.0, 0.050, 0.0),
               "rest_y": (-0.075, 0.025), "rest_height": 0.0252}
PIP_BOXES = [((0, 0, 0), (0.030, 0.115, 0.026)), ((0, -0.0985, 0), (0.012, 0.082, 0.012)), ((0, -0.1795, 0), (0.007, 0.080, 0.007)),
             ((0, 0.0415, 0.023), (0.026, 0.008, 0.020)), ((0, 0.071, 0), (0.014, 0.027, 0.014))]     # lying, tip towards -y, origin = handle centre
PIPETTE = {"mass": 0.081, "at": (0.40, -0.40), "tip": (0.0, -0.2195, 0.0), "axis": (0.0, -1.0, 0.0), "pinch": (0.0, 0.030, 0.0), "rest_y": (-0.0575, 0.0), "half_h": 0.013}
BEAKER = {"r_out": 0.0438, "r_in": 0.0358, "height": 0.095, "mass": 0.110, "at": (0.55, -0.30), "target_below_rim": 0.030}
# the same pipette standing in a stand (two rails under the handle), with its push button as a separate sprung body: 10 mm travel (given), spring ours
PIP_V = {"at_y": -2.5, "xy": (0.42, -0.25), "rail_top_above_floor": TOP + 0.25, "plunger": {"size": (0.014, 0.014, 0.027), "mass": 0.005, "travel": 0.010,
                                                                                         "spring_n_per_m": 300.0, "damping": 1.0}}
PIP_V_BOXES = [((0, 0, 0), (0.030, 0.026, 0.115)), ((0, 0, -0.0985), (0.012, 0.012, 0.082)), ((0, 0, -0.1795), (0.007, 0.007, 0.080)),
               ((0, 0.023, 0.0415), (0.026, 0.020, 0.008))]                                        # upright, hook towards +y, origin = handle centre
TOOL_HOME = {}
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}


def P(*a):
    print("[check]", *a, flush=True)


def _js(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


_dumps = json.dumps
json.dumps = lambda o, **k: _dumps(o, **{"default": _js, **k})


def mat(name):
    s, d = MAT[name]
    return sim_utils.RigidBodyMaterialCfg(static_friction=s, dynamic_friction=d, friction_combine_mode="min")


def make_compound(stage, path, boxes, mass, pos, material, kinematic=False):
    """One rigid body made of boxes [(centre, size)], contact reports on."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    x = UsdGeom.Xform.Define(stage, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*pos))
    x.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    prim = x.GetPrim()
    rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    rb.CreateKinematicEnabledAttr(bool(kinematic))
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    prim.AddAppliedSchema("PhysxContactReportAPI")
    prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    sim_utils.spawn_rigid_body_material(path + "/material", mat(material))
    for i, (c, size) in enumerate(boxes):
        cube = UsdGeom.Cube.Define(stage, f"{path}/box{i}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*c))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        sim_utils.bind_physics_material(f"{path}/box{i}", path + "/material")
    return prim


def build():
    from pxr import Gf, UsdPhysics

    from isaaclab.sim.utils.stage import get_current_stage
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=S.PHYSICS_DT_S, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9)).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9)))
    robot = SES.spawn("/World/Robot", (0.0, 0.0), 0.0)
    stage = get_current_stage()
    bench = RigidObject(RigidObjectCfg(prim_path="/World/bench", spawn=sim_utils.CuboidCfg(
        size=(0.75, 1.5, TOP), rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True), collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=mat("epoxy"), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.27, 0.3))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(FRONT + 0.375, 0.0, TOP / 2))))
    objects = {}
    for name, b in BOTTLES.items():
        o = RigidObject(RigidObjectCfg(prim_path=f"/World/{name}", spawn=sim_utils.CylinderCfg(
            radius=b["radius"], height=b["height"], rigid_props=sim_utils.RigidBodyPropertiesCfg(), mass_props=sim_utils.MassPropertiesCfg(mass=b["mass"]),
            collision_props=sim_utils.CollisionPropertiesCfg(), activate_contact_sensors=True, physics_material=mat("glass"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.75, 0.9))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK[name][0], PARK[name][1], TOP + b["height"] / 2))))
        objects[name] = (o, f"/World/{name}")
    c = CRATE
    hw, hd = c["width_y"] / 2, c["depth_x"] / 2
    zc = c["floor"] + c["wall_h"] / 2
    boxes = [((0, 0, c["floor"] / 2), (c["depth_x"], c["width_y"], c["floor"])),
             ((0, hw - c["wall_t"] / 2, zc), (c["depth_x"], c["wall_t"], c["wall_h"])), ((0, -hw + c["wall_t"] / 2, zc), (c["depth_x"], c["wall_t"], c["wall_h"])),
             ((-hd + c["wall_t"] / 2, 0, zc), (c["wall_t"], c["width_y"] - 2 * c["wall_t"], c["wall_h"])),
             ((hd - c["wall_t"] / 2, 0, zc), (c["wall_t"], c["width_y"] - 2 * c["wall_t"], c["wall_h"]))]
    make_compound(stage, "/World/crate", boxes, c["mass"], CRATE_PARK, "steel")
    objects["crate"] = (RigidObject(RigidObjectCfg(prim_path="/World/crate", spawn=None)), "/World/crate")
    bz = TOP + BUTTON["top_above_bench"] - BUTTON["size"][2] / 2
    make_compound(stage, "/World/button", [((0, 0, 0), BUTTON["size"])], BUTTON["mass"], (BUTTON_XY[0], BUTTON_XY[1], bz), "abs")
    j = UsdPhysics.PrismaticJoint.Define(stage, "/World/button_joint")
    j.CreateAxisAttr("Z")
    j.CreateBody1Rel().SetTargets(["/World/button"])
    j.CreateLocalPos0Attr(Gf.Vec3f(BUTTON_XY[0], BUTTON_XY[1], bz))
    j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    j.CreateLowerLimitAttr(-BUTTON["travel"])
    j.CreateUpperLimitAttr(0.0)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(BUTTON["spring_n_per_m"])
    d.CreateDampingAttr(BUTTON["damping"])
    d.CreateTargetPositionAttr(0.0)
    objects["button"] = (RigidObject(RigidObjectCfg(prim_path="/World/button", spawn=None)), "/World/button")
    if FAR_KEYS:                                          # test m only: two more sprung keys at the far operating point
        for name, axis, size, pos, lo, hi in (
                ("button_far", "Z", BUTTON["size"], (FAR_X, FAR_Y["button_far"], TOP + FAR_ABOVE - BUTTON["size"][2] / 2), -BUTTON["travel"], 0.0),
                ("key_panel", "X", (BUTTON["size"][2], BUTTON["size"][0], BUTTON["size"][1]), (FAR_X + BUTTON["size"][2] / 2, FAR_Y["key_panel"], TOP + FAR_ABOVE),
                 0.0, BUTTON["travel"])):
            make_compound(stage, f"/World/{name}", [((0, 0, 0), size)], BUTTON["mass"], pos, "abs")
            j = UsdPhysics.PrismaticJoint.Define(stage, f"/World/{name}_joint")
            j.CreateAxisAttr(axis)
            j.CreateBody1Rel().SetTargets([f"/World/{name}"])
            j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in pos]))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            j.CreateLowerLimitAttr(lo)
            j.CreateUpperLimitAttr(hi)
            d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")
            d.CreateTypeAttr("force")
            d.CreateStiffnessAttr(BUTTON["spring_n_per_m"])
            d.CreateDampingAttr(BUTTON["damping"])
            d.CreateTargetPositionAttr(0.0)
            objects[name] = (RigidObject(RigidObjectCfg(prim_path=f"/World/{name}", spawn=None)), f"/World/{name}")
    def joint(path, kind, axis, body1, pos, lo, hi, damping, max_force=None, stiffness=0.0, body0=None):
        j = (UsdPhysics.RevoluteJoint if kind == "revolute" else UsdPhysics.PrismaticJoint).Define(stage, path)
        j.CreateAxisAttr(axis)
        if body0 is not None:
            j.CreateBody0Rel().SetTargets([body0])
        j.CreateBody1Rel().SetTargets([body1])
        j.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in pos]))
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j.CreateLowerLimitAttr(lo)
        j.CreateUpperLimitAttr(hi)
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular" if kind == "revolute" else "linear")
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr(stiffness)
        d.CreateDampingAttr(damping)
        d.CreateTargetPositionAttr(0.0)
        d.CreateTargetVelocityAttr(0.0)
        if max_force is not None:
            d.CreateMaxForceAttr(max_force)        # a velocity drive to zero with a force limit = dry friction of that size

    def reg(name):
        objects[name] = (RigidObject(RigidObjectCfg(prim_path=f"/World/{name}", spawn=None)), f"/World/{name}")
    t, off, L, post = BAR["thick"], BAR["off"], BAR["length"], BAR["post"]
    if ARC:
        # door: body frame at the hinge line, panel front face at x 0, reaching to -y; the bar stands off towards -x (the robot)
        d = DOOR
        hx, hy = d["hinge_xy"]
        bx, by = -(off + t / 2), -d["handle_from_hinge"]
        make_compound(stage, "/World/door", [((d["thick"] / 2, -d["width"] / 2, 0), (d["thick"], d["width"], d["height"])), ((bx, by, 0), (t, t, L)),
                                             ((-off / 2, by, L / 2 - post / 2), (off, post, post)), ((-off / 2, by, -L / 2 + post / 2), (off, post, post))],
                      d["mass"], (hx, ARC_AT["door"] + hy, d["handle_z"]), "steel")
        joint("/World/door_joint", "revolute", "Z", "/World/door", (hx, ARC_AT["door"] + hy, d["handle_z"]), -d["open_deg"] - 2.0, 0.0, 1.0, d["friction_nm"])
        reg("door")
        for name, c, axis, lo, hi, extra in (("drawer", DRAWER, "X", -DRAWER["travel"], 0.0, [((t / 2 + off + DRAWER["front"][0] / 2, 0, 0), DRAWER["front"]),
                                                                                              ((t / 2 + off + DRAWER["front"][0] + DRAWER["box"][0] / 2, 0, 0), DRAWER["box"])]),
                                             ("sash", SASH, "Z", 0.0, SASH["travel"], [((t / 2 + off + SASH["panel"][0] / 2, 0, SASH["panel"][2] / 2 - 0.05), SASH["panel"])])):
            x, y, z = c["handle_xyz"]
            make_compound(stage, f"/World/{name}", [((0, 0, 0), (t, L, t)), ((t / 2 + off / 2, L / 2 - post / 2, 0), (off, post, post)),
                                                    ((t / 2 + off / 2, -L / 2 + post / 2, 0), (off, post, post))] + extra, c["mass"], (x, ARC_AT[name] + y, z), "steel")
            joint(f"/World/{name}_joint", "prismatic", axis, f"/World/{name}", (x, ARC_AT[name] + y, z), lo, hi, 1.0e6, c["friction_n"])
            reg(name)
    if TOOLS:
        sx, sy = SPATULA["at"]
        TOOL_HOME["spatula"] = (sx, sy, TOP + SPATULA["rest_height"] + SPATULA["size"][2] / 2 + 0.0005)
        make_compound(stage, "/World/spatula", [((0, 0, 0), SPATULA["size"])], SPATULA["mass"], TOOL_HOME["spatula"], "steel")
        px, py = PIPETTE["at"]
        TOOL_HOME["pipette"] = (px, py, TOP + REST_H + PIPETTE["half_h"] + 0.0005)
        make_compound(stage, "/World/pipette", PIP_BOXES, PIPETTE["mass"], TOOL_HOME["pipette"], "abs")
        lo, hi = SPATULA["rest_x"]
        make_compound(stage, "/World/rest_spatula", [((0, 0, 0), (hi - lo, 0.03, SPATULA["rest_height"]))], 1.0, (sx + (lo + hi) / 2, sy, TOP + SPATULA["rest_height"] / 2), "abs", kinematic=True)
        lx, ly = SPATULA_LOW["at"]
        TOOL_HOME["spatula_low"] = (lx, ly, TOP + SPATULA_LOW["rest_height"] + SPATULA_LOW["size"][2] / 2 + 0.0005)
        make_compound(stage, "/World/spatula_low", [((0, 0, 0), SPATULA_LOW["size"])], SPATULA_LOW["mass"], TOOL_HOME["spatula_low"], "steel")
        lo, hi = SPATULA_LOW["rest_y"]
        make_compound(stage, "/World/rest_spatula_low", [((0, 0, 0), (0.03, hi - lo, SPATULA_LOW["rest_height"]))], 1.0,
                      (lx, ly + (lo + hi) / 2, TOP + SPATULA_LOW["rest_height"] / 2), "abs", kinematic=True)
        lo, hi = PIPETTE["rest_y"]
        make_compound(stage, "/World/rest_pipette", [((0, 0, 0), (0.05, hi - lo, REST_H))], 1.0, (px, py + (lo + hi) / 2, TOP + REST_H / 2), "abs", kinematic=True)
        b = BEAKER
        w = b["r_out"] - b["r_in"]
        m = (b["r_out"] + b["r_in"]) / 2
        TOOL_HOME["beaker"] = (b["at"][0], b["at"][1], TOP + 0.0005)
        make_compound(stage, "/World/beaker", [((0, 0, w / 2), (2 * b["r_out"], 2 * b["r_out"], w)), ((m, 0, b["height"] / 2), (w, 2 * b["r_out"], b["height"])),
                                               ((-m, 0, b["height"] / 2), (w, 2 * b["r_out"], b["height"])), ((0, m, b["height"] / 2), (2 * b["r_in"], w, b["height"])),
                                               ((0, -m, b["height"] / 2), (2 * b["r_in"], w, b["height"]))], b["mass"], TOOL_HOME["beaker"], "glass")
        v = PIP_V
        vx, vy, vz = v["xy"][0], v["at_y"] + v["xy"][1], v["rail_top_above_floor"]
        make_compound(stage, "/World/stand", [((0.0105, 0, -0.005), (0.007, 0.024, 0.01)), ((-0.0105, 0, -0.005), (0.007, 0.024, 0.01))], 1.0, (vx, vy, vz), "abs", kinematic=True)
        TOOL_HOME["pipette_v"] = (vx, vy, vz + 0.0575 + 0.0005)
        TOOL_HOME["plunger"] = (vx, vy, vz + 0.0575 + 0.0005 + 0.071)
        pl = v["plunger"]
        make_compound(stage, "/World/pipette_v", PIP_V_BOXES, PIPETTE["mass"] - pl["mass"], TOOL_HOME["pipette_v"], "abs")
        make_compound(stage, "/World/plunger", [((0, 0, 0), pl["size"])], pl["mass"], TOOL_HOME["plunger"], "abs")
        joint("/World/plunger_joint", "prismatic", "Z", "/World/plunger", (0, 0, 0.071), -pl["travel"], 0.0, pl["damping"], None, pl["spring_n_per_m"], body0="/World/pipette_v")
        for name in ("spatula", "spatula_low", "pipette", "beaker", "pipette_v", "plunger"):
            reg(name)
    cam = None
    if not args.no_render:
        from isaaclab.sensors import Camera, CameraCfg
        cam = Camera(CameraCfg(prim_path="/World/cam", update_period=0, height=900, width=1200, data_types=["rgb"],
                               spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 50.0))))
    sim.reset()
    stations = {"bench": {"origin_xy": [FRONT, 0.0], "direction_xy": [0.0, 1.0], "facing_yaw": 0.0, "u_range": [-2.0, 2.0]}}
    ses = SES.Session(sim, robot, "/World/Robot", objects=objects, stations=stations, base_xy=(0.0, 0.0), base_yaw=0.0, station="bench",
                      extra_assets=[bench]).start()
    if cam is not None:
        cam.set_world_poses_from_view(torch.tensor([[1.75, -1.55, 1.75]], dtype=torch.float32), torch.tensor([[0.35, 0.0, 0.95]], dtype=torch.float32))
    return sim, ses, objects, cam


sim, ses, OBJ, CAM = None, None, None, None
HOME_Q = None


def snap(name):
    if CAM is None:
        return
    try:
        from PIL import Image
        for _ in range(8):
            sim.render()
            CAM.update(0.0, force_recompute=True)
        rgb = CAM.data.output["rgb"]
        rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[0].cpu().numpy()[..., :3].astype(np.uint8)
        fn = os.path.join(HERE, f"pose_{name}.png")
        Image.fromarray(rgb).save(fn)
        RES.setdefault("renders", {})[name] = {"file": os.path.basename(fn), "mean": round(float(rgb.mean()), 1), "std": round(float(rgb.std()), 1)}
    except Exception as e:  # noqa: BLE001
        RES.setdefault("renders", {})[name] = {"error": repr(e)[:200]}


def place(name, xy=None, z=None):
    o = OBJ[name][0]
    if name == "crate":
        x, y, zz = CRATE_PARK if xy is None else (xy[0], xy[1], TOP + 0.001)
    elif name in ("button", "button_far", "key_panel", "door", "drawer", "sash"):
        return
    elif name in TOOL_HOME:
        x, y, zz = TOOL_HOME[name]
    else:
        x, y = PARK[name] if xy is None else xy
        zz = TOP + BOTTLES[name]["height"] / 2 + 0.001 if z is None else z
    dev = ses.dev
    o.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[x, y, zz, 0, 0, 0, 1]], dtype=torch.float32, device=dev), env_ids=ses.env0)
    o.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev), env_ids=ses.env0)


def home(base=(0.0, 0.0, 0.0), put=None):
    """Robot back to the standing pose at `base`, objects parked (or placed: {name: (x, y)})."""
    ses.hand = {s: {"shape": "open", "value": None} for s in ("left", "right")}
    ses.teleport({n: float(v) for n, v in zip(ses.names, HOME_Q)}, h=float(ses.const["pelvis_height_standing"]), base=base)
    for n in OBJ:
        place(n, (put or {}).get(n))
    ses.station = "bench"
    for _ in range(25):
        ses._tick()


def act(**a):
    r = ses.act(a)["outcome"]
    return r


def brief(o, *keys):
    out = {k: o.get(k) for k in ("status", "reason", "steps", "sim_s", "pos_err_mm", "rot_err_deg") if o.get(k) is not None}
    out.update({k: o.get(k) for k in keys})
    return out


def obj_pose(name):
    p, R = ses._obj_pose_b(name)
    return p, R


def rel(name, side):
    R, p = ses._body_b(S.PALM_LINK.format(side=side))
    po, Ro = obj_pose(name)
    return R.T @ (po - p), R.T @ Ro


def slip(r0, r1):
    return {"mm": round(float(np.linalg.norm(r1[0] - r0[0])) * 1e3, 2), "deg": round(math.degrees(float(np.linalg.norm(SES.log_R(r1[1] @ r0[1].T)))), 2)}


def tilt_deg(name):
    return round(math.degrees(math.acos(max(-1.0, min(1.0, float(obj_pose(name)[1][2, 2]))))), 2)


def ready(side, z=1.10):
    y = -0.25 if side == "right" else 0.25
    return act(control="move", hand=side, xyz=[0.10, y, z], yaw_deg=0, pitch_deg=0, roll_deg=0)


def settle_err(side, xyz, H):
    """Hold 0.5 s, then the grasp point's distance from the target and the hand's rotation from the target orientation."""
    act(control="hold", steps=25)
    p, R = ses._hand_meas(side)
    return round(float(np.linalg.norm(p - np.array(xyz))) * 1e3, 2), round(math.degrees(float(np.linalg.norm(SES.log_R(H @ (R @ SES.R_REF.T).T)))), 2)


# ================================================================ tests
def t_c0():
    """The opening of each shape in free air at s = 0 .. 1 (the table spec.APERTURE_TABLE is compared with)."""
    home()
    out = {}
    for shape in S.APERTURE_TABLE:
        rows = {"right": [], "left": []}
        for side in ("right", "left"):
            for i in range(11):
                ses.hand[side] = {"shape": shape, "value": None}
                k, short, moving = ses._drive_fingers(side, ses.shape_goal(side, shape, i * 0.1))
                for _ in range(10):
                    ses._tick()
                rows[side].append(round(ses._opening(side), 4))
            ses._drive_fingers(side, ses.shape_goal(side, "open", 0.0))
        tab = S.APERTURE_TABLE[shape]
        out[shape] = {"measured_right": rows["right"], "measured_left": rows["left"], "spec_table": list(tab),
                      "max_abs_diff_to_spec_mm": round(max(abs(a - b) for a, b in zip(rows["right"], tab)) * 1e3, 2),
                      "max_left_right_diff_mm": round(max(abs(a - b) for a, b in zip(rows["right"], rows["left"])) * 1e3, 2)}
        P("c0", shape, out[shape])
    RES["c0_aperture_tables"] = out


def t_a():
    out = {"targets": "grasp point at 0.30 / 0.45 / 0.62 m beyond the bench front edge, heights 0.90 / 1.00 / 1.20 m, y = -0.25 (right) / +0.25 (left); "
                      "top-down = palm down, fingers forward (yaw pitch roll 0); side = palm facing inwards, thumb up (roll +90 right, -90 left)",
           "error": "after the move and a 0.5 s hold: grasp point distance (mm) and hand rotation (deg) from the target", "rows": []}
    for side in ("right", "left"):
        home()
        y = -0.25 if side == "right" else 0.25
        r0 = ready(side)
        out[f"ready_{side}"] = brief(r0)
        for orient, roll in (("top_down", 0.0), ("side", 90.0 if side == "right" else -90.0)):
            H = SES.euler_H(0, 0, roll)
            for z in (1.20, 1.00, 0.90):
                for beyond in (0.30, 0.45, 0.62):
                    xyz = [FRONT + beyond, y, z]
                    o = act(control="move", hand=side, xyz=xyz, yaw_deg=0, pitch_deg=0, roll_deg=roll)
                    ep, er = settle_err(side, xyz, H)
                    row = {"hand": side, "orient": orient, "beyond_m": beyond, "z": z, "use": "whole", **brief(o), "held_err_mm": ep, "held_rot_err_deg": er,
                           "contact_peak_n": round(o.get("contact_peak_n", 0.0), 1), "hold_force_n": (o.get("pelvis_hold") or {}).get("force_n"),
                           "hold_moment_nm": (o.get("pelvis_hold") or {}).get("moment_nm"), "balance_inside_m": o.get("balance_inside_m"), "message": o["message"]}
                    out["rows"].append(row)
                    P("a", {k: row.get(k) for k in ("hand", "orient", "beyond_m", "z", "status", "reason", "held_err_mm", "held_rot_err_deg", "steps")})
                    if side == "right" and orient == "top_down" and z == 1.00 and beyond == 0.62:
                        snap("reach_062_top_down")
            act(control="move", hand=side, xyz=[FRONT + 0.30, y, 1.10], yaw_deg=0, pitch_deg=0, roll_deg=roll)
        # arm only (waist straight)
        act(control="move", hand=side, xyz=[0.10, y, 1.10], yaw_deg=0, pitch_deg=0, roll_deg=0)
        act(control="posture", lean_deg=0.0, turn_deg=0.0, side_deg=0.0)
        for z in (1.00, 1.20):
            for beyond in (0.10, 0.30, 0.45):
                xyz = [FRONT + beyond, y, z]
                o = act(control="move", hand=side, xyz=xyz, yaw_deg=0, pitch_deg=0, roll_deg=0, use="arm")
                ep, er = settle_err(side, xyz, np.eye(3)) if o["status"] != "refused" else (None, None)
                w = max(abs(math.degrees(ses.q[ses.idx[j]])) for j in S.WAIST_JOINTS)
                row = {"hand": side, "orient": "top_down", "beyond_m": beyond, "z": z, "use": "arm", **brief(o), "held_err_mm": ep, "held_rot_err_deg": er,
                       "largest_waist_angle_deg": round(w, 2), "message": o["message"]}
                out["rows"].append(row)
                P("a arm", {k: row.get(k) for k in ("hand", "beyond_m", "z", "status", "reason", "held_err_mm", "largest_waist_angle_deg")})
        o = act(control="move", hand=side, xyz=[1.30, y, 1.00], yaw_deg=0, pitch_deg=0, roll_deg=0)
        out[f"out_of_reach_{side}"] = {"xyz": [1.30, y, 1.00], **brief(o), "message": o["message"]}
        P("a far", out[f"out_of_reach_{side}"])
    ok = [r for r in out["rows"] if r["status"] == "reached"]
    out["summary"] = {"moves": len(out["rows"]), "reached": len(ok), "max_held_err_mm_of_reached": max((r["held_err_mm"] for r in ok), default=None),
                      "max_held_rot_err_deg_of_reached": max((r["held_rot_err_deg"] for r in ok), default=None),
                      "not_reached": [{k: r.get(k) for k in ("hand", "orient", "beyond_m", "z", "use", "status", "reason")} for r in out["rows"] if r["status"] != "reached"]}
    P("a summary", out["summary"])
    RES["a_move"] = out


def t_c():
    home()
    ready("right", 1.15)                                      # both hands in free air above the bench (at the standing pose curled fingers touch it)
    ready("left", 1.15)
    out = {"rows": [], "no_opening_shapes": {}}
    for side in ("right", "left"):
        for shape in S.APERTURE_TABLE:
            for v in (1.0, 0.5, 0.0, -1.0):
                o = act(control="hand", hand=side, shape=shape, value=v)
                row = {"hand": side, "shape": shape, "value": v, **brief(o, "commanded_opening_m", "measured_opening_m", "fingers_stopped", "fingers_stopped_on_contact")}
                out["rows"].append(row)
                P("c", row)
            act(control="hand", hand=side, shape="open")
        for shape in ("point", "hook", "open"):
            o = act(control="hand", hand=side, shape=shape)
            out["no_opening_shapes"][f"{side}_{shape}"] = brief(o, "fingers_stopped", "message")
            if side == "right" and shape == "point":
                snap("shape_point")
        P("c", side, {k: v["status"] for k, v in out["no_opening_shapes"].items()})
    d = [abs(r["measured_opening_m"] - r["commanded_opening_m"]) for r in out["rows"] if r["commanded_opening_m"] is not None]
    out["max_abs_opening_error_mm"] = round(max(d) * 1e3, 2)
    RES["c_hand"] = out


STAND_BACK, LOW_H = S.BASE_V_DEFAULT_M, 0.96      # the stance the side grasps are made from (see low_stance)
BEYOND = 0.20                       # the bottles stand this far beyond the bench's front edge


def low_stance():
    """Toes 0.14 m from the bench (the body's standing distance: the base control without v_m) and the pelvis lowered to 0.96 m, both
    through the controls.  Standing upright the level side grasp of a bottle standing on the bench is out of reach (test a: side
    orientation at z = 0.90 is refused); 0.14 m keeps the knees (0.222 m in front of the ankles at this height, URDF) clear of the
    bench front."""
    o1 = act(control="base", station="bench", u_m=0.0, v_m=STAND_BACK)
    o2 = act(control="posture", height_m=LOW_H)
    return {"base": brief(o1, "base_err_mm", "message"), "posture": brief(o2, "posture_err", "message")}


def forces(name, side):
    """Contact force on the object (N): from the palm and from each finger of this hand, and from everything that is not a hand."""
    k = ses.onames.index(name)
    out = {g: round(float(np.linalg.norm(ses.mat[ses.cl[(side, g)], k].sum(0))), 1) for g in ("palm",) + S.FINGERS}
    out["not_the_hands"] = round(float(np.linalg.norm(ses._others_on(name))), 1)
    return out


def grasp_side(name, side="right", lift=0.10):
    """Power grasp of an upright bottle from the side (palm facing inwards, thumb up), in the low stance; lifts it by `lift`."""
    b = BOTTLES[name]
    sg = 1.0 if side == "right" else -1.0
    roll = 90.0 * sg
    log = {"stance": low_stance()}
    p = obj_pose(name)[0]
    zg = TOP + max(b["height"] / 2, S.HAND_BELOW_GRASP_POINT_M + 0.004)
    H = SES.euler_H(0, 0, roll)
    # a cylinder of radius r lies (r - 0.035) farther out of the palm and farther along the fingers than the grasp point (spec.GRASP_POINT)
    g = np.array([p[0], p[1], zg]) - H @ SES.R_REF @ ((b["radius"] - S.GRASP_REF_RADIUS_M) * np.array([1.0, 0.0, 1.0]))
    back = H @ SES.R_REF @ np.array([-(S.THUMB_OUT_OPEN_POWER_M + 0.03), 0.0, 0.0])      # away along the palm's normal: the open thumb clears the bottle
    ang = {"yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll}
    log["grasp_point_target"] = [round(float(v), 4) for v in g]
    log["open"] = brief(act(control="hand", hand=side, shape="power", value=1.0))
    log["ready"] = brief(ready(side, 1.10))
    log["above"] = brief(act(control="move", hand=side, xyz=list(g + back + [0, 0, 0.12]), **ang))
    log["pre"] = brief(act(control="move", hand=side, xyz=list(g + back), **ang), "message")
    log["approach"] = brief(act(control="move", hand=side, xyz=list(g), **ang), "message", "contact_peak_n")
    o = act(control="hand", hand=side, shape="power", value=-1.0)
    log["close"] = brief(o, "measured_opening_m", "fingers_stopped_on_contact", "message")
    log["holding_on_bench"] = o["hands"][side]["holding"]
    log["grip_forces_n"] = forces(name, side)
    log["bottle_tilt_after_close_deg"] = tilt_deg(name)
    r0 = rel(name, side)
    up = g + [0, 0, lift]
    o = act(control="move", hand=side, xyz=list(up))
    log["lift"] = brief(o, "message")
    log["lift"]["pelvis_hold"] = o.get("pelvis_hold")
    log["holding_after_lift"] = o["hands"][side]["holding"]
    log["bottle_height_above_bench_mm"] = round((obj_pose(name)[0][2] - b["height"] / 2 - TOP) * 1e3, 1)
    log["slip_lift"] = slip(r0, rel(name, side))
    return log, r0, up, roll, back


def grasp_top(name, shape, side="right", xy=(0.50, -0.25), lift=0.10):
    """Tripod or pinch grasp of the small bottle's neck from above (palm down), standing upright; lifts it by `lift`."""
    b = BOTTLES[name]
    log = {}
    pp, gp = np.array(S.PINCH_POINT_IN_PALM[shape]), np.array(S.GRASP_POINT["right"])
    if side == "left":
        pp, gp = pp * [1, -1, 1], gp * [1, -1, 1]
    off = SES.R_REF @ (pp - gp)                           # pinch point minus grasp point, action frame, palm down
    c = np.array([xy[0], xy[1], TOP + b["height"] - 0.020])
    g = c - off
    log["grasp_point_target"] = [round(float(v), 4) for v in g]
    log["ready"] = brief(ready(side, 1.15))
    log["open"] = brief(act(control="hand", hand=side, shape=shape, value=1.0))
    log["above"] = brief(act(control="move", hand=side, xyz=[g[0], g[1], g[2] + 0.12], yaw_deg=0, pitch_deg=0, roll_deg=0))
    log["down"] = brief(act(control="move", hand=side, xyz=list(g), yaw_deg=0, pitch_deg=0, roll_deg=0), "message", "contact_peak_n")
    o = act(control="hand", hand=side, shape=shape, value=-1.0)
    log["close"] = brief(o, "measured_opening_m", "fingers_stopped_on_contact", "message")
    log["grip_forces_n"] = forces(name, side)
    r0 = rel(name, side)
    o = act(control="move", hand=side, xyz=[g[0], g[1], g[2] + lift])
    log["lift"] = brief(o, "message")
    log["holding_after_lift"] = o["hands"][side]["holding"]
    log["slip_lift"] = slip(r0, rel(name, side))
    return log, r0, g, c


def t_d():
    out = {"objects": BOTTLES, "friction": "finger - glass 0.5 static / 0.4 kinetic (see the file's head)", "stance": low_stance.__doc__, "grasps": {}}
    for side, name in [(sd, nm) for sd in ("right", "left") for nm in BOTTLES]:
        sg = 1.0 if side == "right" else -1.0
        home(put={name: (FRONT + BEYOND, -0.25 * sg)})
        b = BOTTLES[name]
        try:
            log, r0, up, roll, back = grasp_side(name, side)
            if name == "bottle_1000ml":
                snap("power_grasp_1000ml_lifted" + ("" if side == "right" else "_left"))
            o = act(control="press", hand=side, xyz=[0.5, 0.0, 1.0], axis=[0, 0, -1])
            log["press_while_holding"] = brief(o, "message")
            act(control="hold", steps=250)
            log["holding_after_5s"] = ses.holding[side]
            log["slip_hold_5s"] = slip(r0, rel(name, side))
            log["grip_forces_after_5s_n"] = forces(name, side)
            o = act(control="move", hand=side, xyz=list(up + [0, 0.30 * sg, 0]), max_steps=400)
            log["carry_0.30"] = brief(o, "message")
            log["holding_after_carry"] = o["hands"][side]["holding"]
            log["slip_carry"] = slip(r0, rel(name, side))
            p_held = obj_pose(name)[0].copy()
            o = act(control="move", hand=side, xyz=list(up + [0, 0.30 * sg, -0.10 + 0.002]))
            log["lower"] = brief(o, "message", "contact_peak_n", "contact_value")
            log["slip_total_before_release"] = slip(r0, rel(name, side))
            log["release"] = brief(act(control="hand", hand=side, shape="power", value=1.0), "measured_opening_m", "fingers_stopped_on_contact", "finger_contact", "message")
            # away straight up: the open hand's thumb stands beside the bottle on the wrist side, so a retreat along the palm's normal can hook it
            log["retreat_up"] = brief(act(control="move", hand=side, xyz=list(up + [0, 0.30 * sg, 0.06])))
            act(control="hold", steps=25)
            p = obj_pose(name)[0]
            log["set_down"] = {"xy_from_where_it_was_held_mm": round(float(np.linalg.norm(p[:2] - p_held[:2])) * 1e3, 1), "tilt_deg": tilt_deg(name),
                               "height_above_bench_mm": round((p[2] - b["height"] / 2 - TOP) * 1e3, 1)}
            log["dropped"] = bool(log["holding_after_carry"] != name)
        except Exception as e:  # noqa: BLE001
            log = {"error": repr(e)[:300], "trace": traceback.format_exc()[-600:]}
        out["grasps"][f"power_side_{name}" + ("" if side == "right" else "_left")] = log
        P("d", side, name, json.dumps({k: v for k, v in log.items() if k in ("holding_on_bench", "holding_after_lift", "holding_after_5s", "holding_after_carry", "slip_lift", "lift", "lower",
                                                                             "slip_hold_5s", "slip_carry", "set_down", "dropped", "close", "error", "approach", "carry_0.30", "grip_forces_n",
                                                                             "bottle_tilt_after_close_deg", "press_while_holding")}))
    # tripod and pinch grasps of the small bottle from above (standing upright)
    name = "bottle_100ml"
    b = BOTTLES[name]
    for shape in ("tripod", "pinch"):
        home(put={name: (0.50, -0.25)})
        log = {}
        try:
            log, r0, g, c = grasp_top(name, shape)
            if shape == "tripod":
                snap("tripod_100ml_lifted")
            act(control="hold", steps=250)
            log["holding_after_5s"] = ses.holding["right"]
            log["slip_after_5s"] = slip(r0, rel(name, "right"))
            log["bottle_height_above_bench_mm"] = round((obj_pose(name)[0][2] - b["height"] / 2 - TOP) * 1e3, 1)
            log["lower"] = brief(act(control="move", hand="right", xyz=[g[0], g[1], g[2] + 0.002]), "message")
            log["release"] = brief(act(control="hand", hand="right", shape=shape, value=1.0))
            log["up"] = brief(act(control="move", hand="right", xyz=[g[0], g[1], g[2] + 0.12]))
            act(control="hold", steps=25)
            log["set_down"] = {"xy_error_mm": round(float(np.linalg.norm(obj_pose(name)[0][:2] - c[:2])) * 1e3, 1), "tilt_deg": tilt_deg(name)}
        except Exception as e:  # noqa: BLE001
            log["error"] = repr(e)[:300]
        out["grasps"][f"{shape}_top_bottle_100ml"] = log
        P("d", shape, json.dumps({k: v for k, v in log.items() if k in ("down", "close", "grip_forces_n", "lift", "holding_after_lift", "slip_lift", "holding_after_5s", "slip_after_5s",
                                                                        "bottle_height_above_bench_mm", "lower", "set_down", "error")}))
    RES["d_grasp_lift_carry"] = out


def t_f():
    out = {"where": "the robot stands 0.60 m back from the bench line (base control) so that knees and torso meet nothing", "rows": []}
    home()
    out["base_back"] = brief(act(control="base", station="bench", u_m=0.0, v_m=0.60), "base_err_mm", "message")
    for axis, vals in (("height_m", (0.90, 0.65, 0.43, S.PELVIS_STAND_M)), ("lean_deg", (10.0, 30.0, -25.0, 0.0)), ("turn_deg", (30.0, -60.0, 100.0, 0.0)),
                       ("side_deg", (10.0, -20.0, 30.0, 0.0))):
        for v in vals:
            o = act(control="posture", **{axis: v})
            row = {"axis": axis, "value": v, **brief(o, "posture_err", "feet_slip_mm", "balance_inside_m", "message"), "pelvis_hold": o.get("pelvis_hold")}
            out["rows"].append(row)
            P("f", {k: row.get(k) for k in ("axis", "value", "status", "reason", "sim_s", "posture_err", "feet_slip_mm", "balance_inside_m")})
            if axis == "height_m" and v == 0.43:
                snap("squat_043")
    # keep_hands: both hands out in front, then lean / turn / lower with the hands kept in the world
    home(base=(-0.54, 0.0, 0.0))
    ready("right", 1.10)
    ready("left", 1.10)
    o = act(control="move_both", left={"xyz": [0.40, 0.22, 1.05], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0}, right={"xyz": [0.40, -0.22, 1.05], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0})
    out["keep_hands_start"] = brief(o, "message")
    out["keep_hands"] = []
    for kw in ({"lean_deg": 15.0}, {"turn_deg": 20.0}, {"height_m": 0.90}, {"lean_deg": 0.0, "turn_deg": 0.0, "height_m": S.PELVIS_STAND_M}):
        for keep in (True,):
            o = act(control="posture", keep_hands=keep, **kw)
            row = {"command": kw, "keep_hands": keep, **brief(o, "posture_err", "hands_moved_end_mm", "hands_moved_max_mm", "message")}
            out["keep_hands"].append(row)
            P("f keep", row)
    o = act(control="posture", lean_deg=15.0, keep_hands=False)
    out["keep_hands_false_lean_15"] = brief(o, "hands_moved_end_mm", "message")
    act(control="posture", lean_deg=0.0)
    # balance: standing, the centre of mass is nearest the heels; arms raised behind the head plus a backward lean pass the limit
    home(base=(-0.54, 0.0, 0.0))
    up = {"yaw_deg": 0, "pitch_deg": -90, "roll_deg": 0}
    tries = []

    def lean_back(arms):
        o = act(control="posture", lean_deg=-25.0)
        tries.append({"command": {"lean_deg": -25.0}, "arms": arms, **brief(o, "com_xy", "inside_m", "balance_inside_m", "message")})
        P("f tip", tries[-1])
        act(control="posture", lean_deg=0.0)
    lean_back("at the sides (standing pose)")
    ready("right", 1.15)
    o1 = act(control="move", hand="right", xyz=[-0.25, -0.30, 1.75], **up)
    lean_back("right hand up behind the head")
    ready("left", 1.15)
    o2 = act(control="move", hand="left", xyz=[-0.25, 0.30, 1.75], **up)
    lean_back("both hands up behind the head")
    out["would_tip"] = {"right_arm_up_back": brief(o1, "balance_inside_m", "message"), "left_arm_up_back": brief(o2, "balance_inside_m", "message"), "tries": tries}
    RES["f_posture"] = out


def t_k():
    home()
    out = {}
    o = act(control="fingers", hand="left", q={"left_index_PIP": 0.8, "left_index_MCP_FE": 0.4})
    out["fingers"] = brief(o, "max_joint_err_rad", "message")
    o = act(control="hold", steps=10)
    out["hold"] = brief(o, "message")
    o = act(control="actuate", hand="right", tool="pipette", action="draw")
    out["actuate"] = brief(o, "message")
    st = ses.observe()
    out["observe_keys"] = {"top": sorted(st), "hand": sorted(st["hands"]["left"]), "posture": st["posture"], "base": {k: v for k, v in st["base"].items() if k != "stations"},
                           "balance": st["balance"], "pelvis_hold": st["pelvis_hold"], "n_joints": len(st["joints"]["names"])}
    out["standing"] = {"max_abs_joint_error_rad": round(float(np.abs(ses.q - ses.q_cmd).max()), 5),
                       "max_abs_arm_waist_error_rad": round(float(np.abs((ses.q - ses.q_cmd)[ses.gc_ids]).max()), 5),
                       "grasp_points": {s: st["hands"][s]["xyz"] for s in ("left", "right")}, "tucked": ses.tucked()[0], "farthest_x_m": round(ses.tucked()[1], 4)}
    o = act(control="done")
    out["done"] = brief(o, "message")
    o = act(control="hold", steps=1)
    out["after_done"] = brief(o, "message")
    ses.done = False
    P("k", json.dumps(out))
    RES["k_fingers_hold_actuate_done"] = out


def t_b():
    out = {}
    name = "bottle_250ml"
    home(put={name: (FRONT + BEYOND, 0.25)})
    log, r0, up, roll, back = grasp_side(name, side="left")
    out["left_grasp"] = {k: log.get(k) for k in ("stance", "close", "holding_after_lift", "slip_lift", "lift")}
    pL0, RL0 = ses._hand_meas("left")
    ready("right", 1.10)
    rows = []
    for xyz in ([0.62, -0.25, 1.05], [0.45, -0.50, 1.05], [0.70, -0.05, 1.20]):
        w0 = [ses.q[ses.idx[j]] for j in S.WAIST_JOINTS]
        o = act(control="move", hand="right", xyz=xyz, yaw_deg=0, pitch_deg=0, roll_deg=0)
        act(control="hold", steps=25)
        pL, RL = ses._hand_meas("left")
        rows.append({"right_target": xyz, **brief(o, "message"), "waist_change_deg": [round(math.degrees(ses.q[ses.idx[j]] - a), 2) for j, a in zip(S.WAIST_JOINTS, w0)],
                     "left_grasp_point_moved_mm": round(float(np.linalg.norm(pL - pL0)) * 1e3, 2),
                     "left_hand_turned_deg": round(math.degrees(float(np.linalg.norm(SES.log_R(RL @ RL0.T)))), 2), "left_still_holding": ses.holding["left"],
                     "bottle_slip_in_left_hand": slip(r0, rel(name, "left"))})
        P("b", rows[-1])
        if len(rows) == 1:
            snap("left_holds_right_reaches")
    out["rows"] = rows
    # the same reach with the left hand empty: it goes with the torso
    home()
    low_stance()
    ready("left", 1.10)
    ready("right", 1.10)
    pL0 = ses._hand_meas("left")[0].copy()
    o = act(control="move", hand="right", xyz=[0.62, -0.25, 1.05], yaw_deg=0, pitch_deg=0, roll_deg=0)
    out["left_empty"] = {**brief(o), "left_grasp_point_moved_mm": round(float(np.linalg.norm(ses._hand_meas("left")[0] - pL0)) * 1e3, 2)}
    P("b empty", out["left_empty"])
    RES["b_other_hand_keeps_place"] = out


def t_e():
    c = CRATE
    out = {"crate": c, "grip": "both hands take the near wall with the tripod shape from above (palm down, fingers forward), 0.16 m apart; the side walls "
                               "would need the fingers pointing inwards (yaw +-90 deg), which the arms do not reach at this bench (kinematic solve: 6 - 50 mm short)"}
    pp = {s: np.array(S.PINCH_POINT_IN_PALM["tripod"]) * (np.array([1, -1, 1]) if s == "left" else 1) for s in ("left", "right")}
    home(put={"crate": (FRONT + 0.13, 0.0)})
    log = {}
    try:
        log["stance"] = low_stance()
        p0, R0 = obj_pose("crate")
        zc = TOP + c["floor"] + c["wall_h"] - 0.018
        xw = p0[0] - c["depth_x"] / 2 + c["wall_t"] / 2
        cen = {"left": np.array([xw, 0.08, zc]), "right": np.array([xw, -0.08, zc])}
        ang = {"yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0}
        g = {s: cen[s] - SES.R_REF @ (pp[s] - np.array(S.GRASP_POINT[s])) for s in ("left", "right")}

        def both(dz=0.0, dy=0.0, **kw):
            return act(control="move_both", left={"xyz": [g["left"][0], g["left"][1] + dy, g["left"][2] + dz], **ang},
                       right={"xyz": [g["right"][0], g["right"][1] + dy, g["right"][2] + dz], **ang}, **kw)
        ready("right", 1.10)
        ready("left", 1.10)
        for s in ("left", "right"):
            act(control="hand", hand=s, shape="tripod", value=1.0)
        log["above"] = brief(both(dz=0.12), "hands_distance_max_change_mm", "message")
        log["down"] = brief(both(), "hands_distance_max_change_mm", "message", "contact_peak_n")
        for s in ("left", "right"):
            o = act(control="hand", hand=s, shape="tripod", value=-1.0)
            log[f"close_{s}"] = brief(o, "measured_opening_m", "fingers_stopped_on_contact")
            log[f"grip_forces_{s}_n"] = forces("crate", s)
        o = both(dz=0.10)
        log["lift"] = brief(o, "hands_distance_start_m", "hands_distance_max_change_mm", "message")
        log["lift"]["pelvis_hold"] = o.get("pelvis_hold")
        log["holding_after_lift"] = {s: o["hands"][s]["holding"] for s in ("left", "right")}
        p1, R1 = obj_pose("crate")
        log["crate_after_lift"] = {"lifted_mm": round((p1[2] - p0[2]) * 1e3, 1), "tilt_deg": round(math.degrees(float(np.linalg.norm(SES.log_R(R1 @ R0.T)))), 2)}
        snap("crate_lifted")
        act(control="hold", steps=150)
        p1, R1 = obj_pose("crate")
        log["crate_after_3s"] = {"lifted_mm": round((p1[2] - p0[2]) * 1e3, 1), "tilt_deg": round(math.degrees(float(np.linalg.norm(SES.log_R(R1 @ R0.T)))), 2),
                                 "holding": dict(ses.holding)}
        o = both(dz=0.10, dy=0.20, max_steps=400)
        log["carry_0.20"] = brief(o, "hands_distance_max_change_mm", "message")
        log["holding_after_carry"] = {s: o["hands"][s]["holding"] for s in ("left", "right")}
        p1, R1 = obj_pose("crate")
        log["crate_after_carry"] = {"moved_y_mm": round((p1[1] - p0[1]) * 1e3, 1), "height_above_start_mm": round((p1[2] - p0[2]) * 1e3, 1),
                                    "tilt_deg": round(math.degrees(float(np.linalg.norm(SES.log_R(R1 @ R0.T)))), 2)}
        o = both(dz=0.003, dy=0.20)
        log["lower"] = brief(o, "hands_distance_max_change_mm", "message")
        for s in ("left", "right"):
            act(control="hand", hand=s, shape="tripod", value=1.0)
        log["up"] = brief(both(dz=0.12, dy=0.20))
        act(control="hold", steps=25)
        p2, R2 = obj_pose("crate")
        log["set_down"] = {"y_error_mm": round((p2[1] - p0[1] - 0.20) * 1e3, 1), "x_error_mm": round((p2[0] - p0[0]) * 1e3, 1), "tilt_deg": round(math.degrees(float(np.linalg.norm(SES.log_R(R2 @ R0.T)))), 2)}
        log["carried"] = bool(log["holding_after_carry"]["left"] == "crate" and log["holding_after_carry"]["right"] == "crate")
    except Exception as e:  # noqa: BLE001
        log["error"] = repr(e)[:300]
    out["near_wall"] = log
    P("e", json.dumps(log))
    RES["e_move_both_crate"] = out


def t_g():
    out = {"button": BUTTON}
    for side in ("right", "left"):
        rows = []
        home()
        ready(side, 1.15)
        z_top = obj_pose("button")[0][2] + BUTTON["size"][2] / 2
        out["button_top_z"] = round(float(z_top), 4)
        for kw in ({"depth_m": 0.010, "force_n": 20.0}, {"depth_m": 0.012, "force_n": 2.0, "hold_s": 0.5}, {"depth_m": 0.005, "force_n": 20.0}):
            z0 = obj_pose("button")[0][2]
            low = [z0]

            def watch():
                low[0] = min(low[0], float(SES._np(OBJ["button"][0].data.root_link_pose_w)[0, 2]))
            ses.on_step = watch
            o = act(control="press", hand=side, xyz=[BUTTON_XY[0], BUTTON_XY[1], float(z_top)], axis=[0, 0, -1], standoff_m=0.03, **kw)
            ses.on_step = None
            pressed = z0 - low[0]
            row = {"command": kw, **brief(o, "travel_m", "peak_force_n", "force_at_stop_n", "stop", "retracted", "message"), "button_pressed_mm": round(pressed * 1e3, 2),
                   "spring_force_at_deepest_n": round(BUTTON["spring_n_per_m"] * pressed, 2)}
            rows.append(row)
            P("g", side, row)
        out["rows" if side == "right" else "rows_left"] = rows
        # the same press with the hand's orientation given: finger 45 deg below the horizontal; finger pointing away from the axis is refused
        z0 = obj_pose("button")[0][2]
        low = [z0]
        ses.on_step = watch
        kw = {"depth_m": 0.010, "force_n": 20.0, "yaw_deg": 0.0, "pitch_deg": 45.0, "roll_deg": 0.0}
        o = act(control="press", hand=side, xyz=[BUTTON_XY[0], BUTTON_XY[1], float(z_top)], axis=[0, 0, -1], standoff_m=0.03, **kw)
        ses.on_step = None
        pressed = z0 - low[0]
        R = ses._hand_meas(side)[1] @ SES.R_REF.T
        row = {"command": kw, **brief(o, "travel_m", "peak_force_n", "force_at_stop_n", "stop", "retracted", "message"), "button_pressed_mm": round(pressed * 1e3, 2),
               "spring_force_at_deepest_n": round(BUTTON["spring_n_per_m"] * pressed, 2),
               "hand_from_commanded_orientation_deg": round(math.degrees(float(np.linalg.norm(SES.log_R(SES.euler_H(0.0, 45.0, 0.0) @ R.T)))), 2)}
        o = act(control="press", hand=side, xyz=[BUTTON_XY[0], BUTTON_XY[1], float(z_top)], axis=[0, 0, -1], yaw_deg=0.0, pitch_deg=-30.0, roll_deg=0.0)
        out["with_orientation" + ("" if side == "right" else "_left")] = {"finger_45_deg_down": row, "finger_pointing_30_deg_up": brief(o, "message")}
        P("g orientation", side, out["with_orientation" + ("" if side == "right" else "_left")])
        if side == "right":
            snap("after_press")
    # the hold on a rigid face: the bench top, hold_s 1.0 - the held push has to stay near force_n.  The push along the axis is
    # read after every physics step (hold_force_n = its mean over the hold, hold_peak_n = its largest reading).
    rows = []
    for label, xy, axis, f in (("along the face normal", (0.50, -0.20), [0.0, 0.0, -1.0], 5.0), ("along the face normal", (0.50, -0.20), [0.0, 0.0, -1.0], 10.0),
                               ("along the face normal", (0.50, -0.20), [0.0, 0.0, -1.0], 20.0), ("12 deg off the face normal", (0.50, 0.05), [0.2137, 0.0, -0.9769], 5.0)):
        home()
        ready("right", 1.15)
        o = act(control="press", hand="right", xyz=[xy[0], xy[1], TOP], axis=axis, force_n=f, hold_s=1.0)
        rows.append({"face": "bench top", "axis": label, "command": {"force_n": f, "hold_s": 1.0},
                     **brief(o, "stop", "travel_m", "touch_force_n", "peak_force_n", "hold_force_n", "hold_peak_n", "hold_end_n", "hold_tip_moved_mm", "retracted", "message")})
        P("g rigid", rows[-1])
    out["hold_on_rigid_face"] = rows
    RES["g_press"] = out


def t_h():
    out = {}
    name = "bottle_250ml"
    for side in ("right", "left"):
        sg = 1.0 if side == "right" else -1.0
        sfx = "" if side == "right" else "_left"
        home(put={name: (FRONT + BEYOND, -0.25 * sg)})
        log, r0, up, roll, back = grasp_side(name, side, lift=0.18)
        out["grasp" + sfx] = {k: log.get(k) for k in ("close", "holding_after_lift", "slip_lift")}
        rows = []
        for ang in (90.0 * sg, -90.0 * sg, -90.0 * sg, 90.0 * sg):
            o = act(control="turn", hand=side, axis=[1, 0, 0], angle_deg=ang)
            rows.append({"angle_deg": ang, **brief(o, "turned_deg", "wrist_joints_deg", "joints_at_end", "message"), "holding": o["hands"][side]["holding"],
                         "bottle_tilt_deg": tilt_deg(name), "slip": slip(r0, rel(name, side))})
            P("h pour", side, rows[-1])
            if len(rows) == 1 and side == "right":
                snap("pour_tilt_90")
        out["pour_about_x" + sfx] = {"what": "the held 250 ml bottle is turned about the forward axis through the grasp point: 90 deg thumb outwards, back, 90 deg thumb "
                                             "inwards, back (right hand: +90, -90, -90, +90; left hand: the mirrored signs)", "rows": rows}
        # cap gesture: empty hand, palm down, tripod shape, turn about the vertical through the grasp point
        home()
        ready(side, 1.10)
        act(control="hand", hand=side, shape="tripod", value=0.3)
        act(control="move", hand=side, xyz=[0.50, -0.25 * sg, 1.05], yaw_deg=0, pitch_deg=0, roll_deg=0)
        rows = []
        for ang in (180.0 * sg, -360.0 * sg, 180.0 * sg):
            p0 = ses._hand_meas(side)[0].copy()
            o = act(control="turn", hand=side, axis=[0, 0, 1], angle_deg=ang, speed_deg_s=45.0)
            rows.append({"angle_deg": ang, **brief(o, "turned_deg", "wrist_joints_deg", "joints_at_end", "message"),
                         "grasp_point_moved_mm": round(float(np.linalg.norm(ses._hand_meas(side)[0] - p0)) * 1e3, 1)})
            P("h cap", side, rows[-1])
        out["cap_about_vertical" + sfx] = rows
    RES["h_turn"] = out


NEAR_V_M = 0.08                                   # ours: a nearer stance than the standing distance (base v_m), used where a case needs the bench within the
#                                                    hands' reach: the hanging hands of the carry pose end TUCK_X_MAX_M in front of the ankles, 0.02 m before the bench front


def t_j():
    out = {}
    rows = []
    for v in (S.FREE_V_MS, S.HELD_V_MS, 0.05, 0.03, 0.02):
        home()
        ready("right", 1.15)
        o0 = act(control="move", hand="right", xyz=[0.50, -0.25, 1.12], yaw_deg=0, pitch_deg=90, roll_deg=0)
        o = act(control="move", hand="right", xyz=[0.50, -0.25, 0.90], yaw_deg=0, pitch_deg=90, roll_deg=0, speed_m_s=v)
        tip = float(ses._hand_meas("right", ses._tip_pt("right", "middle"))[0][2])
        row = {"approach_speed_ms": v, "above": brief(o0, "message"),
               **brief(o, "speed_m_s", "contact_by", "contact_value", "contact_limit", "contact_peak_n", "est_force_n", "message"),
               "grasp_point_z_at_stop": o["hands"]["right"]["xyz"][2], "middle_fingertip_z_at_stop": round(tip, 4), "bench_top_z": TOP}
        row["force_after_0.5s_n"] = act(control="hold", steps=25)["est_force_n"]
        row["back_up"] = brief(act(control="move", hand="right", xyz=[0.50, -0.25, 1.12], yaw_deg=0, pitch_deg=90, roll_deg=0))
        rows.append(row)
        P("j contact", row)
    out["move_into_bench_top"] = {"what": "straight fingers (pitch 90) driven down onto the bench top; the hand's outside force is read after every physics step "
                                          "and the motion stops at the first reading over the level: contact_value = that reading.  The speed is the move's speed_m_s field "
                                          "(no max_steps given: the cap follows the speed)", "rows": rows}
    o1 = act(control="move_both", left={"xyz": [0.30, 0.25, 1.15]}, right={"xyz": [0.30, -0.25, 1.15]}, speed_m_s=0.05)
    out["move_both_with_speed"] = brief(o1, "message")
    out["speed_out_of_range"] = None
    try:
        act(control="move", hand="right", xyz=[0.30, -0.25, 1.10], speed_m_s=1.0)
    except Exception as e:  # noqa: BLE001
        out["speed_out_of_range"] = repr(e)[:160]
    # the posture contact stop.  At the standing distance the hands stay clear of the bench over a whole backward lean (12-19; at 0.06 m,
    # where this case stood before, the left hand rested against the bench), so the robot first steps nearer: base with v_m NEAR_V_M.
    # There the right hand's "whole" move (the waist helps, the empty left hand goes with the torso) already brings the left hand to the
    # bench front - that move stops on the contact rule - and the backward lean asked next swings the hand further into the bench.
    # (With the right hand raised by its arm alone the left hand hangs 0.885 m high, above the bench top, and the lean meets nothing.)
    home()
    ob = act(control="base", station="bench", u_m=0.0, v_m=NEAR_V_M)
    o0 = ready("right", 1.15)
    left0 = [round(float(v), 4) for v in ses._hand_meas("left")[0]]
    o = act(control="posture", lean_deg=-25.0)
    out["posture_lean_back_at_the_bench"] = {"command": {"lean_deg": -25.0}, "where": f"toes {NEAR_V_M:g} m from the bench (base with v_m {NEAR_V_M:g}), after a whole-body move "
                                             "of the right hand toward (0.10, -0.25, 1.15) palm down, which the left hand, going with the torso, ended at the bench front "
                                             "(see ready)", "base": brief(ob, "base_err_mm", "message"),
                                             "ready": brief(o0, "message"),
                                             "left_grasp_point_before": left0,
                                             **brief(o, "contact_by", "contact_value", "contact_limit", "posture_err", "balance_inside_m", "message"),
                                             "seen_before": "the first run of this case (12-18, contact read once per control step) stopped after 40 steps with "
                                                            "'force grew by 21.8 N on the left hand / forearm'"}
    P("j posture contact", out["posture_lean_back_at_the_bench"])
    act(control="posture", lean_deg=0.0)
    home()
    ready("right", 1.15)
    tries = []
    for xyz, ang in (([-0.40, -0.20, 1.50], {"yaw_deg": 0, "pitch_deg": -90, "roll_deg": 0}), ([-0.25, -0.30, 1.75], {"yaw_deg": 0, "pitch_deg": -90, "roll_deg": 0})):
        o = act(control="move", hand="right", xyz=xyz, **ang)
        tries.append({"xyz": xyz, **ang, **brief(o, "com_xy", "inside_m", "balance_inside_m", "message")})
        P("j balance", tries[-1])
    out["reach_up_and_back"] = tries
    out["balance_stop_on_the_way"] = "not exercised: every goal that breaks the rule is refused before the motion (WOULD_TIP); no test path breaks it only on the way"
    RES["j_contact_balance"] = out


def t_i():
    out = {"profile": {"top_speed_ms": S.BASE_V_MS, "acceleration_ms2": S.BASE_ACC_MS2, "top_yaw_speed_degs": S.BASE_W_DEGS, "yaw_acceleration_degs2": S.BASE_WACC_DEGS2,
                       "lift_m": S.BASE_LIFT_M}}
    ip = ses.bidx["pelvis"]
    peak = [0.0]

    def watch():
        w = SES._np(ses.robot.root_view.get_link_incoming_joint_force()).reshape(-1, len(ses.bodies), 6)[0, ip]
        peak[0] = max(peak[0], float(np.hypot(w[0], w[1])))

    def base(**kw):
        peak[0] = 0.0
        ses.on_step = watch
        o = act(control="base", station="bench", **kw)
        ses.on_step = None
        return o, {"command": kw, **brief(o, "base_err_mm", "base_yaw_err_deg", "u_m", "v_m", "yaw_deg", "held", "message"),
                   "peak_horizontal_hold_force_n": round(peak[0], 1), "pelvis_hold_at_end": o.get("pelvis_hold")}

    def held_row(o, side, name, r1):
        return {"holding": o["hands"][side]["holding"], "slip_since_carry_pose": slip(r1, rel(name, side))}

    home()
    rows = []
    for kw in ({"u_m": 1.0}, {"u_m": 0.0}, {"u_m": 0.3, "yaw_deg": 20.0, "v_m": 0.30}, {"u_m": 0.0, "yaw_deg": 90.0, "v_m": 0.50}, {"u_m": 0.0}):
        rows.append(base(**kw)[1])
        P("i", rows[-1])
    out["empty_hands"] = rows
    out["unknown_station"] = brief(act(control="base", station="nowhere", u_m=0.0), "message")
    out["out_of_range"] = brief(act(control="base", station="bench", u_m=5.0), "message")
    # ---- the 250 ml bottle in a power grasp
    name = "bottle_250ml"
    home(put={name: (FRONT + BEYOND, -0.25)})
    log, r0, up, roll, back = grasp_side(name)
    pw = {"grasp": {k: log.get(k) for k in ("holding_after_lift", "slip_lift")}}
    o = act(control="base", station="bench", u_m=0.5, v_m=STAND_BACK)
    out["arms_not_clear"] = brief(o, "farthest_x_m", "message")
    P("i refuse", out["arms_not_clear"])
    o = act(control="tuck")
    pw["tuck"] = {**brief(o, "arms", "clear_for_base", "farthest_x_m", "message"), "holding": o["hands"]["right"]["holding"], "slip_since_lift": slip(r0, rel(name, "right"))}
    P("i tuck", pw["tuck"])
    r1 = rel(name, "right")
    o, row = base(u_m=0.0, v_m=0.60)                       # back from the bench: the knees of a 0.30 m squat need the room
    pw["back_from_the_bench"] = {**row, **held_row(o, "right", name, r1)}
    rows = []
    for h in (LOW_H - 0.06, LOW_H, LOW_H - 0.30, LOW_H):
        o = act(control="posture", height_m=h)
        rows.append({"height_m": round(h, 4), **brief(o, "posture_err", "feet_slip_mm", "message"), **held_row(o, "right", name, r1), "pelvis_hold": o.get("pelvis_hold")})
        P("i height held", rows[-1])
    pw["posture_height_while_holding"] = rows
    o = act(control="posture", turn_deg=20.0)
    pw["posture_turn_while_holding"] = {**brief(o, "posture_err"), **held_row(o, "right", name, r1)}
    act(control="posture", turn_deg=0.0)
    rows = []
    for kw in ({"u_m": 1.0, "v_m": 0.60}, {"u_m": 0.0, "v_m": 0.60}):
        o, row = base(**kw)
        rows.append({**row, **held_row(o, "right", name, r1)})
        P("i held", rows[-1])
        if kw["u_m"] == 1.0:
            snap("carry_pose_after_relocation")
    pw["base_1m_and_back"] = rows
    rows = []
    for kw in ({"u_m": 0.0, "v_m": 0.60, "yaw_deg": 90.0}, {"u_m": 0.0, "v_m": 0.60}):
        o, row = base(**kw)
        rows.append({**row, **held_row(o, "right", name, r1)})
        P("i held yaw", rows[-1])
    pw["base_yaw_90_and_back"] = rows
    pw["slip_over_everything"] = slip(r1, rel(name, "right"))
    out["with_250ml_power_grasp"] = pw
    # ---- the 100 ml bottle in a tripod grasp from above
    name = "bottle_100ml"
    home(put={name: (0.50, -0.25)})
    tp = {}
    try:
        log, r0, g, c = grasp_top(name, "tripod")
        tp["grasp"] = {k: log.get(k) for k in ("close", "grip_forces_n", "holding_after_lift", "slip_lift")}
        r_lift = rel(name, "right")
        o = act(control="tuck")
        tp["tuck"] = {**brief(o, "arms", "clear_for_base", "farthest_x_m", "message"), "holding": o["hands"]["right"]["holding"], "slip_since_lift": slip(r_lift, rel(name, "right"))}
        r1 = rel(name, "right")
        rows = []
        for kw in ({"u_m": 1.0}, {"u_m": 0.0}):
            o, row = base(**kw)
            rows.append({**row, **held_row(o, "right", name, r1)})
            P("i tripod", rows[-1])
        tp["base_1m_and_back"] = rows
        o = act(control="posture", height_m=S.PELVIS_STAND_M - 0.06)
        tp["posture_height_0.06_while_holding"] = {**brief(o, "posture_err", "message"), **held_row(o, "right", name, r1)}
        act(control="posture", height_m=S.PELVIS_STAND_M)
        tp["slip_over_everything"] = slip(r1, rel(name, "right"))
    except Exception as e:  # noqa: BLE001
        tp["error"] = repr(e)[:300]
    P("i tripod", json.dumps({k: tp.get(k) for k in ("grasp", "tuck", "posture_height_0.06_while_holding", "slip_over_everything", "error")}))
    out["with_100ml_tripod_grasp"] = tp
    out["note"] = ("the pelvis is carried by the virtual hold joints along a speed profile (session.add_pelvis_hold): every link has the velocity of its "
                   "motion, so the fingers carry what they hold.  Before 12-18 the pelvis was placed step by step without velocity and a held bottle "
                   "shifted 22 - 74 mm in the grip over a relocation and was lost on a height change.")
    RES["i_base"] = out


def t_l():
    out = {"carry_pose": {"empty_arm_joints_rad": S.CARRY_ARM_RAD, "holding_grasp_point_x_absy_z_above_pelvis_m": list(S.CARRY_HELD_M), "lift_m": S.TUCK_LIFT_M}}

    def tk(**kw):
        before = {"clear_for_base": ses.tucked()[0], "farthest_x_m": round(ses.tucked()[1], 4)}
        o = act(control="tuck", **kw)
        return o, {"command": kw, "before": before, **brief(o, "arms", "clear_for_base", "farthest_x_m", "message")}
    # 1. already in the carry pose
    home()
    out["already_tucked"] = tk()[1]
    # 2. empty hands: the right hand worked over the bench (the empty left hand went forward with the torso)
    home()
    ready("right", 1.15)
    m = act(control="move", hand="right", xyz=[0.55, -0.25, 0.95], yaw_deg=0, pitch_deg=0, roll_deg=0)
    refused = brief(act(control="base", station="bench", u_m=0.5), "farthest_x_m", "message")
    o, row = tk()
    b = act(control="base", station="bench", u_m=0.5)
    out["empty_from_over_the_bench"] = {"move": brief(m, "message"), "base_before_tuck": refused, "tuck": row, "base_after_tuck": brief(b, "base_err_mm", "message")}
    P("l empty", out["empty_from_over_the_bench"])
    # 3. one hand only, fingers pointing down just above the bench top
    home()
    ready("right", 1.15)
    act(control="move", hand="right", xyz=[0.50, -0.25, 1.12], yaw_deg=0, pitch_deg=90, roll_deg=0)
    m = act(control="move", hand="right", xyz=[0.50, -0.25, 0.98], yaw_deg=0, pitch_deg=90, roll_deg=0)
    o, row = tk(hand="right")
    out["empty_right_fingers_down"] = {"move": brief(m, "message"), "tuck": row, "left_arm_untouched_clear": ses.tucked()[0]}
    P("l empty one", out["empty_right_fingers_down"])
    # 4. a held bottle, from over the bench (side power grasp in the low stance; then with either hand)
    for side, name in (("right", "bottle_250ml"), ("left", "bottle_1000ml")):
        sg = 1.0 if side == "right" else -1.0
        home(put={name: (FRONT + BEYOND, -0.25 * sg)})
        log, r0, up, roll, back = grasp_side(name, side)
        refused = brief(act(control="base", station="bench", u_m=0.5, v_m=STAND_BACK), "farthest_x_m", "message")
        o, row = tk()
        row.update({"holding": o["hands"][side]["holding"], "slip_since_lift": slip(r0, rel(name, side)), "bottle_tilt_deg": tilt_deg(name)})
        b = act(control="base", station="bench", u_m=0.5, v_m=STAND_BACK)
        out["holding_side_grasp_" + name + ("" if side == "right" else "_left")] = {
            "holding_after_lift": log.get("holding_after_lift"), "base_before_tuck": refused, "tuck": row,
            "base_after_tuck": {**brief(b, "base_err_mm", "held", "message"), "holding": b["hands"][side]["holding"]}}
        P("l held", side, out["holding_side_grasp_" + name + ("" if side == "right" else "_left")])
        if side == "right":
            snap("tucked_with_bottle")
    # 5. the 100 ml bottle in a tripod grasp from above (standing upright)
    name = "bottle_100ml"
    home(put={name: (0.50, -0.25)})
    log, r0, g, c = grasp_top(name, "tripod")
    r1 = rel(name, "right")
    o, row = tk()
    row.update({"holding": o["hands"]["right"]["holding"], "slip_since_lift": slip(r1, rel(name, "right")), "bottle_tilt_deg": tilt_deg(name)})
    out["holding_100ml_tripod_from_above"] = {"holding_after_lift": log.get("holding_after_lift"), "tuck": row}
    P("l tripod", out["holding_100ml_tripod_from_above"])
    # 6. where the holding carry pose is out of the arm's reach: a deep squat
    name = "bottle_250ml"
    home(put={name: (FRONT + BEYOND, -0.25)})
    log, r0, up, roll, back = grasp_side(name)
    o, row = tk()
    b = act(control="base", station="bench", u_m=0.0, v_m=0.60)
    rows = []
    for h in (0.80, 0.60, 0.43):
        p = act(control="posture", height_m=h)
        m = act(control="move", hand="right", xyz=[0.30, -0.30, h + 0.20], use="arm")
        o, row = tk()
        rows.append({"height_m": h, "posture": brief(p, "message"), "hand_forward": brief(m, "message"), "tuck": row, "holding": o["hands"]["right"]["holding"]})
        P("l squat", rows[-1])
    out["holding_in_a_squat"] = rows
    RES["l_tuck"] = out


def t_m():
    """Lean from the hips: the range, and the far operating point at the bench.  Runs in its own process (--tests m)."""
    out = {"far_point": {"behind_bench_front_m": 0.733, "above_bench_top_m": FAR_ABOVE, "x": round(FAR_X, 4), "z": round(TOP + FAR_ABOVE, 4), "y": FAR_Y},
           "waist_forward_end_deg": S.POSTURE_WAIST_LEAN_MAX_DEG, "lean_range_deg": list(S.POSTURE["lean_deg"]), "weight_n": round(S.MASS_KG * 9.81, 1)}

    LEANS = [d for d in (30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 85.0, 90.0) if d <= S.POSTURE["lean_deg"][1]]

    def lean(deg, **kw):
        o = act(control="posture", lean_deg=deg, **kw)
        return o, {"lean_deg": deg, **brief(o, "lean", "posture_err", "feet_slip_mm", "balance_inside_m", "message"), "pelvis_hold": o.get("pelvis_hold")}
    # 1. the range with empty hands (arms at the sides), 0.60 m back from the bench
    home()
    bs = act(control="base", station="bench", u_m=0.0, v_m=0.60)
    rows = []
    for deg in LEANS:
        rows.append(lean(deg)[1])
        P("m range", json.dumps(rows[-1])[:420])
    ob = act(control="base", station="bench", u_m=0.0, v_m=0.50)
    o, back = lean(0.0)
    out["range_empty_hands"] = {"base": brief(bs, "message"), "rows": rows, "base_while_leaning_from_the_hips": brief(ob, "message"), "back_upright": back}
    # 2. the range with the 1 l bottle held (side power grasp, tucked)
    name = "bottle_1000ml"
    home(put={name: (FRONT + BEYOND, -0.25)})
    log, r0, up, roll, back_ = grasp_side(name)
    tk = act(control="tuck")
    bs = act(control="base", station="bench", u_m=0.0, v_m=0.60)
    ph = act(control="posture", height_m=S.PELVIS_STAND_M)
    r1 = rel(name, "right")
    rows = []
    for deg in LEANS:
        o, row = lean(deg)
        rows.append({**row, "holding": o["hands"]["right"]["holding"], "slip_since_tuck": slip(r1, rel(name, "right"))})
        P("m range 1l", json.dumps(rows[-1])[:420])
    o, back = lean(0.0)
    out["range_1l_bottle_held"] = {"set_up": {"holding_after_lift": log.get("holding_after_lift"), "tuck": brief(tk, "message"), "base": brief(bs, "message"),
                                              "height": brief(ph, "message")},
                                   "rows": rows, "back_upright": {**back, "holding": o["hands"]["right"]["holding"], "slip_since_tuck": slip(r1, rel(name, "right"))}}
    # 3. the far point, standing at the bench (toes at the standing distance from it)
    zf = TOP + FAR_ABOVE

    def far_press(side, obj, axis, coord, far_x=FAR_X, **kw):
        z0 = float(SES._np(OBJ[obj][0].data.root_link_pose_w)[0, coord])
        ext = [z0, z0]

        def watch():
            v = float(SES._np(OBJ[obj][0].data.root_link_pose_w)[0, coord])
            ext[0], ext[1] = min(ext[0], v), max(ext[1], v)
        ses.on_step = watch
        o = act(control="press", hand=side, xyz=[far_x, FAR_Y[obj], zf], axis=axis, depth_m=0.010, force_n=20.0, standoff_m=0.03, **kw)
        ses.on_step = None
        pressed = max(z0 - ext[0], ext[1] - z0)
        return {"command": {"hand": side, "axis": axis, **kw}, **brief(o, "travel_m", "peak_force_n", "stop", "retracted", "residual_mm", "residual_deg", "balance_inside_m", "message"),
                "key_pressed_mm": round(pressed * 1e3, 2), "spring_force_at_deepest_n": round(BUTTON["spring_n_per_m"] * pressed, 2)}
    yb, yk = FAR_Y["button_far"], FAR_Y["key_panel"]
    def hands(x, z):
        """Both hands, one after the other, with the arm's joints only (so the first hand stays where it was put)."""
        return [brief(act(control="move", hand=sd, xyz=[x, y, z], yaw_deg=0, pitch_deg=0, roll_deg=0, use="arm"), "balance_inside_m", "message") for sd, y in (("right", yb), ("left", yk))]
    out["far_point_method"] = ("the hands are not kept in place (keep_hands with both hands over a 60 deg lean is refused, see keep_hands_case): they are raised to "
                               "z 1.30 m near the body, the lean carries them forward and down over the bench, and deeper leans go in stages (60, 75) with "
                               "the hands moved back up to z 1.20 m between the stages; these moves use the arm only, the presses and the far move the default")
    home()
    kh = {"hands_up": hands(0.10, 1.20), "hands_over_the_bench": hands(0.45, 1.20)}
    kh["lean_60_keep_hands"] = lean(60.0, keep_hands=True)[1]
    out["keep_hands_case"] = kh
    def far_cases(v):
        """The far point's cases with the toes v from the bench front (the action frame goes with the robot: the bench front is then at
        FOOT_X_M[1] + v, the far point 0.733 m behind it)."""
        front = S.FOOT_X_M[1] + v
        fx = front + 0.733
        cases = {}
        for deg in (S.POSTURE_WAIST_LEAN_MAX_DEG, 60.0, 75.0):
            home()
            c = {}
            if v != S.BASE_V_DEFAULT_M:
                c["base"] = brief(act(control="base", station="bench", u_m=0.0, v_m=v), "base_err_mm", "contact_by", "contact_value", "message")
            c.update({"hands_up": hands(0.10, 1.30), "stages": []})
            for d in ([x for x in (60.0, 75.0, 90.0) if x <= deg] or [deg]):
                if c["stages"]:
                    c["stages"][-1]["hands_up_again"] = hands(0.30, 1.20)
                o, row = lean(d)
                c["stages"].append(row)
            c["hands_over_the_bench"] = hands(0.45, 1.20)
            o = ses.observe()
            c["hands_after_lean"] = {sd: o["hands"][sd]["xyz"] for sd in ("right", "left")}
            c["press_down_no_orientation"] = far_press("right", "button_far", [0, 0, -1], 2, far_x=fx)
            c["press_down_finger_60_deg_below_level"] = far_press("right", "button_far", [0, 0, -1], 2, far_x=fx, yaw_deg=0.0, pitch_deg=60.0, roll_deg=0.0)
            o = act(control="move", hand="right", xyz=[front + 0.75, yb, 1.00], yaw_deg=0, pitch_deg=0, roll_deg=0)
            c["move_grasp_point_0.75_deep_1.00_high"] = {**brief(o, "residual_mm", "residual_deg", "balance_inside_m", "message"), "grasp_point": o["hands"]["right"]["xyz"],
                                                          "pelvis_hold": o.get("pelvis_hold")}
            if deg == 60.0 and v == S.BASE_V_DEFAULT_M:
                snap("hip_lean_far_reach")
            c["right_back"] = brief(act(control="move", hand="right", xyz=[0.45, yb, 1.20], yaw_deg=0, pitch_deg=0, roll_deg=0), "message")
            c["press_horizontal_finger_30_deg_below_level"] = far_press("left", "key_panel", [1, 0, 0], 0, far_x=fx, yaw_deg=0.0, pitch_deg=30.0, roll_deg=0.0)
            c["press_horizontal_no_orientation"] = far_press("left", "key_panel", [1, 0, 0], 0, far_x=fx)
            c["left_back"] = brief(act(control="move", hand="left", xyz=[0.45, yk, 1.20], yaw_deg=0, pitch_deg=0, roll_deg=0), "message")
            o, c["back_upright"] = lean(0.0)
            cases[f"lean_{deg:g}"] = c
            for k, val in c.items():
                P("m far", v, deg, k, json.dumps(val)[:300])
        return cases
    out["far_point_at_the_bench"] = far_cases(S.BASE_V_DEFAULT_M)
    # ... and from nearer: base with v_m NEAR_V_M (the hanging hands of the carry pose end TUCK_X_MAX_M in front of the ankles: 0.02 m before the bench front there)
    out["far_point_standing_nearer"] = {"v_m": NEAR_V_M, "cases": far_cases(NEAR_V_M)}
    RES["m_hip_lean"] = out


def hand_force(name, side):
    """Contact force between this hand (palm and fingers) and the object, N."""
    k = ses.onames.index(name)
    return float(np.linalg.norm(sum(ses.mat[ses.cl[(side, g)], k].sum(0) for g in ("palm",) + S.FINGERS)))


def t_n():
    """arc_follow: a gripped bar handle moved along what its joint allows - a door on a hinge, a drawer and a sash on slides."""
    t, off = BAR["thick"], BAR["off"]
    out = {"fixtures": {"bar_handle": BAR, "door": DOOR, "drawer": DRAWER, "sash": SASH,
                        "note": "test props (ours) on real joints; joint friction = a velocity drive to zero with that force / torque limit; they stand in free space, "
                                "the robot is put in front of each; coordinates in the action frame of that place"}}

    def at_bar(bar, ypr):
        H = SES.euler_H(*ypr)
        return np.array(bar) - H @ SES.R_REF @ ((t / 2 - S.GRASP_REF_RADIUS_M) * np.array([1.0, 0.0, 1.0])), H

    def grip(name, side, bar, ypr):
        g, H = at_bar(bar, ypr)
        back = H @ SES.R_REF @ np.array([-0.10, 0.0, 0.0])
        ang = {"yaw_deg": ypr[0], "pitch_deg": ypr[1], "roll_deg": ypr[2]}
        log = {"hand_orientation_deg": ang, "open": brief(act(control="hand", hand=side, shape="open"), "message"), "ready": brief(ready(side, 1.15), "message")}
        log["pre"] = brief(act(control="move", hand=side, xyz=list(g + back), **ang), "message")
        log["approach"] = brief(act(control="move", hand=side, xyz=list(g), speed_m_s=0.05, **ang), "message")
        o = act(control="hand", hand=side, shape="power", value=-1.0)
        log["close"] = brief(o, "fingers_stopped_on_contact", "message")
        log["gripped"], log["holding"] = ses.gripped[side], o["hands"][side]["holding"]
        log["grip_forces_n"] = forces(name, side)
        P("n", name, "grip", json.dumps(log)[:700])
        return log, g

    def run(name, side, steps, coord):
        rows, r0 = [], rel(name, side)
        for label, a in steps:
            pk, st = [0.0], grip_stats(name, side)

            def watch():
                pk[0] = max(pk[0], hand_force(name, side))
                st["step"]()
            ses.on_step = watch
            o = act(**a)
            ses.on_step = None
            rows.append({"step": label, "command": a, **brief(o, "message"), **({"load_n": o["load_n"]} if "load_n" in o else {}), "travel": round(coord(), 4),
                         "peak_hand_force_n": round(pk[0], 1), "slip_in_hand": slip(r0, rel(name, side)), "gripped": ses.gripped[side],
                         "grip_over_the_action": st["out"](), "balance_inside_m": o.get("balance_inside_m")})
            P("n", name, json.dumps(rows[-1])[:460])
        return rows

    def grip_stats(name, side):
        """Over the physics steps of one action: how long the thumb was on the object, how long the state called it gripped, and the
        fewest of the four fingers on it."""
        k, c = ses.onames.index(name), {"n": 0, "thumb": 0, "gripped": 0, "fmin": 4, "first_free": None}

        def step():
            nf = sum(bool(np.linalg.norm(ses.mat[ses.cl[(side, f)], k].sum(0)) > S.TOUCH_N) for f in S.FINGERS[1:])
            c["n"] += 1
            c["thumb"] += bool(np.linalg.norm(ses.mat[ses.cl[(side, "thumb")], k].sum(0)) > S.TOUCH_N)
            c["gripped"] += ses.gripped[side] == name
            c["fmin"] = min(c["fmin"], nf)
            if ses.gripped[side] != name and c["first_free"] is None:
                c["first_free"] = (c["n"], nf)

        def out():
            n = max(c["n"], 1)
            return {"physics_steps": c["n"], "thumb_on_share": round(c["thumb"] / n, 3), "gripped_share": round(c["gripped"] / n, 3), "fingers_on_min": c["fmin"],
                    "first_step_not_gripped": None if c["first_free"] is None else {"physics_step": c["first_free"][0], "fingers_on": c["first_free"][1]}}
        return {"step": step, "out": out}

    def left_open(name, side, coord):
        """Let go by the hand command at the open end: what the state says, and whether the fixture stays where it is left (1 s)."""
        was = ses.gripped[side]
        o = act(control="hand", hand=side, shape="open")
        t0 = coord()
        o2 = act(control="hold", steps=50)
        return {"gripped_before": was, "let_go": brief(o, "message"), "holding_after_let_go": o["hands"][side]["holding"], "gripped_after_let_go": ses.gripped[side],
                "holding_1s_later": o2["hands"][side]["holding"], "travel_at_letting_go": round(t0, 4), "travel_1s_later": round(coord(), 4)}
    # ---- door: left hand, palm to the door, thumb up; the hand turns with the door about the hinge
    home(base=(0.0, ARC_AT["door"], 0.0))
    hx, hy = DOOR["hinge_xy"]
    zc, Rh = DOOR["handle_z"], DOOR["handle_from_hinge"]

    def door_deg():
        Rm = obj_pose("door")[1]
        return -math.degrees(math.atan2(Rm[1, 0], Rm[0, 0]))

    def bar_at(phi):
        a = math.radians(-phi)
        c, s_, ox, oy = math.cos(a), math.sin(a), -(off + t / 2), -Rh
        return [hx + c * ox - s_ * oy, hy + s_ * ox + c * oy, zc], (90.0 - phi, 0.0, -90.0)

    def chord(phi):
        b_, y_ = bar_at(phi)
        g, _ = at_bar(b_, y_)
        return dict(control="move", hand="left", xyz=[round(float(v), 4) for v in g], yaw_deg=y_[0], pitch_deg=0.0, roll_deg=-90.0)
    d = {}
    d["grip"], _ = grip("door", "left", *bar_at(0.0))
    turn = dict(control="turn", hand="left", axis=[0.0, 0.0, 1.0], center=[hx, hy, zc])
    d["by_one_turn_about_the_hinge_axis"] = run("door", "left", [("open", {**turn, "angle_deg": -DOOR["open_deg"]}), ("close", {**turn, "angle_deg": DOOR["open_deg"]}),
                                                                 ("open_again", {**turn, "angle_deg": -DOOR["open_deg"]})], door_deg)
    d["left_open"] = left_open("door", "left", door_deg)
    home(base=(0.0, ARC_AT["door"], 0.0))
    act(control="hold", steps=50)
    a0 = door_deg()
    d["second_way_starts_from_the_open_door_deg"] = round(a0, 2)
    d["grip_2"], _ = grip("door", "left", *bar_at(a0))
    d["by_straight_moves_15_deg_apart"] = run("door", "left", [(f"close_to_{p}", chord(p)) for p in (75, 60, 45, 30, 15, 0)]
                                              + [(f"open_to_{p}", chord(p)) for p in (15, 30, 45, 60, 75, 90)], door_deg)
    d["let_go"] = brief(act(control="hand", hand="left", shape="open"), "message")
    out["door"] = d
    # ---- drawer and sash: right hand, palm to the fixture, fingers down behind the bar; one straight move each way
    for name, c, delta in (("drawer", DRAWER, np.array([-DRAWER["travel"], 0.0, 0.0])), ("sash", SASH, np.array([0.0, 0.0, SASH["travel"]]))):
        home(base=(0.0, ARC_AT[name], 0.0))
        p0 = obj_pose(name)[0].copy()
        e = {}
        e["grip"], g = grip(name, "right", c["handle_xyz"], (0.0, 90.0, 180.0))
        g0 = ses._hand_meas("right")[0].copy()

        def coord(name=name, p0=p0):
            return float(np.linalg.norm(obj_pose(name)[0] - p0))
        there, back_ = [round(float(v), 4) for v in g0 + delta], [round(float(v), 4) for v in g0]
        e["by_one_straight_move"] = run(name, "right", [("open", dict(control="move", hand="right", xyz=there)), ("close", dict(control="move", hand="right", xyz=back_)),
                                                        ("open_again", dict(control="move", hand="right", xyz=there))], coord)
        if e["by_one_straight_move"][-1]["status"] != "reached" and coord() < 0.5 * float(np.linalg.norm(delta)):
            # the grip was lost at the change of direction: same sequence with the hand closed again before each change
            act(control="hand", hand="right", shape="open")
            home(base=(0.0, ARC_AT[name], 0.0))
            act(control="hold", steps=50)
            e["start_of_the_second_sequence_travel"] = round(coord(), 4)
            b2 = np.array(c["handle_xyz"]) + (obj_pose(name)[0] - p0)
            e["grip_2"], g = grip(name, "right", list(b2), (0.0, 90.0, 180.0))
            g1 = ses._hand_meas("right")[0].copy()
            top = [round(float(v), 4) for v in g1 + delta * (1.0 - coord() / float(np.linalg.norm(delta)))]
            again = ("close_hand_again", dict(control="hand", hand="right", shape="power", value=-1.0))
            e["with_the_hand_closed_again_before_each_change_of_direction"] = run(name, "right", [
                ("open", dict(control="move", hand="right", xyz=top)), again, ("close", dict(control="move", hand="right", xyz=[round(float(v), 4) for v in g1])), again,
                ("open_again", dict(control="move", hand="right", xyz=top))], coord)
        e["left_open"] = left_open(name, "right", coord)
        P("n", name, "left_open", json.dumps(e["left_open"])[:400])
        if name == "sash":
            # a loss with no hand command: gripped again at the top, the hand then goes sideways along the bar and off its end
            o = act(control="hand", hand="right", shape="power", value=-1.0)
            t0, st = coord(), grip_stats(name, "right")
            was = {"gripped": ses.gripped["right"], "holding": o["hands"]["right"]["holding"]}
            ses.on_step = st["step"]
            o = act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + [0.0, 0.22, 0.0]), speed_m_s=0.05)
            ses.on_step = None
            k = ses.onames.index(name)
            e["hand_pulled_sideways_off_the_bar_end"] = {
                "before": was, **brief(o, "message"), **({"load_n": o["load_n"]} if "load_n" in o else {}), "holding_after": o["hands"]["right"]["holding"],
                "gripped_after": ses.gripped["right"], "grip_over_the_action": st["out"](), "sash_travel_before": round(t0, 4), "sash_travel_after": round(coord(), 4),
                "forces_after_n": forces(name, "right"),
                "hand_on_sash_after_n": round(float(np.linalg.norm(ses.mat[:, k].sum(0))), 1)}
            P("n sash off", json.dumps(e["hand_pulled_sideways_off_the_bar_end"])[:900])
            act(control="hand", hand="right", shape="open")
        out[name] = e
    RES["n_arc_follow"] = out


def t_o():
    """planar_swirl: the 250 ml bottle held upright in a side power grasp, moved round a 20 mm circle by a sequence of short moves."""
    name, rad, circles = "bottle_250ml", 0.020, 5
    if TOOLS:
        raise RuntimeError("test o needs the bench place of the tool fixtures (beaker, pipette rest): run it in a process without test p")
    home(put={name: (FRONT + BEYOND, -0.25)})
    log, r0, up, roll, back = grasp_side(name)
    out = {"asked": {"radius_m": rad, "circles": circles, "rate_turns_per_s": 1.0}, "grasp": {"holding_after_lift": log.get("holding_after_lift"), "slip_lift": log.get("slip_lift")},
           "held_speed_m_s": S.HELD_V_MS, "rate_the_held_speed_allows_turns_per_s": round(S.HELD_V_MS / (2 * math.pi * rad), 3), "rows": []}
    c0 = ses._hand_meas("right")[0].copy()
    out["bottle_tilt_in_the_hand_after_the_lift_deg"] = tilt_deg(name)
    ori = {"yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll}      # the grasp's orientation, given again in every move of the chain
    for label, n, kw in (("8_moves_per_circle", 8, ori), ("6_moves_per_circle", 6, ori), ("4_moves_per_circle", 4, ori), ("8_moves_per_circle_at_0.06_m_s", 8, {**ori, "speed_m_s": 0.06}),
                         ("8_moves_per_circle_arm_only", 8, {**ori, "use": "arm"}), ("8_moves_per_circle_no_orientation_given", 8, {}),
                         ("8_moves_per_circle_no_orientation_given_again", 8, {})):
        if kw:
            act(control="move", hand="right", xyz=list(c0), **ori)
        act(control="move", hand="right", xyz=list(c0 + [rad, 0.0, 0.0]), **kw)
        r1, pts, stat, tilt0 = rel(name, "right"), [], {}, tilt_deg(name)

        def watch():
            p, R = obj_pose(name)
            pts.append((p[0], p[1], p[2], math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2])))))))
        ses.on_step = watch
        t0, n_steps = ses.sim_t, 0
        for k in range(1, circles * n + 1):
            a = 2 * math.pi * k / n
            o = act(control="move", hand="right", xyz=[float(c0[0] + rad * math.cos(a)), float(c0[1] + rad * math.sin(a)), float(c0[2])], **kw)
            key = o["status"] + ("" if not o.get("reason") else ":" + str(o["reason"]))
            stat[key] = stat.get(key, 0) + 1
            n_steps += o["steps"]
        ses.on_step = None
        T = ses.sim_t - t0
        A = np.array(pts)
        ctr = (A[:, :2].max(0) + A[:, :2].min(0)) / 2
        rr = np.linalg.norm(A[:, :2] - ctr, axis=1)
        ang = np.unwrap(np.arctan2(A[:, 1] - ctr[1], A[:, 0] - ctr[0]))
        turns = float(ang[-1] - ang[0]) / (2 * math.pi)
        row = {"how": label, "moves": circles * n, "outcomes": stat, "control_steps": n_steps, "sim_s": round(T, 2), "turns_made": round(turns, 2), "rate_turns_per_s": round(turns / T, 3),
               "radius_mm": {"mean": round(float(rr.mean()) * 1e3, 1), "min": round(float(rr.min()) * 1e3, 1), "max": round(float(rr.max()) * 1e3, 1)},
               "centre_off_mm": round(float(np.linalg.norm(ctr - (obj_pose(name)[0][:2] - [rad, 0.0]))) * 1e3, 1), "height_change_mm": round(float(np.ptp(A[:, 2])) * 1e3, 2),
               "tilt_deg_before": tilt0, "tilt_deg_max": round(float(A[:, 3].max()), 2), "tilt_deg_after": tilt_deg(name), "slip_in_hand": slip(r1, rel(name, "right")), "holding": ses.holding["right"], "balance_inside_m": o.get("balance_inside_m")}
        out["rows"].append(row)
        P("o", json.dumps(row))
    RES["o_planar_swirl"] = out


def t_p():
    """tool_use: a spatula and a pipette picked from a rest, their tip brought into a beaker, held, the spatula dragged over the bench, put back;
    and the pipette's push button pressed with the thumb while the four fingers hold the pipette."""
    out = {"props": {"spatula": SPATULA, "pipette": PIPETTE, "pipette_rest_height_m": REST_H, "beaker": BEAKER, "pipette_in_stand": PIP_V,
                     "note": "tools lie on a rest block with the handle end overhanging; sizes and masses: see the comment at the fixtures"}}
    bk = BEAKER
    target = np.array([bk["at"][0], bk["at"][1], TOP + bk["height"] - bk["target_below_rim"]])

    def tip_of(name, T):
        p, R = obj_pose(name)
        return p + R @ np.array(T["tip"])

    def tilt(name, T):
        R = obj_pose(name)[1]
        return round(math.degrees(math.acos(max(-1.0, min(1.0, float(-(R @ np.array(T["axis"]))[2]))))), 2)

    def use(name, T, G, do_all=True):
        home()
        p_start, b_start = obj_pose(name)[0].copy(), obj_pose("beaker")[0].copy()
        res, held, r0 = {"grasp": G["what"]}, [], [None]
        a0 = dict(zip(("yaw_deg", "pitch_deg", "roll_deg"), G["ypr"]))
        a1 = dict(zip(("yaw_deg", "pitch_deg", "roll_deg"), G["ypr_down"]))
        g = np.array(TOOL_HOME[name]) + T["pinch"] - SES.euler_H(*G["ypr"]) @ SES.R_REF @ (np.array(G["palm_point"]) - np.array(S.GRASP_POINT["right"]))
        pre, over = g + G["pre"], g + [0.0, 0.0, 0.12]

        def st(o, **kw):
            held.append(ses.gripped["right"])
            return {**brief(o, "message"), "gripped": held[-1], "holding": o["hands"]["right"]["holding"],
                    "slip_in_hand": slip(r0[0], rel(name, "right")) if r0[0] is not None else None, **kw}
        res["ready"] = brief(ready("right", 1.15), "message")
        res["open"] = brief(act(control="hand", hand="right", shape=G["shape"], value=G["open"]), "measured_opening_m", "message")
        res["pre"] = brief(act(control="move", hand="right", xyz=list(pre), **a0), "message")
        res["to_the_tool"] = brief(act(control="move", hand="right", xyz=list(g), speed_m_s=0.05), "message")
        o = act(control="hand", hand="right", shape=G["shape"], value=-1.0)
        res["close"] = {**brief(o, "measured_opening_m", "fingers_stopped_on_contact", "message"), "grip_forces_n": forces(name, "right")}
        r0[0] = rel(name, "right")
        res["lift"] = st(act(control="move", hand="right", xyz=list(over)))
        if not do_all and not res["lift"]["gripped"]:
            return res
        res["tip_down"] = st(act(control="move", hand="right", xyz=G["stage"], **a1), tool_tilt_from_vertical_deg=tilt(name, T))
        res["tip_down"]["tool_tilt_from_vertical_deg"] = tilt(name, T)
        o = act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + target + [0.0, 0.0, 0.08] - tip_of(name, T)))
        res["above_the_beaker"] = st(o)
        o = act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + target - tip_of(name, T)), speed_m_s=0.05)

        def at():
            e = tip_of(name, T) - target
            return {"tip_error_mm": round(float(np.linalg.norm(e)) * 1e3, 2), "tip_error_xyz_mm": [round(float(x) * 1e3, 2) for x in e], "tool_tilt_from_vertical_deg": tilt(name, T),
                    "beaker_moved_mm": round(float(np.linalg.norm(obj_pose("beaker")[0] - b_start)) * 1e3, 2), "scene_force_on_tool_n": round(float(np.linalg.norm(ses._others_on(name))), 2)}
        res["tip_at_the_target"] = st(o, **at())
        res["after_holding_2s"] = st(act(control="hold", steps=100), **at())
        res["out_of_the_beaker"] = st(act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + [0.0, 0.0, 0.12])))
        if G.get("drag") is not None:
            start, way = np.array([0.40, -0.18, TOP]), np.array(G["drag"])
            dg = {"where": "the bench top (epoxy), 30 mm across the blade's face", "start": [round(float(x), 3) for x in start], "direction": G["drag"]}
            dg["above"] = st(act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + start + [0.0, 0.0, 0.02] - tip_of(name, T))))
            n_down = 0
            while float(np.linalg.norm(ses._others_on(name))) < 0.3 and n_down < 20:
                o = act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + [0.0, 0.0, -0.002]), speed_m_s=0.02)
                n_down += 1
            dg["lowered"] = st(o, steps_of_2_mm=n_down, surface_force_n=round(float(np.linalg.norm(ses._others_on(name))), 2), tip_above_surface_mm=round(float(tip_of(name, T)[2] - TOP) * 1e3, 2))
            f, path = [], []

            def watch():
                f.append(float(np.linalg.norm(ses._others_on(name))))
                path.append(tip_of(name, T))
            ses.on_step = watch
            o = act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + 0.03 * way), speed_m_s=0.03)
            ses.on_step = None
            f, path = np.array(f), np.array(path)
            dg["drag"] = st(o, tip_travel_mm=[round(float(x) * 1e3, 2) for x in path[-1] - path[0]], tip_above_surface_mm={"min": round(float(path[:, 2].min() - TOP) * 1e3, 2), "max": round(float(path[:, 2].max() - TOP) * 1e3, 2)},
                            surface_force_n={"mean": round(float(f.mean()), 2), "peak": round(float(f.max()), 2), "share_of_time_in_contact": round(float((f > 0.05).mean()), 2)},
                            tool_tilt_from_vertical_deg=tilt(name, T))
            dg["up"] = st(act(control="move", hand="right", xyz=list(ses._hand_meas("right")[0] + [0.0, 0.0, 0.10])))
            res["drag_on_the_bench"] = dg
        res["back_over_the_rest"] = st(act(control="move", hand="right", xyz=list(over), **a0))
        res["down_to_the_rest"] = st(act(control="move", hand="right", xyz=list(g + [0.0, 0.0, 0.004]), speed_m_s=0.05))
        res["let_go"] = brief(act(control="hand", hand="right", shape=G["shape"], value=G["open"]), "message")
        res["hand_away"] = brief(act(control="move", hand="right", xyz=list(pre)), "message")
        act(control="hold", steps=25)
        p_end = obj_pose(name)[0]
        res["put_back"] = {"tool_from_its_start_mm": round(float(np.linalg.norm(p_end - p_start)) * 1e3, 1), "on_the_rest": bool(abs(p_end[2] - p_start[2]) < 0.004),
                           "tool_level_deg": round(90.0 - tilt(name, T), 2)}
        res["gripped_from_lift_to_rest"] = bool(all(h == name for h in held))
        res["dropped"] = bool(not res["gripped_from_lift_to_rest"])
        for k_, v_ in res.items():
            P("p", name, k_, json.dumps(v_)[:400])
        return res
    out["spatula"] = use("spatula", SPATULA, {
        "what": "lateral (key) grip: palm to the left, thumb up, the hand comes along the tool from its handle end; the thumb pad clamps the blade's handle flat on the side of the bent index finger",
        "shape": "lateral", "open": 1.0, "ypr": (0.0, 0.0, 90.0), "palm_point": LATERAL_POINT_IN_PALM, "pre": np.array([-0.08, 0.0, 0.0]), "ypr_down": (0.0, 90.0, 90.0),
        "stage": [0.40, -0.25, 1.20], "drag": [1.0, 0.0, 0.0]})
    snap("spatula_put_back")
    # ---- the spatula from a rest as low as the lab's.  (1) the lateral grip as above: the hand reaches below the tool
    low = {"rest_height_m": SPATULA_LOW["rest_height"], "prop": SPATULA_LOW}
    home()
    pp, gp = np.array(LATERAL_POINT_IN_PALM), np.array(S.GRASP_POINT["right"])
    lat_g = np.array(TOOL_HOME["spatula_low"]) + [0.0, 0.05, 0.0] - SES.euler_H(-90.0, 0.0, 90.0) @ SES.R_REF @ (pp - gp)
    low["lateral_hand_reaches_below_the_tool_m"] = round(float(pp[1] - gp[1]) + S.HAND_BELOW_GRASP_POINT_M, 4)
    ready("right", 1.15)
    act(control="hand", hand="right", shape="lateral", value=1.0)
    o1 = act(control="move", hand="right", xyz=list(lat_g + [0.0, 0.08, 0.10]), yaw_deg=-90, pitch_deg=0, roll_deg=90)
    o2 = act(control="move", hand="right", xyz=list(lat_g + [0.0, 0.08, 0.0]), speed_m_s=0.05)
    low["lateral_grip_try"] = {"hand": "palm away from the robot's middle, thumb up, fingers along the tool (yaw -90, roll 90), to come along the tool from its handle end",
                               "above": brief(o1, "message"), "down_to_the_tool_height": brief(o2, "message"),
                               "hand_above_its_goal_mm": round(float(ses._hand_meas("right")[0][2] - lat_g[2]) * 1e3, 1)}
    P("p spatula_low lateral", json.dumps(low["lateral_grip_try"])[:600])
    # (2) from above: tripod (thumb against index and middle finger) across the 9 mm width
    low["tripod_from_above"] = use("spatula_low", SPATULA_LOW, {
        "what": "tripod from above, palm down, across the handle's 9 mm width where it overhangs the rest; tip down by rolling the hand 90 deg",
        "shape": "tripod", "open": round(2 * 0.05 / S.aperture_max("tripod") - 1.0, 3), "ypr": (0.0, 0.0, 0.0), "palm_point": S.PINCH_POINT_IN_PALM["tripod"],
        "pre": np.array([0.0, 0.0, 0.12]), "ypr_down": (0.0, 0.0, 90.0), "stage": [0.45, -0.35, 1.25], "drag": [0.0, 1.0, 0.0]})
    out["spatula_from_a_low_rest"] = low
    out["pipette"] = use("pipette", PIPETTE, {
        "what": "tripod from above, palm down, across the handle's 30 mm width where it overhangs the rest; tip down by rolling the hand 90 deg",
        "shape": "tripod", "open": round(2 * 0.07 / S.aperture_max("tripod") - 1.0, 3), "ypr": (0.0, 0.0, 0.0), "palm_point": S.PINCH_POINT_IN_PALM["tripod"],
        "pre": np.array([0.0, 0.0, 0.12]), "ypr_down": (0.0, 0.0, 90.0), "stage": [0.45, -0.35, 1.25]})
    # ---- thumb on the push button: the pipette taken from a stand by the four fingers (palm to the left, thumb up and beside the palm), the
    # thumb then brought over the button and bent down onto it.  Thumb joint targets: inverse kinematics of the URDF thumb to points on the button's axis.
    from scipy.optimize import least_squares
    v = PIP_V
    home(base=(0.0, v["at_y"], 0.0))
    tp = {"stand": "upright on two rails under the handle; right hand, palm to the left, thumb up"}
    hc = np.array([v["xy"][0], v["xy"][1], v["rail_top_above_floor"] + 0.0575 + 0.0005])
    H = SES.euler_H(0.0, 0.0, 90.0)
    g = hc - H @ SES.R_REF @ ((0.014 - S.GRASP_REF_RADIUS_M) * np.array([1.0, 0.0, 1.0]))
    back = H @ SES.R_REF @ np.array([-0.10, 0.0, 0.0])
    ang = dict(yaw_deg=0, pitch_deg=0, roll_deg=90)
    tp["open"] = brief(act(control="hand", hand="right", shape="open"), "message")
    tp["ready"] = brief(ready("right", 1.15), "message")
    tp["pre"] = brief(act(control="move", hand="right", xyz=list(g + back), **ang), "message")
    tp["approach"] = brief(act(control="move", hand="right", xyz=list(g), speed_m_s=0.05, **ang), "message")
    q4 = {f"right_{k}": float(x) for k, x in S.SHAPE_Q["power"]["closed"].items() if "thumb" not in k}
    o = act(control="fingers", hand="right", q=q4)
    tp["close_four_fingers"] = {**brief(o, "fingers_stopped", "message"), "grip_forces_n": forces("pipette_v", "right")}
    r0 = rel("pipette_v", "right")
    o = act(control="move", hand="right", xyz=list(g + [0.0, 0.0, 0.05]))
    tp["lift"] = {**brief(o, "message"), "holding_reads": o["hands"]["right"]["holding"], "slip_in_hand": slip(r0, rel("pipette_v", "right")),
                  "off_the_stand_mm": round(float(obj_pose("pipette_v")[0][2] - hc[2]) * 1e3, 1), "grip_forces_n": forces("pipette_v", "right")}
    palm = S.PALM_LINK.format(side="right")
    tj = [j for j in S.SPEC.finger_joints["right"] if "thumb" in j]
    lim = np.array([S.SPEC.finger_joints["right"][j] for j in tj])

    def tip(q):
        Tm = ses.M.fk({j: float(x) for j, x in zip(tj, q)}, links=["right_thumb_fingertip", palm])
        Rp, pq = Tm[palm]
        return Rp[0].T @ (Tm["right_thumb_fingertip"][1][0] - pq[0])

    def pressed():
        pb, Rb = obj_pose("pipette_v")
        return round((0.071 - float((Rb.T @ (obj_pose("plunger")[0] - pb))[2])) * 1e3, 2)

    def thumb_row(o, **kw):
        k = ses.onames.index("plunger")
        k2 = ses.onames.index("pipette_v")
        return {**brief(o, "fingers_stopped", "message"), "button_pressed_mm": pressed(), "thumb_force_on_button_n": round(float(np.linalg.norm(ses.mat[ses.cl[("right", "thumb")], k].sum(0))), 2),
                "thumb_force_on_pipette_body_n": round(float(np.linalg.norm(ses.mat[ses.cl[("right", "thumb")], k2].sum(0))), 2),
                "pipette_slip_in_hand": slip(r0, rel("pipette_v", "right")), "pipette_tilt_deg": tilt_deg("pipette_v"), **kw}
    Rp, pq = ses._body_b(palm)
    pb, Rb = obj_pose("plunger")
    top = Rp.T @ (pb + Rb @ np.array([0.0, 0.0, v["plunger"]["size"][2] / 2]) - pq)
    ax = Rp.T @ Rb @ np.array([0.0, 0.0, 1.0])
    tp["button_top_in_palm_frame_m"] = [round(float(x), 4) for x in top]
    rng = np.random.default_rng(0)
    Q = lim[:, 0] + rng.random((3000, 5)) * (lim[:, 1] - lim[:, 0])
    Pt = np.array([tip(q) for q in Q])
    q = Q[int(np.argmin(np.linalg.norm(Pt - (top + ax * 0.03), axis=1)))]
    rows = []
    for d in (0.030, 0.020, 0.012, 0.006, 0.0, -0.004, -0.008, -0.012, -0.016, 0.020):
        r = least_squares(lambda x: tip(x) - (top + ax * d), q, bounds=(lim[:, 0], lim[:, 1]))
        q = r.x
        o = act(control="fingers", hand="right", q={j: float(x) for j, x in zip(tj, q)})
        rows.append(thumb_row(o, thumb_tip_frame_above_button_top_mm=round(d * 1e3, 1), ik_error_mm=round(float(np.linalg.norm(r.fun)) * 1e3, 2), thumb_q_deg=[round(math.degrees(x), 1) for x in q]))
        P("p thumb", json.dumps({k_: v_ for k_, v_ in rows[-1].items() if k_ not in ("sim_s", "steps")})[:560])
    tp["thumb_steps"] = rows
    tp["most_pressed_mm"] = max(r["button_pressed_mm"] for r in rows)
    tp["released_mm"] = rows[-1]["button_pressed_mm"]
    try:                # the same button pressed by the OTHER hand's index finger (control press) while this hand holds the pipette in a full power grip
        oh = {}
        o = act(control="hand", hand="right", shape="power", value=-1.0)
        oh["full_power_grip"] = {**brief(o, "message"), "holding": o["hands"]["right"]["holding"], "grip_forces_n": forces("pipette_v", "right")}
        o = act(control="move", hand="right", xyz=[0.40, -0.10, float(ses._hand_meas("right")[0][2])])
        oh["to_the_middle"] = {**brief(o, "message"), "holding": o["hands"]["right"]["holding"]}
        r1 = rel("pipette_v", "right")
        oh["left_ready"] = brief(ready("left", 1.30), "message")
        pb, Rb = obj_pose("plunger")
        topw = pb + Rb @ np.array([0.0, 0.0, v["plunger"]["size"][2] / 2])
        oh["pipette_tilt_deg"] = tilt_deg("pipette_v")
        mx = [0.0]

        def watch():
            mx[0] = max(mx[0], pressed())
        ses.on_step = watch
        o = act(control="press", hand="left", xyz=[float(x) for x in topw], axis=[0, 0, -1], standoff_m=0.03, depth_m=0.012, force_n=10.0)
        ses.on_step = None
        oh["press"] = {**brief(o, "travel_m", "peak_force_n", "stop", "retracted", "message"), "holding": o["hands"]["right"]["holding"],
                       "button_pressed_most_mm": mx[0], "button_after_mm": pressed()}
        oh["pipette_slip_in_hand"] = slip(r1, rel("pipette_v", "right"))
        tp["by_the_other_hands_index_finger"] = oh
    except Exception as e:  # noqa: BLE001 - a try that is allowed to fail; the failure is the result
        oh["error"] = f"{type(e).__name__}: {e}"[:300]
        tp["by_the_other_hands_index_finger"] = oh
    for k_, v_ in tp.items():
        if k_ != "thumb_steps":
            P("p thumb", k_, json.dumps(v_)[:420])
    out["thumb_on_the_push_button"] = tp
    RES["p_tool_use"] = out


def t_x():
    exec(compile(open(args.probe).read(), args.probe, "exec"), globals())


TESTS = {"x": t_x, "c0": t_c0, "a": t_a, "c": t_c, "d": t_d, "f": t_f, "k": t_k, "b": t_b, "e": t_e, "g": t_g, "h": t_h, "j": t_j, "i": t_i, "l": t_l, "m": t_m, "n": t_n, "o": t_o, "p": t_p}
try:
    t_all = time.time()
    sim, ses, OBJ, CAM = build()
    HOME_Q = ses.q_cmd.copy()
    RES.pop("x_probe", None)
    RES.pop("x_probe_hold1", None)
    RES.pop("x_probe_base", None)                 # a probe of the pelvis hold before 12-18 (placed without velocity): no longer the code
    RES["setup"] = {"pelvis_hold": {"joints": list(SES.HOLD_JOINTS), "virtual_links": list(SES.HOLD_LINKS), "link_mass_kg": S.HOLD_LINK_MASS_KG,
                                    "slide_stiffness_n_m": S.HOLD_K_N_M, "slide_damping_ns_m": S.HOLD_D_NS_M, "turn_stiffness_nm_rad": S.HOLD_TURN_K_NM_RAD,
                                    "turn_damping_nms_rad": S.HOLD_TURN_D_NMS_RAD, "n_joints_in_sim": len(ses.names), "n_bodies_in_sim": len(ses.bodies)},
                    "physics_dt_s": S.PHYSICS_DT_S, "control_dt_s": S.CONTROL_DT_S, "device": args.device, "bench": {"top": TOP, "depth": 0.75, "width": 1.5, "front_x": round(FRONT, 4)},
                    "self_collision_hands": S.HAND_SELF_COLLISION, "hand_armature": S.HAND_ARMATURE, "gravity_comp": S.GRAVITY_COMP,
                    "contact_links_watched": len(ses.watch), "objects": {n: round(m, 4) for n, m in ses.omass.items()}, "robot_mass_kg": round(float(ses.mass.sum()), 3)}
    P("setup", json.dumps(RES["setup"]))
    snap("standing_at_bench")
    for t in args.tests.split(","):
        t0 = time.time()
        try:
            TESTS[t]()
        except Exception:  # noqa: BLE001
            RES[f"{t}_FAILED"] = traceback.format_exc()[-1500:]
            P(t, "FAILED", RES[f"{t}_FAILED"])
        else:
            RES.pop(f"{t}_FAILED", None)
        RES.setdefault("wall_s", {})[t] = round(time.time() - t0, 1)
        json.dump(RES, open(OUT, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        P(t, "done in", RES["wall_s"][t], "s")
    P("ALL DONE", round(time.time() - t_all, 1), "s")
except Exception:  # noqa: BLE001
    traceback.print_exc()
    P("FAILED")
finally:
    app.close()
