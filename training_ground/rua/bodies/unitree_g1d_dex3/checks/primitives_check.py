"""Check of the primitives of the Unitree G1-D + Dex3-1 body (session.py) on a small test scene, physics running (PhysX CPU, 1/120 s).

Scene: floor; a solid bench box (top 0.857 m, 0.75 m deep, 1.5 m wide), the robot's chassis front 0.06 m from the bench front face; one
station line "bench" along that front.  Test objects (cylinders with the real diameter, height and empty mass of three lab bottles from
the build's labware index, chemsim_labware/labware_index.json of pt1214_c16d): DURAN GL45 100 mL (56 mm x 100 mm, 0.129 kg), 500 mL
(86 mm x 176 mm, 0.330 kg), 1000 mL (101 mm x 225 mm, 0.481 kg).  Friction: the build's material table (phys1214_materials.json):
borosilicate glass 0.75 / 0.40 combine "min", epoxy worktop 0.50 / 0.42 "min"; the robot's links have no material = PhysX default
0.5 / 0.5 "average", so hand - glass comes out as 0.5 static / 0.4 dynamic, as in the build for every link without a pad material.
Test props (ours): a tray box 0.30 x 0.16 x 0.05 m, 1.0 kg, friction as the bench, on a riser block 0.055 m high; a second riser 0.20 m
to the left; a button = a plate 40 x 40 x 10 mm, 20 g, on a vertical prismatic joint with a 400 N/m spring (12 mm travel).

Sections a..k as the task lists them; each writes its part of checks/primitives_result.json.
Run: python primitives_check.py --headless --device cpu [--sections a,c,d]
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--sections", default="a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q,r,s,t,u")
ap.add_argument("--out", default="primitives_result.json")
ap.add_argument("--sash", default="", help="heavy: the sash without its counterweight (gravity on, 30 N friction); the result goes to q_arc_follow['sash_heavy']")
ap.add_argument("--snap", action="store_true", help="write checks/prim_poses_<name>.json at four moments (input of render_primitives.py)")
ap.add_argument("--base-mode", default="", help="glide | drive | relocate: overrides spec.BASE_MODE for sections i and m (the result goes to i_base_<mode> / m_base_hold_<mode>)")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..")))
from rua.bodies.unitree_g1d_dex3 import kin as KM  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import session as SES  # noqa: E402
from rua.bodies.unitree_g1d_dex3 import spec as S  # noqa: E402
SPEC_BASE_MODE = S.BASE_MODE                                       # the mode the body ships with

T0 = time.monotonic()
OUT = os.path.join(HERE, args.out)
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
R.setdefault("errors", {})
SECS = args.sections.split(",")

BENCH_TOP, BENCH_DEPTH, BENCH_WIDTH, GAP = 0.857, 0.75, 1.5, 0.06
XB = S.CHASSIS_FRONT_X_M + GAP                                      # bench front face, world x (the robot starts at the origin)
BOTTLES = {"bottle_small": dict(radius=0.028, height=0.100, mass=0.12931, source="labware.duran_gl45_100ml_clear"),
           "bottle_typical": dict(radius=0.043, height=0.176, mass=0.33041, source="labware.duran_gl45_500ml_clear"),
           "bottle_large": dict(radius=0.0505, height=0.225, mass=0.4809, source="labware.duran_gl45_1000ml_clear")}
GLASS = dict(static=0.75, dynamic=0.40, combine="min")
EPOXY = dict(static=0.50, dynamic=0.42, combine="min")
TRAY = dict(size=(0.16, 0.30, 0.05), mass=1.0)
RISER_H = 0.055
# the crate (ours, a test prop, no product): an open box 0.20 x 0.30 x 0.10 m of 6 mm plates, 1.0 kg; the hands close on its two end walls
CRATE = dict(outer=(0.20, 0.30, 0.10), wall=0.006, mass=1.0)
CRATE_PARTS = {"base": ((0.20, 0.30, 0.006), (0.0, 0.0, -0.047)), "end_l": ((0.20, 0.006, 0.094), (0.0, 0.147, 0.003)), "end_r": ((0.20, 0.006, 0.094), (0.0, -0.147, 0.003)),
               "side_f": ((0.006, 0.288, 0.094), (0.097, 0.0, 0.003)), "side_b": ((0.006, 0.288, 0.094), (-0.097, 0.0, 0.003))}     # (size, centre) in the crate's frame
CRATE_PARK = (-2.0, 1.2, 0.05 + 0.002)                               # on the floor, away from everything, outside its own section
BUTTON = dict(size=(0.04, 0.04, 0.01), mass=0.02, k=400.0, damping=4.0, travel=0.012, top=BENCH_TOP + 0.04)
READY_X, READY_Y = XB + 0.10, 0.22                                   # the "ready" pose of a hand: above the bench, 0.10 m behind its front edge
PARK = {"bottle_small": (XB + 0.64, -0.62), "bottle_typical": (XB + 0.64, -0.42), "bottle_large": (XB + 0.64, 0.64), "tray": (XB + 0.62, 0.38)}


def log(m):
    print(f"[prim] {time.monotonic() - T0:7.1f} {m}", flush=True)


def flush():
    json.dump(R, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)


def t(v):
    return v.torch if hasattr(v, "torch") else v


# ---- round 3 test props (ours, no product, unless a source is named).  The three fixtures stand beside the bench on the robot's line.
HANDLE = dict(bar_diameter=0.025, standoff=0.04, bar_length=0.18)   # a round bar on two posts, its surface 0.04 m off the panel
DOOR = dict(width=0.30, height=0.40, thickness=0.018, mass=1.5, hinge_xy=(0.78, 1.50), handle_from_hinge=0.285, handle_z=1.05, friction_nm=0.3,
            range_deg=(0.0, 90.0), robot_y=1.60, note="vertical hinge at the door's right end (seen from the robot); it opens towards the robot")
DRAWER = dict(front=(0.30, 0.30), thickness=0.018, mass=2.0, front_xy=(0.80, -1.60), handle_z=1.05, travel=0.30, friction_n=5.0, robot_y=-1.40,
              note="a drawer front on a slide along x, pulled towards the robot; vertical bar handle")
SASH = dict(panel=(0.60, 0.50), thickness=0.010, mass=2.0, front_xy=(0.66, 3.00), handle_z=(0.94, 1.40), travel=0.46, friction_n=10.0, counterbalanced=True,
            robot_y=3.20, note="a panel on a vertical slide with a horizontal bar handle; counterbalanced = gravity off on the panel (what a sash weight does)")
if args.sash == "heavy":
    SASH.update(counterbalanced=False, friction_n=30.0, note=SASH["note"] + "; HEAVY variant: gravity on, friction 30 N holds the 19.6 N panel")
PIPETTE = dict(source="tool.eppendorf_research_plus_1000ul: mass and centre of mass from phys1214_lwmass.json (evidence 'assumed' there); shape = the asset's own cylinders "
                      "and boxes (chemlab_embodied/assets/eppendorf_research_plus_1000ul.usda), its 12-piece tip cone as 3 cylinders; no entry in phys1214_lwsize.json",
               mass=0.081, com=(0.0, 0.000874, 0.212118), length=0.304, handle=(0.03, 0.026, 0.115),
               parts=[("cyl", 0.0012, 0.024, "Z", (0, 0, 0.012)), ("cyl", 0.0023, 0.024, "Z", (0, 0, 0.036)), ("cyl", 0.0035, 0.032, "Z", (0, 0, 0.064)),
                      ("cyl", 0.006, 0.082, "Z", (0, 0, 0.121)), ("box", (0.03, 0.026, 0.115), (0, 0, 0.2195)), ("box", (0.026, 0.02, 0.008), (0, 0.023, 0.261)),
                      ("cyl", 0.007, 0.027, "Z", (0, 0, 0.2905))])
SPATULA = dict(source="labware.bochem_spatula_3340: footprint 0.15 x 0.009 m and z_max 0.0035 m from phys1214_lwsize.json, mass 0.00855 kg from phys1214_lwmass.json; "
                      "modelled as a uniform strip (the table's centre of mass is 5 mm off the middle)", size=(0.009, 0.15, 0.0035), mass=0.00855)
BEAKER = dict(source="labutopia.beaker_250ml: inner wall radius 0.03575 m, height 0.095 m (phys1214_lwsize.json r_wall_m, z_max_m); a fixed ring of 12 wall plates and a base",
              inner_radius=0.03575, height=0.095, wall=0.003, segments=12)
STAND = dict(kind="fork", height=0.170, slot=0.018, prong=(0.07, 0.012, 0.005), base=(0.10, 0.10, 0.006), post=(0.012, 0.012),
             note="ours, a test prop: a pipette stand - two prongs 0.170 m above the bench, open towards the robot; the handle's underside rests on them, the shaft hangs between them")
HOLDER = dict(kind="pocket", slot=(0.005, 0.011), slot_height=0.015, mouth=(0.008, 0.014), height=0.060, wall=0.004,
              note="ours, a test prop: a spatula holder - a pocket 0.060 m deep in which the spatula stands on its end; the lowest 15 mm fit the blade, above that it is 8 x 14 mm")
FLOOR_PARK = {"pipette": (-2.0, 0.6, 0.03), "spatula": (-2.0, 0.3, 0.004), "beaker": (-2.0, 0.0, 0.0), "stand": (-2.3, 0.6, 0.0), "holder": (-2.3, 0.3, 0.0)}
KINEMATIC = ("riser0", "riser1", "beaker", "stand", "holder")
PARTS = {}


def mat(m):
    return sim_utils.RigidBodyMaterialCfg(static_friction=m["static"], dynamic_friction=m["dynamic"], restitution=0.0, friction_combine_mode=m["combine"])


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=S.DT, device="cpu"))
    floor = sim_utils.CuboidCfg(size=(20.0, 20.0, 0.2), collision_props=sim_utils.CollisionPropertiesCfg(),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)))
    floor.func("/World/Floor", floor, translation=(0.0, 0.0, -0.1))
    bench = sim_utils.CuboidCfg(size=(BENCH_DEPTH, BENCH_WIDTH, BENCH_TOP), collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=mat(EPOXY),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.75, 0.75, 0.72)))
    bench.func("/World/Bench", bench, translation=(XB + BENCH_DEPTH / 2, 0.0, BENCH_TOP / 2))
    rprops = sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=2, max_depenetration_velocity=1.0)
    objs = {}
    for n, b in BOTTLES.items():
        cfg = sim_utils.CylinderCfg(radius=b["radius"], height=b["height"], axis="Z", rigid_props=rprops, mass_props=sim_utils.MassPropertiesCfg(mass=b["mass"]),
                                    collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=mat(GLASS), activate_contact_sensors=True,
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.15)))
        objs[n] = RigidObject(RigidObjectCfg(prim_path=f"/World/{n}", spawn=cfg,
                                             init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK[n][0], PARK[n][1], BENCH_TOP + b["height"] / 2 + 0.002))))
    cfg = sim_utils.CuboidCfg(size=TRAY["size"], rigid_props=rprops, mass_props=sim_utils.MassPropertiesCfg(mass=TRAY["mass"]),
                              collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=mat(EPOXY), activate_contact_sensors=True,
                              visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.4, 0.7)))
    objs["tray"] = RigidObject(RigidObjectCfg(prim_path="/World/tray", spawn=cfg,
                                              init_state=RigidObjectCfg.InitialStateCfg(pos=(PARK["tray"][0], PARK["tray"][1], BENCH_TOP + 0.027))))
    TRAY_X = XB + 0.05 + TRAY["size"][0] / 2                           # tray centre x when it stands on a riser (front face 0.05 m behind the bench edge)
    RISER_PARK = [(XB + 0.68, -0.15), (XB + 0.68, 0.05)]                # the risers are kinematic blocks, parked at the back of the bench outside section e
    for k in range(2):
        rz = sim_utils.CuboidCfg(size=(TRAY["size"][0], 0.08, RISER_H), collision_props=sim_utils.CollisionPropertiesCfg(), physics_material=mat(EPOXY),
                                 rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                                 visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4)))
        objs[f"riser{k}"] = RigidObject(RigidObjectCfg(prim_path=f"/World/Riser{k}", spawn=rz,
                                                       init_state=RigidObjectCfg.InitialStateCfg(pos=(RISER_PARK[k][0], RISER_PARK[k][1], BENCH_TOP + RISER_H / 2))))
    # the button: a plate on a prismatic joint (world - plate), spring = the joint's position drive
    BTN_XY = (XB + 0.40, -0.30)                                         # behind the strip the bottle and tray tests use
    cfg = sim_utils.CuboidCfg(size=BUTTON["size"], rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, disable_gravity=True),
                              mass_props=sim_utils.MassPropertiesCfg(mass=BUTTON["mass"]), collision_props=sim_utils.CollisionPropertiesCfg(),
                              activate_contact_sensors=True, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)))
    objs["button"] = RigidObject(RigidObjectCfg(prim_path="/World/button", spawn=cfg,
                                                init_state=RigidObjectCfg.InitialStateCfg(pos=(BTN_XY[0], BTN_XY[1], BUTTON["top"] - BUTTON["size"][2] / 2))))
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    stage = sim.stage if hasattr(sim, "stage") else __import__("omni.usd").usd.get_context().get_stage()
    # the crate: one rigid body of five box colliders
    xf = UsdGeom.Xform.Define(stage, "/World/crate")
    xf.AddTranslateOp().Set(Gf.Vec3d(*CRATE_PARK))
    xf.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
    xf.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
    cp = xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(cp)
    UsdPhysics.MassAPI.Apply(cp).CreateMassAttr(CRATE["mass"])
    for api in ("PhysxRigidBodyAPI", "PhysxContactReportAPI"):
        cp.AddAppliedSchema(api)
    cp.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
    cp.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(2)
    cp.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(1.0)
    cp.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    cm = mat(EPOXY)
    cm.func("/World/crate_material", cm)
    for pn, (size, off) in CRATE_PARTS.items():
        cube = UsdGeom.Cube.Define(stage, f"/World/crate/{pn}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*off))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        sim_utils.bind_physics_material(f"/World/crate/{pn}", "/World/crate_material")
    objs["crate"] = RigidObject(RigidObjectCfg(prim_path="/World/crate", spawn=None, init_state=RigidObjectCfg.InitialStateCfg(pos=CRATE_PARK)))
    jp = UsdPhysics.PrismaticJoint.Define(stage, "/World/button_joint")
    jp.CreateAxisAttr("Z")
    jp.CreateBody1Rel().SetTargets(["/World/button"])
    jp.CreateLocalPos0Attr(Gf.Vec3f(BTN_XY[0], BTN_XY[1], BUTTON["top"] - BUTTON["size"][2] / 2))
    jp.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    jp.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    jp.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    jp.CreateLowerLimitAttr(-BUTTON["travel"])
    jp.CreateUpperLimitAttr(0.0)
    drv = UsdPhysics.DriveAPI.Apply(jp.GetPrim(), "linear")
    drv.CreateTypeAttr("force")
    drv.CreateStiffnessAttr(BUTTON["k"])
    drv.CreateDampingAttr(BUTTON["damping"])
    drv.CreateTargetPositionAttr(0.0)

    def body(path, pos, parts, mass=None, kinematic=False, gravity=True, com=None):
        """One rigid body of box / cylinder / capsule colliders: ("box", size, centre[, yaw_deg]) | ("cyl" | "cap", radius, height, axis, centre)."""
        PARTS[path.split("/")[-1]] = parts
        x_ = UsdGeom.Xform.Define(stage, path)
        x_.AddTranslateOp().Set(Gf.Vec3d(*pos))
        x_.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
        x_.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
        bp_ = x_.GetPrim()
        rb = UsdPhysics.RigidBodyAPI.Apply(bp_)
        if kinematic:
            rb.CreateKinematicEnabledAttr(True)
        if mass is not None:
            ma = UsdPhysics.MassAPI.Apply(bp_)
            ma.CreateMassAttr(mass)
            if com is not None:
                ma.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        for api in ("PhysxRigidBodyAPI", "PhysxContactReportAPI"):
            bp_.AddAppliedSchema(api)
        bp_.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(16)
        bp_.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(2)
        bp_.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(1.0)
        bp_.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
        if not gravity:
            bp_.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(True)
        for i_, pt_ in enumerate(parts):
            pp_ = f"{path}/part{i_}"
            if pt_[0] == "box":
                g_ = UsdGeom.Cube.Define(stage, pp_)
                g_.CreateSizeAttr(1.0)
                g_.AddTranslateOp().Set(Gf.Vec3d(*pt_[2]))
                if len(pt_) > 3:
                    g_.AddRotateZOp().Set(float(pt_[3]))
                g_.AddScaleOp().Set(Gf.Vec3f(*pt_[1]))
            else:
                g_ = (UsdGeom.Cylinder if pt_[0] == "cyl" else UsdGeom.Capsule).Define(stage, pp_)
                g_.CreateRadiusAttr(pt_[1])
                g_.CreateHeightAttr(pt_[2])
                g_.CreateAxisAttr(pt_[3])
                g_.AddTranslateOp().Set(Gf.Vec3d(*pt_[4]))
            UsdPhysics.CollisionAPI.Apply(g_.GetPrim())
            sim_utils.bind_physics_material(pp_, "/World/crate_material")
        return RigidObject(RigidObjectCfg(prim_path=path, spawn=None, init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(pos))))

    def joint(kind, path, body_path, pos, axis, lo, hi, friction):
        """world - body joint with limits; friction = a speed drive to 0 whose force is capped (N for a slide, N m for a hinge)."""
        j_ = (UsdPhysics.RevoluteJoint if kind == "rev" else UsdPhysics.PrismaticJoint).Define(stage, path)
        j_.CreateAxisAttr(axis)
        j_.CreateBody1Rel().SetTargets([body_path])
        j_.CreateLocalPos0Attr(Gf.Vec3f(*pos))
        j_.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j_.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        j_.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        j_.CreateLowerLimitAttr(lo)
        j_.CreateUpperLimitAttr(hi)
        d_ = UsdPhysics.DriveAPI.Apply(j_.GetPrim(), "angular" if kind == "rev" else "linear")
        d_.CreateTypeAttr("force")
        d_.CreateStiffnessAttr(0.0)
        d_.CreateDampingAttr(1.0e2 if kind == "rev" else 1.0e4)
        d_.CreateTargetVelocityAttr(0.0)
        d_.CreateMaxForceAttr(friction)

    HR, HG, HL = HANDLE["bar_diameter"] / 2, HANDLE["standoff"], HANDLE["bar_length"]
    HB = -(HG + HR)                                                      # the bar's axis in front of a panel's front face
    posts = lambda c, ax: [("box", (HG, 0.012, 0.012), (-HG / 2, c[1] + (sg * HL / 2 if ax == "Y" else 0.0), c[2] + (sg * HL / 2 if ax == "Z" else 0.0))) for sg in (-1, 1)]
    DOOR_POS = (DOOR["hinge_xy"][0], DOOR["hinge_xy"][1], DOOR["handle_z"])   # body frame: origin on the hinge axis at handle height, front face x = 0
    objs["door"] = body("/World/door", DOOR_POS, [("box", (DOOR["thickness"], DOOR["width"], DOOR["height"]), (DOOR["thickness"] / 2, DOOR["width"] / 2, 0.0)),
                                                  ("cap", HR, HL, "Z", (HB, DOOR["handle_from_hinge"], 0.0))] + posts((0, DOOR["handle_from_hinge"], 0), "Z"), mass=DOOR["mass"])
    joint("rev", "/World/door_joint", "/World/door", DOOR_POS, "Z", DOOR["range_deg"][0], DOOR["range_deg"][1], DOOR["friction_nm"])
    DRAWER_POS = (DRAWER["front_xy"][0], DRAWER["front_xy"][1], DRAWER["handle_z"])
    objs["drawer"] = body("/World/drawer", DRAWER_POS, [("box", (DRAWER["thickness"], DRAWER["front"][0], DRAWER["front"][1]), (DRAWER["thickness"] / 2, 0.0, 0.0)),
                                                        ("cap", HR, HL, "Z", (HB, 0.0, 0.0))] + posts((0, 0, 0), "Z"), mass=DRAWER["mass"])
    joint("pri", "/World/drawer_joint", "/World/drawer", DRAWER_POS, "X", -DRAWER["travel"], 0.0, DRAWER["friction_n"])
    SASH_POS = (SASH["front_xy"][0], SASH["front_xy"][1], SASH["handle_z"][0])  # body frame: origin on the panel's front face at handle height
    objs["sash"] = body("/World/sash", SASH_POS, [("box", (SASH["thickness"], SASH["panel"][0], SASH["panel"][1]), (SASH["thickness"] / 2, 0.0, SASH["panel"][1] / 2 - 0.04)),
                                                  ("cap", HR, 0.30, "Y", (HB, 0.0, 0.0))] + [("box", (HG, 0.012, 0.012), (-HG / 2, sg * 0.15, 0.0)) for sg in (-1, 1)],
                        mass=SASH["mass"], gravity=not SASH["counterbalanced"])
    joint("pri", "/World/sash_joint", "/World/sash", SASH_POS, "Z", 0.0, SASH["travel"], SASH["friction_n"])
    objs["pipette"] = body("/World/pipette", FLOOR_PARK["pipette"], PIPETTE["parts"], mass=PIPETTE["mass"], com=PIPETTE["com"])
    objs["spatula"] = body("/World/spatula", FLOOR_PARK["spatula"], [("box", SPATULA["size"], (0, 0, 0))], mass=SPATULA["mass"])
    br_ = BEAKER["inner_radius"] + BEAKER["wall"] / 2
    seg_ = 2 * (BEAKER["inner_radius"] + BEAKER["wall"]) * math.tan(math.pi / BEAKER["segments"])
    objs["beaker"] = body("/World/beaker", FLOOR_PARK["beaker"],
                          [("box", (BEAKER["wall"], seg_, BEAKER["height"]), (br_ * math.cos(a_), br_ * math.sin(a_), BEAKER["height"] / 2), math.degrees(a_))
                           for a_ in [2 * math.pi * k_ / BEAKER["segments"] for k_ in range(BEAKER["segments"])]]
                          + [("box", (2 * br_, 2 * br_, 0.003), (0, 0, 0.0015))], kinematic=True)

    def tube(inner, w_, h_, z0=0.0):
        ix, iy = inner
        return ([("box", (w_, iy + 2 * w_, h_), (sg * (ix + w_) / 2, 0.0, z0 + h_ / 2)) for sg in (-1, 1)]
                + [("box", (ix, w_, h_), (0.0, sg * (iy + w_) / 2, z0 + h_ / 2)) for sg in (-1, 1)])

    _pg, _ph = STAND["prong"], STAND["height"]
    objs["stand"] = body("/World/stand", FLOOR_PARK["stand"],
                         [("box", STAND["base"], (0.0, 0.0, STAND["base"][2] / 2))]
                         + [("box", _pg, (0.005, sg * (STAND["slot"] + _pg[1]) / 2, _ph - _pg[2] / 2)) for sg in (-1, 1)]
                         + [("box", (0.012, 0.09, _pg[2]), (0.046, 0.021, _ph - _pg[2] / 2)), ("box", (*STAND["post"], _ph - _pg[2]), (0.046, 0.06, (_ph - _pg[2]) / 2))], kinematic=True)
    objs["holder"] = body("/World/holder", FLOOR_PARK["holder"],
                          tube(HOLDER["slot"], HOLDER["wall"] + 0.0015, HOLDER["slot_height"]) + tube(HOLDER["mouth"], HOLDER["wall"], HOLDER["height"] - HOLDER["slot_height"], HOLDER["slot_height"]),
                          kinematic=True)

    robot = Articulation(SES.Session.robot_cfg())
    log(f"contact reporting on {SES.Session.enable_contact_reports('/World/Robot', stage)} robot links")
    sim.reset()
    robot.reset()
    for o in objs.values():
        o.reset()

    def on_step():
        for o in objs.values():
            o.update(S.DT)

    stations = {"bench": {"origin_xy": (XB, 0.0), "direction_xy": (0.0, 1.0), "facing_yaw": 0.0, "u_range": (-2.0, 2.0)}}
    names = ["bottle_small", "bottle_typical", "bottle_large", "tray"]
    ses = SES.Session(sim, robot, stations=stations, objects={n: f"/World/{n}" for n in names + ["crate", "door", "drawer", "sash", "pipette", "spatula"]}, station="bench", on_step=on_step)
    if args.base_mode:
        ses.base_mode = args.base_mode
    ses._step(240)
    R["scene"] = dict(bench=dict(top_m=BENCH_TOP, depth_m=BENCH_DEPTH, width_m=BENCH_WIDTH, front_face_x_m=round(XB, 4), chassis_front_gap_m=GAP),
                      bottles=BOTTLES, friction=dict(glass=GLASS, bench_and_tray=EPOXY, robot_links="none bound: PhysX default 0.5 / 0.5 average",
                                                     hand_on_glass_pair="0.5 static / 0.4 dynamic (min)"),
                      tray=dict(TRAY, riser_h_m=RISER_H), button=BUTTON, dt=S.DT, device="cpu",
                      crate=dict(CRATE, parts={k: dict(size=v[0], centre=v[1]) for k, v in CRATE_PARTS.items()}, friction="as the bench",
                                 mass_read_back_kg=round(ses.obj_mass["crate"], 4)),
                      fixtures=dict(handle=HANDLE, door=DOOR, drawer=DRAWER, sash=SASH, friction="as the bench (0.50 / 0.42, min)"),
                      tools=dict(pipette={k: v for k, v in PIPETTE.items() if k != "parts"}, spatula=SPATULA, beaker=BEAKER, pipette_stand=STAND, spatula_holder=HOLDER),
                      robot_mass_kg=round(float(ses.mass.sum()), 3), object_mass_read_back_kg={k: round(v, 5) for k, v in ses.obj_mass.items()},
                      arm_drive=dict(stiffness=S.ARM_STIFFNESS, damping=S.ARM_DAMPING, armature=S.ARM_ARMATURE),
                      object_solver_iterations=[16, 2])
    home_root = ses._root0.copy()

    def opose(n):
        p = t(objs[n].data.root_link_pose_w)[0].detach().cpu().numpy().astype(float)
        return p[:3].copy(), KM.quat_to_mat(p[3:7])

    def put(n, x, y, z=None, quat=(0.0, 0.0, 0.0, 1.0)):
        if z is None:
            z = BENCH_TOP + (BOTTLES[n]["height"] / 2 if n in BOTTLES else TRAY["size"][2] / 2) + 0.001
        pose = torch.tensor([x, y, z, *quat], dtype=torch.float32).unsqueeze(0)
        objs[n].write_root_pose_to_sim_index(root_pose=pose)
        if n not in KINEMATIC:                                     # the risers are kinematic: PhysX takes no velocity for them
            objs[n].write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6))

    def snap(name, caption):
        """Body and object poses of this moment, for render_primitives.py (the software drawing; no camera render on this box)."""
        if not args.snap:
            return
        links = {b: [round(float(v), 5) for v in ses.bp[ses.B[b]][:7]] for b in ses.B}
        ob = {}
        for n in objs:
            pose = [round(float(v), 5) for v in t(objs[n].data.root_link_pose_w)[0].detach().cpu().numpy()[:7]]
            if n in BOTTLES:
                ob[n] = dict(kind="cylinder", radius=BOTTLES[n]["radius"], height=BOTTLES[n]["height"], pose=pose)
            elif n == "tray":
                ob[n] = dict(kind="box", size=list(TRAY["size"]), pose=pose)
            elif n == "button":
                ob[n] = dict(kind="box", size=list(BUTTON["size"]), pose=pose)
            elif n == "crate":
                ob[n] = dict(kind="boxes", parts=[dict(size=list(v[0]), centre=list(v[1])) for v in CRATE_PARTS.values()], pose=pose)
            elif n == "beaker":
                ob[n] = dict(kind="cylinder", radius=BEAKER["inner_radius"] + BEAKER["wall"], height=BEAKER["height"],
                             pose=[pose[0], pose[1], pose[2] + BEAKER["height"] / 2] + pose[3:])
            elif n in PARTS:
                bx = []
                for pt_ in PARTS[n]:
                    if pt_[0] == "box":
                        bx.append(dict(size=list(pt_[1]), centre=list(pt_[2])))
                    else:
                        r_, h_ = pt_[1], pt_[2] + (2 * pt_[1] if pt_[0] == "cap" else 0.0)
                        bx.append(dict(size={"X": [h_, 2 * r_, 2 * r_], "Y": [2 * r_, h_, 2 * r_], "Z": [2 * r_, 2 * r_, h_]}[pt_[3]], centre=list(pt_[4])))
                ob[n] = dict(kind="boxes", parts=bx, pose=pose)
            else:
                ob[n] = dict(kind="box", size=[TRAY["size"][0], 0.08, RISER_H], pose=pose)
        json.dump(dict(caption=caption, links=links, objects=ob, bench=dict(x0=round(XB, 4), depth=BENCH_DEPTH, width=BENCH_WIDTH, top=BENCH_TOP)),
                  open(os.path.join(HERE, f"prim_poses_{name}.json"), "w"))

    def reset(joint_q=None, root_y=0.0):
        root = home_root.copy()
        root[1] += root_y                                                 # a test set-up, not a control: the robot stands at another place on its line
        ses.reset(root_pose=root, joint_q=joint_q, station="bench")
        for n_, pk_ in FLOOR_PARK.items():
            put(n_, *pk_)
        for n_, pk_ in (("door", DOOR_POS), ("drawer", DRAWER_POS), ("sash", SASH_POS)):      # the fixtures closed
            put(n_, *pk_)
        for n in names:
            b = BOTTLES.get(n)
            put(n, PARK[n][0], PARK[n][1], BENCH_TOP + ((b["height"] / 2) if b else 0.025) + 0.001)
        for k in range(2):
            put(f"riser{k}", RISER_PARK[k][0], RISER_PARK[k][1], BENCH_TOP + RISER_H / 2)
        put("crate", *CRATE_PARK)
        ses._step(90)

    def act(a, quiet=False):
        o = ses.act(a)
        out = o["outcome"]
        if not quiet or out["status"] not in ("reached", "done"):
            log(f"   {a['control']}: {out['status']} {out.get('reason', '')} steps {out['steps']} | {out.get('message', '')[:190]}"
                + (f" | touching {out.get('touching')}" if out.get("reason") == "contact" else ""))
        return out, o["state"]

    def tilt_of(Rm):
        return math.degrees(math.acos(max(-1.0, min(1.0, Rm[2, 2]))))

    SIDE_ROLL = {"right": 90.0, "left": -90.0}                         # palm facing inwards (towards the robot's middle), fingers forward

    def ready(side, use="arm", z=1.05, roll=None):
        """From the tucked pose (hand hanging beside the chassis front, below bench level) to a pose above the bench's front edge, in
        two straight moves: straight up beside the chassis with the hand levelled, then forward over the bench."""
        sy = 1.0 if side == "left" else -1.0
        roll = SIDE_ROLL[side] if roll is None else roll
        x0, y0, z0 = ses.observe()["hands"][side]["xyz"]
        if z0 < 0.95:
            act({"control": "move", "hand": side, "xyz": [x0, y0, 1.0], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": "arm", "max_steps": 600}, quiet=True)
        o1, _ = act({"control": "move", "hand": side, "xyz": [READY_X, READY_Y * sy, z], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": use, "max_steps": 600}, quiet=True)
        return o1

    def section(key, fn):
        if key not in SECS:
            return
        log(f"=== section {key}")
        t0 = time.monotonic()
        try:
            fn()
            R["errors"].pop(key, None)
        except Exception:
            R["errors"][key] = traceback.format_exc()[-1500:]
            log("ERROR in section " + key + ":\n" + traceback.format_exc())
        R.setdefault("wall_s", {})[key] = round(time.monotonic() - t0, 1)
        flush()

    # ------------------------------------------------------------------------------------------------ a  move accuracy
    def sec_a():
        rows = []
        for side in ("right", "left"):
            sy = 1.0 if side == "left" else -1.0
            for orient, roll in (("top_down", 0.0), ("side", SIDE_ROLL[side])):
                for use in ("arm", "whole"):
                    for beyond in (0.15, 0.30, 0.45):
                        for z in (0.90, 0.97, 1.00, 1.20):       # 0.90 = 43 mm above the bench top: an open hand does not fit there (see hand_clearance)
                            tgt = [XB + beyond, 0.20 * sy, z]
                            reset()                                      # every case starts from the same place: tucked, then the ready pose
                            r0 = ready(side, roll=roll)
                            o, st = act({"control": "move", "hand": side, "xyz": tgt, "yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": use, "max_steps": 600}, quiet=True)
                            row = dict(hand=side, orientation=orient, use=use, beyond_bench_front_m=beyond, height_m=z, status=o["status"], reason=o.get("reason"),
                                       steps=o["steps"], pos_err_mm=o.get("pos_err_mm"), rot_err_deg=o.get("rot_err_deg"),
                                       true_pos_err_mm=round(float(np.linalg.norm(np.array(o["hands"][side]["xyz"]) - np.array(tgt))) * 1000, 2) if o["status"] != "refused" else None,
                                       posture=st["posture"], est_force_n=o["est_force_n"][side], balance=st["balance"], message=o["message"][:160],
                                       ik_best_mm=o.get("ik_best_mm"), path=o.get("path"), tilt_max_deg=o.get("tilt_max_deg"),
                                       balance_margin_min_m=o.get("balance_margin_min_m"), contact_peak_n=o.get("contact_peak_n"),
                                       joint_behind_deg=o.get("joint_behind_deg"), ready_status=r0["status"], ready_steps=r0["steps"])
                            if o["status"] != "refused":                 # does it stay there?  hold 1 s and read again
                                ses._step(120)
                                p, _ = ses.hand_pose(side)
                                row["pos_err_after_1s_mm"] = round(float(np.linalg.norm(p - np.array(tgt))) * 1000, 2)
                            rows.append(row)
                            log(f" a {side} {orient} {use} +{beyond} z{z}: {row['status']} {row['reason'] or ''} err {row['pos_err_mm']} mm / {row['rot_err_deg']} deg steps {row['steps']} "
                                f"path {row['path']} tilt {row['tilt_max_deg']} posture {st['posture']}"
                                + ("" if row["status"] in ("reached", "refused") else f" | peak {row['contact_peak_n']} behind {row['joint_behind_deg']} ready {r0['status']}"))
        reset()
        ready("right")
        o, _ = act({"control": "move", "hand": "right", "xyz": [XB + 1.0, -0.2, 1.0], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "whole"})
        reached = [r for r in rows if r["status"] == "reached"]
        R["a_move"] = dict(rows=rows, n=len(rows), n_reached=len(reached),
                           worst_pos_err_mm_of_reached=max([r["pos_err_mm"] for r in reached] or [None]),
                           worst_rot_err_deg_of_reached=max([r["rot_err_deg"] for r in reached] or [None]),
                           worst_after_1s_mm_of_reached=max([r["pos_err_after_1s_mm"] for r in reached] or [None]),
                           by_use={u: dict(n=len([r for r in rows if r["use"] == u]), reached=len([r for r in reached if r["use"] == u]),
                                           refused=len([r for r in rows if r["use"] == u and r["status"] == "refused"])) for u in ("arm", "whole")},
                           out_of_reach=dict(target=[round(XB + 1.0, 4), -0.2, 1.0], status=o["status"], reason=o.get("reason"), message=o["message"]))

    # ------------------------------------------------------------------------------------------------ c  hand shapes
    def sec_c():
        reset()
        rows, worst = [], 0.0
        for side in ("left", "right"):
            for shape in S.SHAPES:
                vals = (1.0, 0.5, 0.0, -1.0) if S.SHAPES[shape]["aperture"] else (None,)
                for v in vals:
                    a = {"control": "hand", "hand": side, "shape": shape}
                    if v is not None:
                        a["value"] = v
                    o, st = act(a, quiet=True)
                    row = dict(hand=side, shape=shape, value=v, status=o["status"], reason=o.get("reason"), steps=o["steps"],
                               commanded_opening_mm=None if o["commanded_opening_m"] is None else round(o["commanded_opening_m"] * 1000, 2),
                               measured_opening_mm=round(o["measured_opening_m"] * 1000, 2), fingers_stopped=o["fingers_stopped"])
                    if o["commanded_opening_m"] is not None:
                        row["diff_mm"] = round((o["measured_opening_m"] - o["commanded_opening_m"]) * 1000, 2)
                        worst = max(worst, abs(row["diff_mm"]))
                    rows.append(row)
                    log(f" c {side} {shape} {v}: {row['status']} commanded {row['commanded_opening_mm']} measured {row['measured_opening_mm']}")
                act({"control": "hand", "hand": side, "shape": "open"}, quiet=True)
        R["c_hand"] = dict(rows=rows, worst_abs_diff_mm=round(worst, 2),
                           note="value -1 with nothing in the hand runs to the shape's closed end (the hand's own links do not collide with each other)")

    # ------------------------------------------------------------------------------------------------ d  grasp, lift, carry
    def rel_pose(side, n):
        """The object's pose in the palm link's frame (measured)."""
        b = ses.bp[ses.B[ses.palm[side]]]
        Rp, pp = KM.quat_to_mat(b[3:7]), b[:3]
        po, Ro = opose(n)
        return Rp.T @ (po - pp), Rp.T @ Ro

    def slip(a, b):
        return dict(mm=round(float(np.linalg.norm(b[0] - a[0])) * 1000, 2), deg=round(math.degrees(float(np.linalg.norm(KM.rotvec(b[1] @ a[1].T)))), 2))

    def side_grasp(side, n, x, y, use="whole", lift=0.10):
        """Power grasp from the side: palm facing the bottle, fingers forward.  Returns (ok, record)."""
        b = BOTTLES[n]
        sy = 1.0 if side == "left" else -1.0
        roll = SIDE_ROLL[side]
        zg = BENCH_TOP + max(b["height"] / 2, 0.055)
        off = b["radius"] + S.PALM_FACE_M
        rec = dict(hand=side, bottle=n, at=[round(x, 4), round(y, 4)], grasp_height_m=round(zg, 4))
        put(n, x, y)
        ses._step(60)
        ready(side)
        pose = dict(yaw_deg=0, pitch_deg=0, roll_deg=roll)
        o, _ = act({"control": "hand", "hand": side, "shape": "power", "value": 1.0}, quiet=True)
        o, _ = act({"control": "move", "hand": side, "xyz": [x, y + sy * (off + 0.07), zg + 0.06], **pose, "use": use, "max_steps": 600})
        o, _ = act({"control": "move", "hand": side, "xyz": [x, y + sy * (off + 0.07), zg], **pose, "use": use, "max_steps": 600})
        o, _ = act({"control": "move", "hand": side, "xyz": [x, y + sy * (off + 0.003), zg], **pose, "use": use, "max_steps": 600})
        rec["approach"] = dict(status=o["status"], reason=o.get("reason"), pos_err_mm=o.get("pos_err_mm"), message=o["message"][:140])
        p0, R0 = opose(n)
        rec["bottle_pushed_by_approach_mm"] = round(float(np.linalg.norm(p0[:2] - np.array([x, y]))) * 1000, 2)
        o, st = act({"control": "hand", "hand": side, "shape": "power", "value": -1.0})
        rec["close"] = dict(status=o["status"], reason=o.get("reason"), measured_opening_mm=round(o["measured_opening_m"] * 1000, 1), fingers_stopped=o["fingers_stopped"],
                            finger_force_n=o["finger_force_n"], finger_q=st["hands"][side]["finger_q"])
        g0 = rel_pose(side, n)
        o, st = act({"control": "move", "hand": side, "xyz": [x, y + sy * (off + 0.003), zg + lift], **pose, "use": use, "max_steps": 600})
        p1, R1 = opose(n)
        g1 = rel_pose(side, n)
        rec["lift"] = dict(status=o["status"], reason=o.get("reason"), bottle_rose_mm=round((p1[2] - p0[2]) * 1000, 1), holding=st["hands"][side]["holding"],
                           slip=slip(g0, g1), est_force_n=o["est_force_n"][side])
        return rec, g0, pose, zg, off

    def sec_d():
        res = {}
        for n in ("bottle_small", "bottle_typical", "bottle_large"):
            for side in (("right", "left") if n == "bottle_typical" else ("right",)):
                reset()
                sy = 1.0 if side == "left" else -1.0
                x, y = XB + 0.25, -0.03 * sy                           # starts just across the middle so that the 0.30 m carry ends inside the arm's side reach
                log(f" d {n} {side}")
                rec, g0, pose, zg, off = side_grasp(side, n, x, y)
                act({"control": "hold", "steps": 300}, quiet=True)
                act({"control": "hold", "steps": 300}, quiet=True)
                g2 = rel_pose(side, n)
                st = ses.observe()
                rec["hold_5s"] = dict(holding=st["hands"][side]["holding"], slip_since_grasp=slip(g0, g2), bottle_z_m=round(float(opose(n)[0][2]), 4))
                if n == "bottle_large":
                    snap("grasp_lift", "the 1 L bottle (0.48 kg) lifted 0.10 m in a power grasp and held 5 s, friction only")
                y2 = y + sy * 0.30
                o, st = act({"control": "move", "hand": side, "xyz": [x, y2 + sy * (off + 0.003), zg + 0.10], **pose, "max_steps": 600})
                g3 = rel_pose(side, n)
                rec["carry_0.30"] = dict(status=o["status"], reason=o.get("reason"), steps=o["steps"], holding=st["hands"][side]["holding"], slip_since_grasp=slip(g0, g3),
                                         pos_err_mm=o.get("pos_err_mm"), posture=st["posture"])
                o, st = act({"control": "move", "hand": side, "xyz": [x, y2 + sy * (off + 0.003), zg + 0.004], **pose, "max_steps": 600})
                rec["lower"] = dict(status=o["status"], reason=o.get("reason"), est_force_n=o["est_force_n"][side], message=o["message"][:140])
                o, st = act({"control": "hand", "hand": side, "shape": "power", "value": 1.0})
                o, st = act({"control": "move", "hand": side, "xyz": [x, y2 + sy * (off + 0.08), zg + 0.004], **pose, "max_steps": 600})
                ses._step(120)
                p, Rm = opose(n)
                dropped = bool(p[2] < BENCH_TOP + BOTTLES[n]["height"] / 2 - 0.01 or tilt_of(Rm) > 20.0)
                rec["set_down"] = dict(bottle_xy=[round(float(p[0]), 4), round(float(p[1]), 4)], wanted_xy=[round(x, 4), round(y2, 4)],
                                       xy_err_mm=round(float(np.linalg.norm(p[:2] - np.array([x, y2]))) * 1000, 1), tilt_deg=round(tilt_of(Rm), 2),
                                       z_above_bench_mm=round((p[2] - BOTTLES[n]["height"] / 2 - BENCH_TOP) * 1000, 2), holding_after_release=ses.observe()["hands"][side]["holding"])
                rec["dropped"] = bool(dropped or rec["hold_5s"]["holding"] != n or rec["carry_0.30"]["holding"] != n)
                res[f"{n}_{side}"] = rec
                log(f"   -> lift {rec['lift']} | hold {rec['hold_5s']} | carry {rec['carry_0.30']['holding']} {rec['carry_0.30']['slip_since_grasp']} | down {rec['set_down']} dropped {rec['dropped']}")
                R["d_grasp"] = res
                flush()
        # pinch of the small bottle from above
        reset()
        n, side = "bottle_small", "right"
        b = BOTTLES[n]
        x, y = XB + 0.22, -0.20
        put(n, x, y)
        ses._step(60)
        rec = dict(hand=side, bottle=n)
        # the pinch's own geometry in the palm frame, from the pads at the opening that fits the bottle
        want = 2 * b["radius"] + 0.02
        act({"control": "hand", "hand": side, "shape": "pinch", "value": 2 * want / S.SPEC.shapes["pinch"]["aperture_max_m"] - 1.0}, quiet=True)
        Rp, pp = ses.link_pose(ses.palm[side])
        th, fi = Rp.T @ (ses._pad(side, "thumb") - pp), Rp.T @ (0.5 * (ses._pad(side, "index") + ses._pad(side, "middle")) - pp)
        mid, d = 0.5 * (th + fi), (fi - th) / np.linalg.norm(fi - th)
        zp = np.array([0.0, 0.0, 1.0])
        appr = np.cross(zp, d)
        if appr[0] < 0:
            appr = -appr                                      # the approach direction points from the wrist to the fingers
        A = np.stack([d, np.cross(appr, d), appr], axis=1)    # palm-frame triad (opening line, spread axis, approach)
        Wd = np.array([0.0, 1.0, 0.0]) if True else None      # world: opening line along y, approach straight down
        W = np.stack([Wd, np.cross(np.array([0.0, 0.0, -1.0]), Wd), np.array([0.0, 0.0, -1.0])], axis=1)
        Rpalm = W @ A.T
        quat = KM.mat_to_quat(Rpalm @ ses.M[side].T)
        zc = BENCH_TOP + b["height"] - 0.022                  # pads 22 mm below the bottle's top
        def gp(cx, cy, cz):
            ppalm = np.array([cx, cy, cz]) - Rpalm @ mid
            return [float(v) for v in ppalm + Rpalm @ np.array([S.GRASP_X_M, 0.0, 0.0])]
        rec["pinch_frame"] = dict(pad_midpoint_palm=[round(float(v), 4) for v in mid], opening_dir_palm=[round(float(v), 3) for v in d], quat_xyzw=[round(v, 4) for v in quat])
        o, _ = act({"control": "move", "hand": side, "xyz": gp(0.25, -0.25, zc + 0.20), "quat_xyzw": quat, "use": "whole", "max_steps": 600})
        o, _ = act({"control": "move", "hand": side, "xyz": gp(x, y, zc + 0.10), "quat_xyzw": quat, "use": "whole", "max_steps": 600})
        o, _ = act({"control": "move", "hand": side, "xyz": gp(x, y, zc), "quat_xyzw": quat, "use": "whole", "max_steps": 600})
        rec["approach"] = dict(status=o["status"], reason=o.get("reason"), pos_err_mm=o.get("pos_err_mm"), message=o["message"][:140])
        p0, _ = opose(n)
        o, st = act({"control": "hand", "hand": side, "shape": "pinch", "value": -1.0})
        rec["close"] = dict(status=o["status"], reason=o.get("reason"), measured_opening_mm=round(o["measured_opening_m"] * 1000, 1), fingers_stopped=o["fingers_stopped"], finger_force_n=o["finger_force_n"])
        g0 = rel_pose(side, n)
        o, st = act({"control": "move", "hand": side, "xyz": gp(x, y, zc + 0.10), "quat_xyzw": quat, "use": "whole", "max_steps": 600})
        p1, _ = opose(n)
        rec["lift"] = dict(status=o["status"], bottle_rose_mm=round((p1[2] - p0[2]) * 1000, 1), holding=st["hands"][side]["holding"], slip=slip(g0, rel_pose(side, n)))
        act({"control": "hold", "steps": 300}, quiet=True)
        act({"control": "hold", "steps": 300}, quiet=True)
        st = ses.observe()
        rec["hold_5s"] = dict(holding=st["hands"][side]["holding"], slip_since_grasp=slip(g0, rel_pose(side, n)), bottle_z_m=round(float(opose(n)[0][2]), 4))
        o, st = act({"control": "move", "hand": side, "xyz": gp(x, y, zc + 0.003), "quat_xyzw": quat, "use": "whole", "max_steps": 600})
        act({"control": "hand", "hand": side, "shape": "pinch", "value": 1.0})
        o, st = act({"control": "move", "hand": side, "xyz": gp(x, y, zc + 0.10), "quat_xyzw": quat, "use": "whole", "max_steps": 600})
        ses._step(60)
        p, Rm = opose(n)
        rec["set_down"] = dict(xy_err_mm=round(float(np.linalg.norm(p[:2] - np.array([x, y]))) * 1000, 1), tilt_deg=round(tilt_of(Rm), 2))
        rec["dropped"] = bool(rec["hold_5s"]["holding"] != n or tilt_of(Rm) > 20)
        res["bottle_small_pinch_from_above"] = rec
        log(f"   pinch -> {rec}")
        R["d_grasp"] = res

    # ------------------------------------------------------------------------------------------------ b  the other hand keeps its place
    def sec_b():
        reset()
        n = "bottle_typical"
        rec, g0, pose, zg, off = side_grasp("left", n, XB + 0.22, 0.20, lift=0.12)
        pl0, Rl0 = ses.hand_pose("left")
        ready("right")
        track = dict(max_mm=0.0)
        o, st = act({"control": "move", "hand": "right", "xyz": [XB + 0.45, -0.20, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "whole", "max_steps": 600})
        pl1, Rl1 = ses.hand_pose("left")
        snap("hold_and_reach", "left hand holds a bottle in place while the right reaches 0.45 m beyond the bench front with column + waist")
        o2, st2 = act({"control": "move", "hand": "right", "xyz": [XB + 0.20, -0.25, 1.10], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "whole", "max_steps": 600})
        pl2, _ = ses.hand_pose("left")
        R["b_other_hand_stays"] = dict(left_grasp=rec, right_move=dict(status=o["status"], reason=o.get("reason"), pos_err_mm=o.get("pos_err_mm"), posture=st["posture"],
                                                                       message=o["message"][:160]),
                                       left_moved_mm=o.get("other_hand_moved_mm"), left_turned_deg=round(math.degrees(float(np.linalg.norm(KM.rotvec(Rl1 @ Rl0.T)))), 2),
                                       left_still_holding=st["hands"]["left"]["holding"], bottle_slip=slip(g0, rel_pose("left", n)),
                                       right_move_back=dict(status=o2["status"], posture=st2["posture"], left_moved_mm=o2.get("other_hand_moved_mm"),
                                                            left_total_mm=round(float(np.linalg.norm(pl2 - pl0)) * 1000, 2), left_still_holding=st2["hands"]["left"]["holding"]))
        log(f" b {R['b_other_hand_stays']['right_move']} left moved {o.get('other_hand_moved_mm')} mm, holding {st['hands']['left']['holding']}")

    # ------------------------------------------------------------------------------------------------ e  two-hand carry
    def sec_e():
        reset()
        TZ = BENCH_TOP + RISER_H + TRAY["size"][2] / 2
        for k, y in enumerate((0.0, 0.20)):
            put(f"riser{k}", TRAY_X, y, BENCH_TOP + RISER_H / 2)
        ses._step(10)
        put("tray", TRAY_X, 0.0, TZ + 0.001)
        ses._step(120)
        p0, R0 = opose("tray")
        zh = BENCH_TOP + RISER_H - S.PALM_FACE_M - 0.006                  # palm-up hand: its upper face 6 mm under the tray
        xg = (TRAY_X - TRAY["size"][0] / 2) - 0.045 + S.GRASP_X_M          # the tray's front face 45 mm ahead of the palm link origin (the thumb stands in front of it)
        up = dict(yaw_deg=0, pitch_deg=0, roll_deg=180)
        rec = dict(hand_height_m=round(zh, 4), hands_y_m=0.095, tray_start=[round(float(v), 4) for v in p0])
        for s_ in ("left", "right"):
            act({"control": "hand", "hand": s_, "shape": "open"}, quiet=True)
        for side, sy in (("left", 1.0), ("right", -1.0)):
            ready(side)
        both = lambda x, yl, yr, z: {"control": "move_both", "left": {"xyz": [x, yl, z], **up}, "right": {"xyz": [x, yr, z], **up}, "max_steps": 600}
        o, _ = act(both(xg - 0.17, 0.095, -0.095, zh + 0.10))
        rec["pre"] = dict(status=o["status"], reason=o.get("reason"), message=o["message"][:140])
        o, _ = act(both(xg - 0.17, 0.095, -0.095, zh))
        o, _ = act(both(xg, 0.095, -0.095, zh))
        rec["slide_under"] = dict(status=o["status"], reason=o.get("reason"), pos_err_mm=o.get("pos_err_mm"), message=o["message"][:140],
                                  tray_pushed_mm=round(float(np.linalg.norm(opose("tray")[0] - p0)) * 1000, 2))
        o, st = act(both(xg, 0.095, -0.095, zh + 0.10))
        p1, R1 = opose("tray")
        rec["lift"] = dict(status=o["status"], reason=o.get("reason"), tray_rose_mm=round((p1[2] - p0[2]) * 1000, 1), tray_tilt_deg=round(tilt_of(R1), 2),
                           hands_distance=o.get("hands_distance_m"), est_force_n=o["est_force_n"])
        o, st = act(both(xg, 0.295, 0.105, zh + 0.10))
        p2, R2 = opose("tray")
        snap("tray_carry", "a 1 kg tray on both open palms after a 0.10 m lift and a 0.20 m sideways carry (move_both)")
        rec["carry_0.20"] = dict(status=o["status"], reason=o.get("reason"), steps=o["steps"], tray_moved_y_mm=round((p2[1] - p1[1]) * 1000, 1), tray_tilt_deg=round(tilt_of(R2), 2),
                                 hands_distance=o.get("hands_distance_m"), tray_z_m=round(float(p2[2]), 4), posture=st["posture"])
        o, st = act(both(xg, 0.295, 0.105, zh))
        rec["lower"] = dict(status=o["status"], reason=o.get("reason"), hands_distance=o.get("hands_distance_m"))
        o, st = act(both(xg - 0.17, 0.295, 0.105, zh))
        ses._step(120)
        p3, R3 = opose("tray")
        rec["set_down"] = dict(tray=[round(float(v), 4) for v in p3], wanted=[round(TRAY_X, 4), 0.20, round(TZ, 4)],
                               xy_err_mm=round(float(np.linalg.norm(p3[:2] - np.array([TRAY_X, 0.20]))) * 1000, 1), tilt_deg=round(tilt_of(R3), 2))
        d = [rec[k]["hands_distance"] for k in ("lift", "carry_0.20", "lower") if rec[k].get("hands_distance")]
        rec["hands_distance_change_mm"] = round(max(max(abs(x["max"] - x["start"]), abs(x["min"] - x["start"])) for x in d) * 1000, 2) if d else None
        rec["dropped"] = bool(p3[2] < TZ - 0.02 or tilt_of(R3) > 10)
        R["e_move_both"] = rec
        log(f" e {rec}")

    # ------------------------------------------------------------------------------------------------ f  posture
    def reset_away(dx=0.8):
        """The robot dx behind its place at the bench (nothing within reach), tucked."""
        reset()
        root = home_root.copy()
        root[0] -= dx
        ses.reset(root_pose=root, station=None)
        ses._step(60)
        return root

    def sec_f():
        res = dict(axes=[])
        for axis, vals in (("height_m", (0.10, 0.30, 0.42)), ("lean_deg", (15.0, 30.0, 45.0)), ("turn_deg", (-45.0, 45.0, 90.0))):
            root = reset_away()                              # away from the bench: at the bench the tucked forearms meet its front face (see turn_at_bench)
            for v in vals:
                o, st = act({"control": "posture", axis: v}, quiet=True)
                ses._step(60)
                st = ses.observe()
                row = dict(axis=axis, commanded=v, achieved=st["posture"][axis], error=round(st["posture"][axis] - v, 4), status=o["status"], reason=o.get("reason"),
                           seconds=o["sim_s"], tilt_max_deg=o["tilt_max_deg"], balance_margin_m=st["balance"]["margin_m"], model_margin_m=o["model_balance_margin_m"],
                           base_shift_mm=round(float(np.linalg.norm(ses.root_p[:2] - root[:2])) * 1000, 2))
                res["axes"].append(row)
                log(f" f {row}")
        reset()
        o, st = act({"control": "posture", "turn_deg": 45.0})
        res["turn_at_bench"] = dict(commanded=45.0, achieved=st["posture"]["turn_deg"], status=o["status"], reason=o.get("reason"), contact_on=o.get("contact_on"),
                                    message=o["message"][:200], note="tucked arms hang beside the chassis front, 0.06 m from the bench's front face")
        log(f" f turn at bench {res['turn_at_bench']}")
        # keep_hands: both hands over the bench, then the torso moves under them
        reset()
        for side, sy in (("left", 1.0), ("right", -1.0)):
            ready(side)
            act({"control": "move", "hand": side, "xyz": [XB + 0.20, 0.22 * sy, 1.05], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": SIDE_ROLL[side], "use": "arm", "max_steps": 600}, quiet=True)
        res["keep_hands"] = []
        for a in ({"height_m": 0.06}, {"lean_deg": 12.0}, {"turn_deg": 15.0}, {"height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0}, {"height_m": 0.20}):
            o, st = act({"control": "posture", "keep_hands": True, **a})
            res["keep_hands"].append(dict(commanded=a, status=o["status"], reason=o.get("reason"), seconds=o["sim_s"], hands_moved_mm=o.get("hands_moved_mm"),
                                          pos_err_mm=o.get("pos_err_mm"), posture=st["posture"], message=o["message"][:140]))
            log(f" f keep {res['keep_hands'][-1]}")
        o, st = act({"control": "posture", "keep_hands": False, "height_m": 0.10})
        res["keep_hands_false_for_comparison"] = dict(commanded={"height_m": 0.10}, hands_moved_mm=o.get("hands_moved_mm"), status=o["status"])
        # WOULD_TIP.  With empty hands no posture inside the joint ranges brings the model's centre of mass nearer than 0.043 m to the support
        # edge (URDF model: arms forward, lean 90), so the real 0.04 m limit never refuses.  Shown here: the worst lean at the real limit, then
        # the same request with the limit raised to 0.08 m for that one call, to exercise the refusal.
        reset_away()
        o, st = act({"control": "posture", "lean_deg": 90.0})
        ses._step(60)
        st = ses.observe()
        res["lean_90_real_limit"] = dict(status=o["status"], reason=o.get("reason"), achieved=st["posture"]["lean_deg"], model_margin_m=o.get("model_balance_margin_m"),
                                         measured_margin_m=st["balance"]["margin_m"], tilt_max_deg=o.get("tilt_max_deg"), limit_m=S.BALANCE_MARGIN_M)
        act({"control": "posture", "lean_deg": 0.0}, quiet=True)
        old = S.BALANCE_MARGIN_M
        S.BALANCE_MARGIN_M = 0.08
        try:
            o, st = act({"control": "posture", "lean_deg": 90.0})
        finally:
            S.BALANCE_MARGIN_M = old
        res["would_tip"] = dict(limit_raised_to_m=0.08, real_limit_m=old, commanded={"lean_deg": 90.0}, status=o["status"], reason=o.get("reason"), message=o["message"],
                                balance_margin_m=o.get("balance_margin_m"), posture_after=st["posture"],
                                note="refusal exercised with the limit raised for this one call; at the real limit an empty-handed robot is never refused")
        log(f" f lean 90 {res['lean_90_real_limit']} | would_tip {res['would_tip']['status']} {res['would_tip']['reason']} {o['message']}")
        R["f_posture"] = res

    # ------------------------------------------------------------------------------------------------ g  press
    def sec_g():
        reset()
        bz0 = float(opose("button")[0][2])
        top = [BTN_XY[0], BTN_XY[1], bz0 + BUTTON["size"][2] / 2]
        res = dict(button_top=[round(v, 4) for v in top], spring_n_per_m=BUTTON["k"], rows=[])
        ready("right")
        act({"control": "move", "hand": "right", "xyz": [XB + 0.25, -0.30, 1.15], "yaw_deg": 0, "pitch_deg": 60, "roll_deg": 0, "use": "whole", "max_steps": 600})
        for label, a in (("to_depth", dict(depth_m=0.006, force_n=15.0, hold_s=1.0)), ("to_force", dict(depth_m=0.012, force_n=2.0, hold_s=1.0)),
                         ("default", dict(hold_s=0.5))):
            zmin = [bz0]
            old = ses.on_step

            def watch():
                old()
                zmin[0] = min(zmin[0], float(t(objs["button"].data.root_link_pose_w)[0][2]))

            ses.on_step = watch
            o, st = act({"control": "press", "hand": "right", "xyz": top, "axis": [0, 0, -1], **a})
            ses.on_step = old
            pressed = bz0 - zmin[0]
            row = dict(case=label, commanded=a, status=o["status"], reason=o.get("reason"), stop=o.get("stop"), travel_mm=round(o.get("travel_m", 0) * 1000, 2),
                       depth_mm=round(o.get("depth_m", 0) * 1000, 2), button_pressed_mm=round(pressed * 1000, 2), peak_force_n=o.get("peak_force_n"),
                       hold_force_n=o.get("hold_force_n"), spring_force_at_deepest_n=round(BUTTON["k"] * pressed, 2), retracted=o.get("retracted"), steps=o["steps"],
                       button_back_mm=round((bz0 - float(opose("button")[0][2])) * 1000, 3), message=o["message"][:160])
            res["rows"].append(row)
            log(f" g {row}")
        # the hand orientation given in the action (the contract's optional fields): finger straight down, and finger 45 deg from the axis
        res["orientation_given"] = []
        for label, ori in (("finger straight down", dict(yaw_deg=0, pitch_deg=90, roll_deg=0)), ("finger 45 deg from the axis", dict(yaw_deg=0, pitch_deg=45, roll_deg=0))):
            zmin = [bz0]
            old = ses.on_step

            def watch2():
                old()
                zmin[0] = min(zmin[0], float(t(objs["button"].data.root_link_pose_w)[0][2]))

            ses.on_step = watch2
            o, st = act({"control": "press", "hand": "right", "xyz": top, "axis": [0, 0, -1], "depth_m": 0.006, "force_n": 15.0, **ori})
            ses.on_step = old
            Rh = KM.quat_to_mat(st["hands"]["right"]["quat_xyzw"])
            row = dict(case=label, commanded=ori, status=o["status"], reason=o.get("reason"), stop=o.get("stop"), depth_mm=round(o.get("depth_m", 0) * 1000, 2),
                       button_pressed_mm=round((bz0 - zmin[0]) * 1000, 2), peak_force_n=o.get("peak_force_n"), retracted=o.get("retracted"),
                       orientation=o.get("orientation"), finger_to_axis_deg=o.get("finger_to_axis_deg"),
                       hand_x_after=[round(float(v), 3) for v in Rh[:, 0]], message=o["message"][:160])
            res["orientation_given"].append(row)
            log(f" g given {row}")
        # the hold on a rigid face: the bench top beside the button, hold_s 1.0 - the held push has to stay near force_n
        res["hold_on_rigid_face"] = []
        for f in (5.0, 10.0, S.PRESS_FORCE_RANGE_N[1]):
            o, st = act({"control": "press", "hand": "right", "xyz": [XB + 0.25, -0.30, BENCH_TOP], "axis": [0, 0, -1], "force_n": f, "hold_s": 1.0})
            row = dict(face="bench top", commanded=dict(force_n=f, hold_s=1.0), status=o["status"], reason=o.get("reason"),
                       **{k: o.get(k) for k in ("stop", "touch_force_n", "peak_force_n", "hold_force_n", "hold_peak_n", "hold_end_n", "hold_tip_moved_mm", "retracted")},
                       message=o["message"][:160])
            res["hold_on_rigid_face"].append(row)
            log(f" g rigid {row}")
        # HAND_NOT_FREE
        reset()
        rec, g0, pose, zg, off = side_grasp("right", "bottle_small", XB + 0.22, -0.15)
        o, st = act({"control": "press", "hand": "right", "xyz": top, "axis": [0, 0, -1]})
        res["hand_not_free"] = dict(holding=st["hands"]["right"]["holding"], status=o["status"], reason=o.get("reason"), message=o["message"])
        R["g_press"] = res

    # ------------------------------------------------------------------------------------------------ h  turn
    def sec_h():
        res = {}
        reset()
        n, side = "bottle_typical", "right"
        rec, g0, pose, zg, off = side_grasp(side, n, XB + 0.22, -0.15, lift=0.15)
        Rb0 = opose(n)[1]
        o, st = act({"control": "turn", "hand": side, "axis": [1, 0, 0], "angle_deg": -90.0, "speed_deg_s": 30.0})
        Rb1 = opose(n)[1]
        g1 = rel_pose(side, n)
        snap("pour_90", "a held 500 mL bottle turned 90 deg about the hand's long axis (turn)")
        o2, st2 = act({"control": "turn", "hand": side, "axis": [1, 0, 0], "angle_deg": 90.0, "speed_deg_s": 30.0})
        Rb2 = opose(n)[1]
        g2 = rel_pose(side, n)
        res["pour_tilt"] = dict(grasp=dict(lift=rec["lift"]), out=dict(status=o["status"], reason=o.get("reason"), turned_deg=o.get("turned_deg"), wrist_deg=o.get("wrist_deg"),
                                                                        bottle_tilt_deg=round(tilt_of(Rb1), 2), holding=st["hands"][side]["holding"], slip_since_grasp=slip(g0, g1),
                                                                        message=o["message"][:140]),
                                back=dict(status=o2["status"], reason=o2.get("reason"), turned_deg=o2.get("turned_deg"), bottle_tilt_deg=round(tilt_of(Rb2), 2),
                                          holding=st2["hands"][side]["holding"], slip_since_grasp=slip(g0, g2)))
        log(f" h pour {res['pour_tilt']['out']} back {res['pour_tilt']['back']}")
        # cap gesture: hand above the bench, fingers pointing down, turn about the vertical through the grasp point
        res["cap_turn"] = []
        for ang in (180.0, -180.0):
            reset()
            ready(side)
            act({"control": "move", "hand": side, "xyz": [XB + 0.20, -0.20, 1.10], "yaw_deg": 0, "pitch_deg": 90, "roll_deg": 0, "use": "whole", "max_steps": 600})
            q0 = {k: v for k, v in zip(ses.observe()["joints"]["names"], ses.observe()["joints"]["q"]) if k.startswith("right_wrist")}
            o, st = act({"control": "turn", "hand": side, "axis": [0, 0, 1], "angle_deg": ang, "speed_deg_s": 45.0, "max_steps": 1200})
            row = dict(commanded_deg=ang, status=o["status"], reason=o.get("reason"), turned_deg=o.get("turned_deg"), reachable_deg=o.get("reachable_deg"),
                       wrist_start_deg={k: round(math.degrees(v), 1) for k, v in q0.items()}, message=o["message"][:200])
            if o["status"] == "refused" and o.get("reachable_deg"):      # then the part the joints allow
                part = math.copysign(max(abs(o["reachable_deg"]) - 2.0, 5.0), ang)
                p0, _ = ses.hand_pose(side)
                o2, st2 = act({"control": "turn", "hand": side, "axis": [0, 0, 1], "angle_deg": part, "speed_deg_s": 45.0, "max_steps": 1200})
                row["part"] = dict(commanded_deg=round(part, 1), status=o2["status"], reason=o2.get("reason"), turned_deg=o2.get("turned_deg"), steps=o2["steps"],
                                   wrist_end_deg=o2.get("wrist_deg"), pos_err_mm=o2.get("pos_err_mm"),
                                   grasp_point_moved_mm=round(float(np.linalg.norm(ses.hand_pose(side)[0] - p0)) * 1000, 2))
            res["cap_turn"].append(row)
            log(f" h cap {row}")
        R["h_turn"] = res

    # ------------------------------------------------------------------------------------------------ i  base
    MODE = ses.base_mode
    IKEY = "i_base" if MODE == SPEC_BASE_MODE else f"i_base_{MODE}"
    MKEY = "m_base_hold" if MODE == SPEC_BASE_MODE else f"m_base_hold_{MODE}"

    def sec_i():
        res = dict(mode=MODE, rows=[])
        reset()

        def drift(sec=5.0):
            p0, y0 = ses.root_p.copy(), ses.yaw
            ses._step(int(sec / S.DT))
            return round(float(np.linalg.norm(ses.root_p[:2] - p0[:2])) * 1000, 3), round(math.degrees(ses.yaw - y0), 4)

        for label, a, goal in (("1 m along the line", dict(u_m=1.0), (-(GAP + S.CHASSIS_FRONT_X_M) + XB, 1.0, 0.0)),
                               ("back", dict(u_m=0.0), (-(GAP + S.CHASSIS_FRONT_X_M) + XB, 0.0, 0.0)),
                               ("turn 90 deg (standing 0.30 m back)", dict(u_m=0.0, v_m=0.30, yaw_deg=90.0), (XB - 0.30 - S.CHASSIS_FRONT_X_M, 0.0, 90.0)),
                               ("back to the bench", dict(u_m=0.0, v_m=0.06, yaw_deg=0.0), (0.0, 0.0, 0.0))):
            w0 = time.monotonic()
            o, st = act({"control": "base", "station": "bench", **a})
            d = drift()
            row = dict(case=label, commanded=a, status=o["status"], reason=o.get("reason"), seconds=o["sim_s"], wall_s=round(time.monotonic() - w0, 1),
                       true_pos_err_mm=round(float(np.linalg.norm(ses.root_p[:2] - np.array(goal[:2]))) * 1000, 2),
                       true_yaw_err_deg=round((math.degrees(ses.yaw) - goal[2] + 180) % 360 - 180, 3), base_err_mm=o.get("base_err_mm"), tilt_max_deg=o.get("tilt_max_deg"),
                       balance_margin_min_m=o.get("balance_margin_min_m"), legs=o.get("legs"), phases=o.get("phases"), drift_5s_mm=d[0], drift_5s_yaw_deg=d[1], obs_base={k: st["base"].get(k) for k in ("u_m", "v_m", "yaw_deg")}, message=o["message"][:160])
            res["rows"].append(row)
            log(f" i {row}")
            R[IKEY] = res
            flush()
        reset()
        ready("right")
        act({"control": "move", "hand": "right", "xyz": [XB + 0.20, -0.2, 1.05], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 90, "use": "arm"})
        o, st = act({"control": "base", "station": "bench", "u_m": 0.5})
        res["arms_not_clear"] = dict(status=o["status"], reason=o.get("reason"), message=o["message"], arms_clear=st["base"]["arms_clear"])
        o, st = act({"control": "base", "station": "nowhere", "u_m": 0.0})
        res["unknown_station"] = dict(status=o["status"], reason=o.get("reason"))
        # tuck again through the hand poses the state gives, then the base must accept
        tk = st["base"]["tucked_hands"]["right"]
        act({"control": "move", "hand": "right", "xyz": [READY_X, -READY_Y, 1.05], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 90, "use": "arm", "max_steps": 600})
        act({"control": "move", "hand": "right", "xyz": [tk["xyz"][0], tk["xyz"][1], 1.0], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 90, "use": "arm", "max_steps": 600})
        o, st = act({"control": "move", "hand": "right", "xyz": tk["xyz"], "quat_xyzw": tk["quat_xyzw"], "use": "arm", "max_steps": 600})
        res["tuck_by_move"] = dict(status=o["status"], pos_err_mm=o.get("pos_err_mm"), arms_clear=st["base"]["arms_clear"])
        o, st = act({"control": "base", "station": "bench", "u_m": 0.2})
        res["base_after_tuck_by_move"] = dict(status=o["status"], reason=o.get("reason"), base_err_mm=o.get("base_err_mm"), seconds=o["sim_s"])
        log(f" i not clear {res['arms_not_clear']} | tuck {res['tuck_by_move']} | then base {res['base_after_tuck_by_move']}")
        R[IKEY] = res

    # ------------------------------------------------------------------------------------------------ j  contact stop
    def sec_j():
        reset()
        ready("right")
        ready("right", roll=0.0)
        act({"control": "move", "hand": "right", "xyz": [XB + 0.15, -0.2, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm", "max_steps": 600})
        o, st = act({"control": "move", "hand": "right", "xyz": [XB + 0.15, -0.2, 0.80], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "whole", "max_steps": 600})
        z = o["hands"]["right"]["xyz"][2]
        tip_z = float(ses._pad("right", "thumb", S.TIP_POINTS)[2])
        ses._step(120)
        f_after = float(np.linalg.norm(ses.ext_force("right")))
        R["j_contact_stop"] = dict(contact_on=o.get("contact_on"), target_z_m=0.80, bench_top_m=BENCH_TOP, status=o["status"], reason=o.get("reason"), stopped_at_z_m=z,
                                   thumb_tip_z_m=round(tip_z, 4), hand_orientation="palm down, open hand (the thumb tip is the lowest point)", touching=o.get("touching"),
                                   palm_face_above_bench_mm=round((z - S.PALM_FACE_M - BENCH_TOP) * 1000, 1), contact_value_n=o.get("contact_value"),
                                   contact_peak_n=o.get("contact_peak_n"), est_force_n=o["est_force_n"]["right"], force_1s_later_n=round(f_after, 2),
                                   level_n=S.CONTACT_STOP_N, message=o["message"], tilt_deg=st["balance"]["tilt_deg"],
                                   lean_that_would_tip="see f_posture.would_tip")
        R["j_contact_stop"]["grasp_point_above_bench_at_contact_mm"] = round((z - BENCH_TOP) * 1000, 1)
        log(f" j {R['j_contact_stop']}")
        # the same with the palm facing sideways (roll 90): the hand's lower edge is the first to touch
        reset()
        ready("right")
        act({"control": "move", "hand": "right", "xyz": [XB + 0.15, -0.2, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 90, "use": "arm", "max_steps": 600})
        o, st = act({"control": "move", "hand": "right", "xyz": [XB + 0.15, -0.2, 0.80], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 90, "use": "whole", "max_steps": 600})
        z = o["hands"]["right"]["xyz"][2]
        R["j_contact_stop_palm_sideways"] = dict(status=o["status"], reason=o.get("reason"), contact_on=o.get("contact_on"), contact_value_n=o.get("contact_value"),
                                                 grasp_point_above_bench_at_contact_mm=round((z - BENCH_TOP) * 1000, 1), message=o["message"][:200])
        log(f" j sideways {R['j_contact_stop_palm_sideways']}")

    # ------------------------------------------------------------------------------------------------ k  fingers / hold / actuate / done
    def sec_k():
        reset()
        res = {}
        q = {"left_hand_index_0_joint": -0.8, "left_hand_index_1_joint": -0.4, "left_hand_thumb_0_joint": 0.5}
        o, st = act({"control": "fingers", "hand": "left", "q": q})
        res["fingers"] = dict(commanded=q, achieved={k: st["hands"]["left"]["finger_q"][k] for k in q}, status=o["status"], shape=st["hands"]["left"]["shape"], steps=o["steps"])
        o, st = act({"control": "hold", "steps": 120})
        res["hold"] = dict(status=o["status"], steps=o["steps"], sim_s=o["sim_s"])
        o, st = act({"control": "actuate", "hand": "right", "tool": "pipette", "action": "draw"})
        res["actuate"] = dict(status=o["status"], reason=o.get("reason"), message=o["message"])
        o, st = act({"control": "done"})
        res["done"] = dict(status=o["status"], sim_s=o["sim_s"])
        o, st = act({"control": "hold", "steps": 10})
        res["after_done"] = dict(status=o["status"], reason=o.get("reason"))
        try:
            ses.act({"control": "move", "hand": "right", "xyz": [0.5, 0, 9.0]})
            res["contract_error"] = "NOT RAISED"
        except Exception as e:  # noqa: BLE001
            res["contract_error"] = f"{type(e).__name__}: {e}"
        res["obs_keys"] = {k: (sorted(v) if isinstance(v, dict) else None) for k, v in st.items()}
        res["obs_hand_keys"] = sorted(st["hands"]["left"])
        R["k_misc"] = res
        log(f" k {res}")

    # ------------------------------------------------------------------------------------------------ l  tuck
    def tucked_err(side):
        return round(max(abs(float(ses.q[ses.J[n]]) - v) for n, v in zip(ses.arm[side], S.TUCKED_ARM_RAD[side])), 4)

    def tuck_row(o, st, sides):
        return dict(status=o["status"], reason=o.get("reason"), steps=o["steps"], seconds=o["sim_s"], arms_clear=o.get("arms_clear"),
                    arms={s_: dict(pose=o["arms"][s_]["pose"], legs=[(l_["phase"], l_["status"], l_["steps"], l_.get("path")) for l_ in o["arms"][s_]["legs"]],
                                   xyz=o["arms"][s_]["xyz"], joint_err_rad=tucked_err(s_)) for s_ in sides} if "arms" in o else None,
                    posture=st["posture"], message=o["message"][:220])

    def sec_l():
        res = {}
        # 1. an empty hand over the bench, torso upright (the arm alone reached there)
        reset()
        ready("right", roll=0.0)
        act({"control": "move", "hand": "right", "xyz": [XB + 0.15, -0.20, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm", "max_steps": 600})
        st0 = ses.observe()
        o, st = act({"control": "tuck", "hand": "right"})
        res["empty_over_bench"] = dict(tuck_row(o, st, ("right",)), hand_start=st0["hands"]["right"]["xyz"], arms_clear_before=st0["base"]["arms_clear"],
                                       contact_peak_n=o.get("contact_peak_n"))
        o, st = act({"control": "base", "station": "bench", "u_m": 0.3})
        res["empty_over_bench"]["base_after"] = dict(status=o["status"], reason=o.get("reason"), base_err_mm=o.get("base_err_mm"))
        o, st = act({"control": "tuck"})
        res["already_tucked"] = dict(status=o["status"], steps=o["steps"], message=o["message"][:120])
        log(f" l empty {res['empty_over_bench']}")
        # 2. both hands after a whole-body reach (the torso leans): tuck, then posture upright
        reset()
        for s_ in ("left", "right"):
            ready(s_, roll=0.0)
        act({"control": "move_both", "left": {"xyz": [XB + 0.40, 0.20, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0},
             "right": {"xyz": [XB + 0.40, -0.20, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0}, "max_steps": 600})
        st0 = ses.observe()
        o, st = act({"control": "tuck", "hand": "both"})
        row = dict(tuck_row(o, st, ("left", "right")), posture_before=st0["posture"])
        o2, st2 = act({"control": "posture", "height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0})
        row["then_posture_upright"] = dict(status=o2["status"], reason=o2.get("reason"), arms_clear=st2["base"]["arms_clear"])
        if not st2["base"]["arms_clear"]:
            o3, st3 = act({"control": "tuck", "hand": "both"})
            row["then_tuck_again"] = dict(status=o3["status"], reason=o3.get("reason"), arms_clear=st3["base"]["arms_clear"], message=o3["message"][:160])
        res["both_after_whole_reach"] = row
        log(f" l both {row}")
        # 3. the order the manual gives after a whole-body reach: posture upright first, then tuck
        reset()
        for s_ in ("left", "right"):
            ready(s_, roll=0.0)
        act({"control": "move_both", "left": {"xyz": [XB + 0.40, 0.20, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0},
             "right": {"xyz": [XB + 0.40, -0.20, 1.00], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0}, "max_steps": 600})
        o2, st2 = act({"control": "posture", "height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0})
        o, st = act({"control": "tuck", "hand": "both"})
        res["posture_then_tuck"] = dict(tuck_row(o, st, ("left", "right")), posture_status=o2["status"], posture_reason=o2.get("reason"))
        log(f" l posture-then-tuck {res['posture_then_tuck']}")
        R["l_tuck"] = res

    # ------------------------------------------------------------------------------------------------ m  tuck and base with a bottle in the hand
    def sec_m():
        res = dict(mode=MODE, rows=[])
        reset()
        n, side = "bottle_typical", "right"
        x, y = XB + 0.25, 0.03
        rec, g0, pose, zg, off = side_grasp(side, n, x, y)
        res["grasp"] = dict(lift=rec["lift"])
        o, st = act({"control": "posture", "height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0})
        res["posture_upright"] = dict(status=o["status"], reason=o.get("reason"), holding=st["hands"][side]["holding"], slip_since_grasp=slip(g0, rel_pose(side, n)),
                                      bottle_tilt_deg=round(tilt_of(opose(n)[1]), 2), note="posture carries the hand with the torso: the bottle tilts by the change of lean")
        o, st = act({"control": "move", "hand": side, "xyz": st["hands"][side]["xyz"], **pose, "use": "arm", "max_steps": 600})      # level it again
        res["level_again"] = dict(status=o["status"], reason=o.get("reason"), bottle_tilt_deg=round(tilt_of(opose(n)[1]), 2))
        o, st = act({"control": "tuck", "hand": "right"})
        res["tuck_holding"] = dict(tuck_row(o, st, ("right",)), holding=st["hands"][side]["holding"], slip_since_grasp=slip(g0, rel_pose(side, n)),
                                   bottle_tilt_deg=round(tilt_of(opose(n)[1]), 2), hand_quat=st["hands"][side]["quat_xyzw"], arms_out_mm=o.get("arms_out_mm"),
                                   arms_out_at=o.get("arms_out_at"))
        log(f" m tuck holding {res['tuck_holding']}")
        snap("carry_pose", "the carry pose with a 500 mL bottle in the right hand (tuck), before the base moves")
        R[MKEY] = res
        flush()
        for label, a, goal in (("1 m along the line", dict(u_m=1.0), (0.0, 1.0, 0.0)), ("back", dict(u_m=0.0), (0.0, 0.0, 0.0)),
                               ("turn 90 deg (standing 0.30 m back)", dict(u_m=0.0, v_m=0.30, yaw_deg=90.0), (XB - 0.30 - S.CHASSIS_FRONT_X_M, 0.0, 90.0)),
                               ("back to the bench", dict(u_m=0.0, v_m=0.06, yaw_deg=0.0), (0.0, 0.0, 0.0))):
            g_before = rel_pose(side, n)
            o, st = act({"control": "base", "station": "bench", **a})
            ses._step(60)
            st = ses.observe()
            row = dict(case=label, commanded=a, status=o["status"], reason=o.get("reason"), seconds=o["sim_s"], holding=st["hands"][side]["holding"],
                       slip_this_move=slip(g_before, rel_pose(side, n)), slip_since_grasp=slip(g0, rel_pose(side, n)), bottle_tilt_deg=round(tilt_of(opose(n)[1]), 2),
                       bottle_z_m=round(float(opose(n)[0][2]), 4), true_pos_err_mm=round(float(np.linalg.norm(ses.root_p[:2] - np.array(goal[:2]))) * 1000, 2),
                       true_yaw_err_deg=round((math.degrees(ses.yaw) - goal[2] + 180) % 360 - 180, 3), tilt_max_deg=o.get("tilt_max_deg"),
                       balance_margin_min_m=o.get("balance_margin_min_m"), message=o["message"][:160])
            res["rows"].append(row)
            log(f" m {row}")
            R[MKEY] = res
            flush()
            if st["hands"][side]["holding"] != n:
                break
        res["dropped"] = bool(ses.observe()["hands"][side]["holding"] != n)
        if not res["dropped"]:                                # put it back on the bench: out of the carry pose with the arm alone first, straight forward
            hx = ses.observe()["hands"][side]["xyz"]
            oa, st = act({"control": "move", "hand": side, "xyz": [S.CHASSIS_FRONT_X_M + 0.19, hx[1], hx[2]], **pose, "use": "arm", "max_steps": 600})
            res["out_of_carry_pose"] = dict(status=oa["status"], reason=oa.get("reason"), holding=st["hands"][side]["holding"])
            o, st = act({"control": "move", "hand": side, "xyz": [x, y - (off + 0.003), zg + 0.10], **pose, "max_steps": 600})
            o2, st = act({"control": "move", "hand": side, "xyz": [x, y - (off + 0.003), zg + 0.004], **pose, "max_steps": 600})
            slip_end = slip(g0, rel_pose(side, n))
            act({"control": "hand", "hand": side, "shape": "power", "value": 1.0})
            act({"control": "move", "hand": side, "xyz": [x, y - (off + 0.08), zg + 0.004], **pose, "max_steps": 600})
            ses._step(120)
            pb, Rb = opose(n)
            res["put_back"] = dict(out=o["status"], out_reason=o.get("reason"), lower=o2["status"], lower_reason=o2.get("reason"), xy_err_mm=round(float(np.linalg.norm(pb[:2] - np.array([x, y]))) * 1000, 1),
                                   tilt_deg=round(tilt_of(Rb), 2), z_above_bench_mm=round(float(pb[2] - BOTTLES[n]["height"] / 2 - BENCH_TOP) * 1000, 2),
                                   slip_since_grasp_before_release=slip_end)
            log(f" m put back {res['put_back']}")
        R[MKEY] = res

    # ------------------------------------------------------------------------------------------------ n  the contact stop against the approach speed
    def sec_n():
        rows = []
        pid = ses.B[ses.palm["right"]]
        for label, roll, z_touch in (("palm down", 0.0, BENCH_TOP + 0.117), ("palm sideways", 90.0, BENCH_TOP + 0.044)):
            for cap in (None, 0.30, S.HELD_V_MS, 0.12, 0.10, 0.08, 0.05, 0.02):
                reset()
                ready("right", roll=roll)
                above = 0.12 if (cap is None or cap >= 0.12) else (0.05 if cap >= 0.05 else 0.03)      # room to reach the speed, and to arrive inside max_steps
                act({"control": "move", "hand": "right", "xyz": [XB + 0.15, -0.2, z_touch + above], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": "arm", "max_steps": 600}, quiet=True)
                zs, old = [], ses.on_step

                def watch():
                    old()
                    zs.append(float(t(robot.data.body_link_pose_w)[0, pid, 2]))

                ses.on_step = watch
                o, st = act({"control": "move", "hand": "right", "xyz": [XB + 0.15, -0.2, z_touch - 0.10], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": roll, "use": "whole", "max_steps": 600,
                             **({"speed_m_s": cap} if cap else {})})
                ses.on_step = old
                dz = sorted((zs[i_] - zs[i_ + 1]) / S.DT for i_ in range(max(0, len(zs) - 40), len(zs) - 1))
                v_hit = dz[-1] if dz else None                           # the palm's fastest descent in the 40 steps before the stop
                f_stop = float(np.linalg.norm(ses.ext_force("right", raw=True)))
                peak, f_end = f_stop, 0.0
                for _ in range(120):
                    ses._step()
                    peak = max(peak, float(np.linalg.norm(ses.ext_force("right", raw=True))))
                f_end = float(np.linalg.norm(ses.ext_force("right")))
                row = dict(hand=label, speed_m_s=cap, top_speed_m_s=cap if cap else S.FREE_V_MS, status=o["status"], reason=o.get("reason"), contact_on=o.get("contact_on"),
                           hand_speed_coming_in_m_s=round(v_hit, 3) if v_hit is not None else None,
                           first_reading_over_level_n=o.get("contact_force_n"), change_since_start_n=o.get("contact_value"),
                           peak_in_the_next_second_n=round(peak, 2), force_1s_later_n=round(f_end, 2), steps=o["steps"],
                           grasp_point_above_bench_mm=round((o["hands"]["right"]["xyz"][2] - BENCH_TOP) * 1000, 1))
                rows.append(row)
                log(f" n {row}")
                R["n_contact_speed"] = dict(level_n=S.CONTACT_STOP_N, rows=rows)
                flush()

    # ------------------------------------------------------------------------------------------------ o  two hands grip a crate by its end walls
    def sec_o():
        cx, cz = XB + 0.12, BENCH_TOP + CRATE["outer"][2] / 2
        # the pinch closes along the hand's own x axis, 21 mm behind and 73 mm below the grasp point (URDF model: the pads meet at palm x 0.069, z -0.073)
        PX, PZ = S.PINCH_POINT_HAND_M[0] - S.GRASP_X_M, S.PINCH_POINT_HAND_M[2]
        yw = CRATE["outer"][1] / 2 - CRATE["wall"] / 2                    # the end walls' middle planes at y = +-0.147
        zpad = BENCH_TOP + CRATE["outer"][2] - 0.022                      # pads 22 mm under the walls' upper edge
        zg = zpad - PZ
        yl, yr = yw + PX, -yw - PX                                        # left hand yaw -90 (fingers towards -y), right hand yaw +90: thumbs outside, fingers inside
        CARRY_SPEED = 0.05                                                 # every move with the crate in the hands is a slow one
        both = lambda x, dy, z: {"control": "move_both", "left": {"xyz": [x, yl + dy, z], "yaw_deg": -90, "pitch_deg": 0, "roll_deg": 0},
                                 "right": {"xyz": [x, yr + dy, z], "yaw_deg": 90, "pitch_deg": 0, "roll_deg": 0}, "max_steps": 600, "speed_m_s": CARRY_SPEED}
        hold2 = lambda st: {s_: st["hands"][s_]["holding"] for s_ in ("left", "right")}
        ctilt = lambda: round(tilt_of(opose("crate")[1]), 2)
        hdist = lambda st: round(float(np.linalg.norm(np.array(st["hands"]["left"]["xyz"]) - np.array(st["hands"]["right"]["xyz"]))), 4)

        def grip_and_lift(rec):
            reset()
            put("crate", cx, 0.0, cz + 0.001)
            ses._step(120)
            p0, R0 = opose("crate")
            rec["crate_start"] = [round(float(v), 4) for v in p0]
            for s_ in ("left", "right"):
                act({"control": "hand", "hand": s_, "shape": "pinch", "value": 1.0}, quiet=True)
                ready(s_, roll=0.0)
            o, _ = act(both(cx, 0.0, zg + 0.10))
            rec["above"] = dict(status=o["status"], reason=o.get("reason"), path=o.get("path"), message=o["message"][:140])
            o, _ = act(both(cx, 0.0, zg))
            rec["down"] = dict(status=o["status"], reason=o.get("reason"), pos_err_mm=o.get("pos_err_mm"), message=o["message"][:140],
                               crate_pushed_mm=round(float(np.linalg.norm(opose("crate")[0] - p0)) * 1000, 2))
            rec["close"] = {}
            for s_ in ("left", "right"):
                o, st = act({"control": "hand", "hand": s_, "shape": "pinch", "value": -1.0})
                rec["close"][s_] = dict(status=o["status"], reason=o.get("reason"), measured_opening_mm=round(o["measured_opening_m"] * 1000, 1), fingers_stopped=o["fingers_stopped"],
                                        finger_force_n=o["finger_force_n"])
            pc, Rc = opose("crate")
            rec["crate_moved_by_closing_mm"] = round(float(np.linalg.norm(pc - p0)) * 1000, 2)
            g = dict(left=rel_pose("left", "crate"), right=rel_pose("right", "crate"))
            o, st = act(both(cx, 0.0, zg + 0.10))
            p1, R1 = opose("crate")
            rec["lift"] = dict(status=o["status"], reason=o.get("reason"), crate_rose_mm=round(float(p1[2] - pc[2]) * 1000, 1), crate_tilt_deg=round(tilt_of(R1), 2), holding=hold2(st),
                               hands_distance=o.get("hands_distance_m"), posture=st["posture"], slip={s_: slip(g[s_], rel_pose(s_, "crate")) for s_ in g})
            return pc, g

        def lower_and_release(rec, g):
            st = ses.observe()
            hl, hr = st["hands"]["left"], st["hands"]["right"]
            p4 = opose("crate")[0]
            low = lambda dz: {"control": "move_both", "left": {"xyz": [hl["xyz"][0], hl["xyz"][1], hl["xyz"][2] + dz], "quat_xyzw": hl["quat_xyzw"]},
                              "right": {"xyz": [hr["xyz"][0], hr["xyz"][1], hr["xyz"][2] + dz], "quat_xyzw": hr["quat_xyzw"]}, "max_steps": 600, "speed_m_s": CARRY_SPEED}
            o, st = act(low(-(float(p4[2] - cz) - 0.003)))
            p5, R5 = opose("crate")
            rec["lower"] = dict(status=o["status"], reason=o.get("reason"), hands_distance=o.get("hands_distance_m"), message=o["message"][:140], crate_tilt_deg=round(tilt_of(R5), 2),
                                holding=hold2(st), crate_bottom_above_bench_mm=round(float(p5[2] - cz) * 1000, 2), slip={s_: slip(g[s_], rel_pose(s_, "crate")) for s_ in g})
            for s_ in ("left", "right"):
                act({"control": "hand", "hand": s_, "shape": "pinch", "value": 1.0}, quiet=True)
            o, st = act(low(0.08))
            ses._step(120)
            p3, R3 = opose("crate")
            rec["set_down"] = dict(crate=[round(float(v), 4) for v in p3], hands_away=o["status"], moved_since_release_mm=round(float(np.linalg.norm(p3[:2] - p5[:2])) * 1000, 1),
                                   tilt_deg=round(tilt_of(R3), 2), z_above_bench_mm=round(float(p3[2] - CRATE["outer"][2] / 2 - BENCH_TOP) * 1000, 2))

        # ---- 1: grip, lift 0.10 m, hold, carry (the waist turns: the hands go with the torso), set down
        rec = dict(speed_m_s=CARRY_SPEED, grasp_points=dict(left=[round(cx, 4), round(yl, 4), round(zg, 4)], right=[round(cx, 4), round(yr, 4), round(zg, 4)]),
                   hands="palm down, left yaw -90, right yaw +90, pinch on the two end walls from above")
        pc, g = grip_and_lift(rec)
        act({"control": "hold", "steps": 300}, quiet=True)
        st = ses.observe()
        rec["hold_2.5s"] = dict(holding=hold2(st), crate_tilt_deg=ctilt(), slip={s_: slip(g[s_], rel_pose(s_, "crate")) for s_ in g}, balance=st["balance"])
        o, st = act(both(cx, 0.20, zg + 0.10))                             # sideways: the model has no joint solution with the hands turned in like this
        rec["carry_sideways_0.20"] = dict(status=o["status"], reason=o.get("reason"), message=o["message"][:200])
        d_lift = hdist(st)
        HALF = 20.5
        o, st = act({"control": "posture", "turn_deg": -HALF})
        pa = opose("crate")[0]
        rec["turn_to_start_of_carry"] = dict(commanded={"turn_deg": -HALF}, status=o["status"], reason=o.get("reason"), crate_tilt_deg=ctilt(), holding=hold2(st), hands_distance_m=hdist(st))
        o, st = act({"control": "posture", "turn_deg": HALF})
        pb = opose("crate")[0]
        snap("crate_carry", "a 1 kg crate gripped by its two end walls (pinch, thumbs outside), lifted 0.10 m and carried 0.20 m by a turn of the waist")
        rec["carry_by_waist_turn"] = dict(commanded={"turn_deg": HALF}, turned_deg=2 * HALF, status=o["status"], reason=o.get("reason"), message=o["message"][:160], seconds=o["sim_s"],
                                          crate_moved_mm=round(float(np.linalg.norm(pb[:2] - pa[:2])) * 1000, 1), crate_tilt_deg=ctilt(), holding=hold2(st), hands_distance_m=hdist(st),
                                          posture=st["posture"], balance=st["balance"], slip={s_: slip(g[s_], rel_pose(s_, "crate")) for s_ in g})
        rec["carry_by_waist_turn"]["note"] = ("the waist's turn axis leans with the torso (lean in posture): what the hands hold tilts by about 2 asin(sin(turn / 2) sin(lean)) "
                                              "from where the turn began")
        o, st = act({"control": "posture", "turn_deg": 0.0})                 # back to the middle, where the crate is level again, and down
        rec["turn_back_to_middle"] = dict(status=o["status"], reason=o.get("reason"), crate_tilt_deg=ctilt(), holding=hold2(st), hands_distance_m=hdist(st))
        lower_and_release(rec, g)
        d = [rec[k]["hands_distance"] for k in ("lift", "lower") if rec[k].get("hands_distance")]
        dev = [abs(v_ - d_lift) for x_ in d[1:] for v_ in (x_["min"], x_["max"])] + [abs(rec[k]["hands_distance_m"] - d_lift) for k in ("turn_to_start_of_carry", "carry_by_waist_turn", "turn_back_to_middle")]
        rec["hands_distance_lifted_m"] = d_lift
        rec["hands_distance_change_mm"] = round(max(dev) * 1000, 2)
        keys = ("lift", "hold_2.5s", "turn_to_start_of_carry", "carry_by_waist_turn", "turn_back_to_middle", "lower")
        rec["max_tilt_while_held_deg"] = max(rec[k]["crate_tilt_deg"] for k in keys)
        rec["held_by_both_throughout"] = bool(all(rec[k]["holding"][s_] == "crate" for k in keys for s_ in ("left", "right")))
        rec["dropped"] = bool(not rec["held_by_both_throughout"] or rec["set_down"]["tilt_deg"] > 10 or abs(rec["set_down"]["z_above_bench_mm"]) > 20)
        R["o_two_hand_grip"] = rec
        log(f" o {rec}")
        flush()
        # ---- 2: how far forward the same grip can carry (a second grip of the crate from its start place)
        rec2 = {}
        pc, g = grip_and_lift(rec2)
        p1 = opose("crate")[0]
        o, st = act(both(cx + 0.20, 0.0, zg + 0.10))
        p2 = opose("crate")[0]
        fwd = dict(commanded_m=0.20, status=o["status"], reason=o.get("reason"), message=o["message"][:170], crate_moved_x_mm=round(float(p2[0] - p1[0]) * 1000, 1), crate_tilt_deg=ctilt(),
                   holding=hold2(st), posture=st["posture"], balance=st["balance"], slip={s_: slip(g[s_], rel_pose(s_, "crate")) for s_ in g}, lift_tilt_deg=rec2["lift"]["crate_tilt_deg"])
        o, st = act(both(cx, 0.0, zg + 0.10))
        fwd["back"] = dict(status=o["status"], reason=o.get("reason"), balance=st["balance"], holding=hold2(st), crate_tilt_deg=ctilt())
        lower_and_release(fwd, g)
        R["o_two_hand_grip"]["carry_forward_0.20"] = fwd
        log(f" o2 {fwd}")
        flush()
        # ---- 3: sideways with both hands (a third grip): the two arms do not stay in step
        rec3 = {}
        pc, g = grip_and_lift(rec3)
        o, st = act(both(cx, 0.05, zg + 0.10))
        side = dict(lift_tilt_deg=rec3["lift"]["crate_tilt_deg"], commanded_m=0.05, status=o["status"], reason=o.get("reason"), crate_tilt_deg=ctilt(), hands_distance=o.get("hands_distance_m"),
                    holding=hold2(st), slip={s_: slip(g[s_], rel_pose(s_, "crate")) for s_ in g})
        o, st = act(both(cx, 0.0, zg + 0.10))
        side["back"] = dict(status=o["status"], reason=o.get("reason"), crate_tilt_deg=ctilt(), holding=hold2(st), hands_distance=o.get("hands_distance_m"))
        lower_and_release(side, g)
        R["o_two_hand_grip"]["carry_sideways_0.05"] = side
        log(f" o3 {side}")

    # ------------------------------------------------------------------------------------------------ p  WOULD_TIP with the 1 L bottle held at full reach
    def sec_p():
        res = dict(level_m=S.BALANCE_MARGIN_M, robot_mass_kg=round(float(ses.mass.sum()), 3), rows=[])
        reset()
        n, side = "bottle_large", "right"
        rec, g0, pose, zg, off = side_grasp(side, n, XB + 0.25, 0.03)
        res["bottle_kg"] = round(ses.obj_mass[n], 4)
        o, st = act({"control": "posture", "height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0})
        o, st = act({"control": "tuck", "hand": "right"})
        res["tuck"] = dict(status=o["status"], reason=o.get("reason"), arms_clear=o.get("arms_clear"), holding=st["hands"][side]["holding"])
        o, st = act({"control": "base", "station": "bench", "u_m": 0.0, "v_m": 1.0})      # 1 m back from the bench: room to lean
        res["base_back"] = dict(status=o["status"], reason=o.get("reason"), holding=st["hands"][side]["holding"], legs=o.get("legs"), base_err_mm=o.get("base_err_mm"),
                                base_yaw_err_deg=o.get("base_yaw_err_deg"), seconds=o["sim_s"], tilt_max_deg=o.get("tilt_max_deg"))
        log(f" p base {res['base_back']}")
        hx = st["hands"][side]["xyz"]
        o, st = act({"control": "move", "hand": "right", "xyz": [S.CHASSIS_FRONT_X_M + 0.19, -0.20, hx[2]], **pose, "use": "arm", "max_steps": 600})
        o2, st = act({"control": "move", "hand": "left", "xyz": [S.CHASSIS_FRONT_X_M - 0.09, 0.2234, 1.0], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm", "max_steps": 600})
        o2, st = act({"control": "move", "hand": "left", "xyz": [S.CHASSIS_FRONT_X_M + 0.19, 0.20, hx[2]], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0, "use": "arm", "max_steps": 600})
        res["arms_forward"] = dict(right=o["status"], left=o2["status"], hands={s_: st["hands"][s_]["xyz"] for s_ in ("left", "right")}, holding=st["hands"][side]["holding"],
                                   measured_margin_m=st["balance"]["margin_m"])
        for lean in (45.0, 90.0):
            q_t = ses.qdict(ses.tgt)
            q_t[S.WAIST_PITCH_JOINT] = math.radians(lean)
            m_with, m_without = ses.model_margin(q_t), ses.model_margin(q_t, loads=False)
            o, st = act({"control": "posture", "lean_deg": lean})
            row = dict(lean_deg=lean, model_margin_with_bottle_m=round(m_with, 4), model_margin_without_m=round(m_without, 4), status=o["status"], reason=o.get("reason"),
                       held_load_kg=o.get("held_load_kg"), message=o["message"][:200], holding=st["hands"][side]["holding"],
                       measured_margin_m=st["balance"]["margin_m"] if o["status"] == "reached" else None, tilt_max_deg=o.get("tilt_max_deg"),
                       hand_x_m=st["hands"][side]["xyz"][0])
            res["rows"].append(row)
            log(f" p {row}")
            if o["status"] == "reached":
                act({"control": "posture", "lean_deg": 0.0}, quiet=True)
        old = S.BALANCE_MARGIN_M                                           # at the real limit nothing above is refused: the refusal with the limit raised for one call, as in f
        S.BALANCE_MARGIN_M = 0.08
        try:
            o, st = act({"control": "posture", "lean_deg": 45.0})
        finally:
            S.BALANCE_MARGIN_M = old
        res["would_tip_with_load"] = dict(limit_raised_to_m=0.08, real_limit_m=old, commanded={"lean_deg": 45.0}, status=o["status"], reason=o.get("reason"), message=o["message"][:260],
                                          balance_margin_m=o.get("balance_margin_m"), balance_margin_without_load_m=o.get("balance_margin_without_load_m"),
                                          held_load_kg=o.get("held_load_kg"), holding=st["hands"][side]["holding"])
        log(f" p would_tip {res['would_tip_with_load']}")
        st = ses.observe()
        res["still_holding"] = st["hands"][side]["holding"]
        res["slip_since_grasp"] = slip(g0, rel_pose(side, n))
        R["p_tip_load"] = res

    # ================================================================================================ round 3
    def go(a_, tries=5, quiet=True):
        """One move, called again while it ends with step_cap (what the manual says to do).  Returns (outcome, state, calls)."""
        n_ = 0
        for k_ in range(tries):
            o, st = act(a_, quiet=quiet)
            n_ += o["steps"]
            if not (o["status"] == "stopped" and o.get("reason") == "step_cap"):
                break
        o["steps_total"] = n_
        return o, st, k_ + 1

    def hand_on(side, n):
        """Force of this hand on the named object, last physics step (N)."""
        ids = [ses.si[l] for l in ses.sense_links[side]]
        return float(np.linalg.norm(ses.f_raw[1][ids, ses.obj_names.index(n)].sum(0)))

    BAR_X = S.HANDLE_BAR_X_M                                              # ours: where a bar sits between the open pinch pads, along the hand's x (the pads meet at 0.069: spec)
    BAR_DX, BAR_DZ = S.GRASP_X_M - BAR_X, -S.PINCH_POINT_HAND_M[2]         # the grasp point is 18 mm ahead of the bar's axis and 73 mm on the palm's side of it

    # ------------------------------------------------------------------------------------------------ q  arc_follow: door, drawer, sash
    def sec_q(reps=0, issues=1):
        """reps = 0: the one pass of round 3 (result q_arc_follow).  reps > 0 (section t): every documented way reps times from a
        fresh reset, and a control that ends with a factual stop (contact, no_progress, joint_limit) is issued again, as a model would,
        up to `issues` issues per operation (open / close); the result goes to t_arc_follow_reps."""
        res = R.get("q_arc_follow", {}) if args.sash else {}
        MOVE_V, PAST_V = 0.08, 0.05
        FACTUAL = ("contact", "no_progress", "joint_limit")
        res.update(handle=HANDLE, grip="pinch on the bar, pre-opened to value -0.1, bar at hand x 0.072 m; vertical bars: right hand roll +90 coming from the bar's right; "
                                       "the sash's horizontal bar: see grip_sash", approach_speed_m_s=0.05, move_speed_m_s=MOVE_V, past_closed_speed_m_s=PAST_V)

        def fixture(name, ry, pr, travel_of, path, ts, past, label, turn=None):
            """path(t) -> (world grasp point, hand yaw) for the fixture's travel t (0 = closed); ts: the way-points of the opening; past: a
            travel beyond closed that the hand is sent to at the end (the handle has play in the pinch)."""
            reset(root_y=ry)
            A = lambda p_: [float(p_[0]), float(p_[1]) - ry, float(p_[2])]
            pitch, roll = pr                                             # the hand's pitch and roll; it comes to the bar along its palm's normal
            ori = lambda yaw=0.0: dict(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
            back = SES.hand_rotation(0.0, pitch, roll) @ np.array([0.0, 0.0, 0.06])
            g_w = path(0.0)[0]
            rec = dict(method=label, robot_stands_at_y=ry, grasp_point_world=[round(float(v), 4) for v in g_w])
            act({"control": "hand", "hand": "right", "shape": "pinch", "value": S.HANDLE_PINCH_VALUE}, quiet=True)
            ready("right", roll=roll)
            o, _, _ = go({"control": "move", "hand": "right", "xyz": A(g_w + back), **ori(), "max_steps": 600})
            rec["pre_approach"] = dict(status=o["status"], reason=o.get("reason"))
            o, st, _ = go({"control": "move", "hand": "right", "xyz": A(g_w), **ori(), "max_steps": 600, "speed_m_s": 0.05})
            rec["approach"] = dict(status=o["status"], reason=o.get("reason"), message=o["message"][:150], moved_fixture=round(travel_of(), 4))
            o, st = act({"control": "hand", "hand": "right", "shape": "pinch", "value": -1.0})
            rec["grip"] = dict(status=o["status"], reason=o.get("reason"), opening_mm=round(o["measured_opening_m"] * 1000, 1), fingers_stopped=o["fingers_stopped"],
                               finger_force_n=o["finger_force_n"], holding=st["hands"]["right"]["holding"])
            g0 = rel_pose("right", name)
            peak, old = {"f": 0.0}, ses.on_step

            def watch():
                old()
                peak["f"] = max(peak["f"], hand_on("right", name))

            done = []
            for phase in ("open", "close"):
                peak["f"] = 0.0
                ses.on_step = watch
                rows, steps, stop = [], 0, None
                left, stops = [issues - 1], []                            # issues left for this operation; the factual stops it met

                def again(o):
                    """A factual stop and an issue left: note the stop (what was hit) and say 'issue it again'."""
                    if o["status"] == "stopped" and o.get("reason") in FACTUAL and left[0] > 0:
                        left[0] -= 1
                        stops.append(dict(reason=o.get("reason"), on=o.get("contact_on"), met=o.get("contact_with"), by=o.get("contact_by"),
                                          force_n=o.get("contact_force_n"), message=o["message"][:160]))
                        return True
                    return False

                if turn is not None:
                    want = turn["angle_deg"] if phase == "open" else -done[0]
                    got = 0.0
                    while True:
                        a_ = dict(turn, angle_deg=want - got)
                        o, st = act(dict(a_, control="turn", hand="right"))
                        if o["status"] == "refused" and o.get("reachable_deg") is not None and abs(o["reachable_deg"]) > 3:
                            rows.append(("refused", o.get("reason"), round(o["reachable_deg"], 1)))
                            o, st = act(dict(a_, control="turn", hand="right", angle_deg=math.copysign(abs(o["reachable_deg"]) - 2.0, a_["angle_deg"])))
                        rows.append((o["status"], o.get("reason"), o.get("turned_deg")))
                        steps += o["steps"]
                        got += o.get("turned_deg") or 0.0
                        if abs(want - got) > 1.0 and again(o):            # the rest of the turn, issued again
                            continue
                        break
                    stop = None if o["status"] == "reached" else (o["status"], o.get("reason"), o["message"][:140])
                    if phase == "open":
                        done = [abs(got)]
                else:
                    for t_ in (ts if phase == "open" else done[-2::-1] + [0.0]):
                        p_, yaw = path(t_)
                        while True:
                            o, st, calls = go({"control": "move", "hand": "right", "xyz": A(p_), **ori(yaw), "max_steps": 600, "speed_m_s": MOVE_V})
                            rows.append((o["status"], o.get("reason"), calls))
                            steps += o["steps_total"]
                            if not again(o):
                                break
                        if o["status"] != "reached":
                            stop = (o["status"], o.get("reason"), o["message"][:140])
                            break
                        if phase == "open":
                            done.append(t_)
                peak_way = peak["f"]
                if phase == "close":                                      # the hand a little beyond the closed place: the handle has play between the pads
                    before = travel_of()
                    peak["f"] = 0.0
                    p_, yaw = path(past)
                    while True:
                        o, st, _ = go({"control": "move", "hand": "right", "xyz": A(p_), **ori(yaw), "max_steps": 600, "speed_m_s": PAST_V})
                        steps += o["steps_total"]
                        if not again(o):
                            break
                    rec["past_closed"] = dict(commanded=past, status=o["status"], reason=o.get("reason"), message=o["message"][:140], travel_before=round(before, 4),
                                              peak_hand_force_n=round(peak["f"], 1))
                ses.on_step = old
                ses._step(60)
                st = ses.observe()
                rec[phase] = dict(calls=rows, n_calls=len(rows), sim_s=round(steps * S.DT, 2), travel=round(travel_of(), 4), stopped=stop, holding=st["hands"]["right"]["holding"],
                                  issued_again=len(stops), stops_met=stops,
                                  slip_in_hand=slip(g0, rel_pose("right", name)), peak_hand_force_n=round(peak_way, 1), posture=st["posture"], balance=st["balance"])
                if phase == "open":
                    snap(f"{name}_open", f"the {name} opened by the right hand ({label})")
            o, _ = act({"control": "hand", "hand": "right", "shape": "pinch", "value": -0.35}, quiet=True)
            h_ = np.array(ses.observe()["hands"]["right"]["xyz"]) + np.array([0, ry, 0])
            Rh = KM.quat_to_mat(ses.observe()["hands"]["right"]["quat_xyzw"])
            o2, _, _ = go({"control": "move", "hand": "right", "xyz": A(h_ + Rh @ np.array([0.0, 0.0, 0.06])), "max_steps": 600, "speed_m_s": 0.05})
            ses._step(120)
            t0_ = travel_of()
            ses._step(600)
            rec["release"] = dict(open_fingers=o["status"], hand_away=o2["status"], hand_away_reason=o2.get("reason"), left_at=round(t0_, 4), drift_in_5s=round(travel_of() - t0_, 4))
            log(f" q {name} [{label}] grip {rec['grip']['holding']} | open {rec['open']['travel']} {rec['open']['stopped']} {rec['open']['sim_s']} s | close {rec['close']['travel']} {rec['close']['stopped']} | "
                f"past {rec['past_closed']['status']} {rec['past_closed']['reason']} {rec['past_closed']['peak_hand_force_n']} N | slip {rec['open']['slip_in_hand']} {rec['close']['slip_in_hand']} | "
                f"peak {rec['open']['peak_hand_force_n']} / {rec['close']['peak_hand_force_n']} N | holding {rec['open']['holding']} {rec['close']['holding']} | release {rec['release']}")
            return rec

        yaw_of = lambda n_: math.degrees(math.atan2(opose(n_)[1][1, 0], opose(n_)[1][0, 0]))
        if reps:                                                          # ---- section t: repetitions with the re-issue rule
            hx, hy = DOOR["hinge_xy"]
            rb = np.array([HB, DOOR["handle_from_hinge"]])
            Rz = lambda d_: np.array([[math.cos(math.radians(d_)), -math.sin(math.radians(d_))], [math.sin(math.radians(d_)), math.cos(math.radians(d_))]])
            z_ = DOOR["handle_z"]
            follow = lambda d_: (np.array([*(np.array([hx, hy]) + Rz(d_) @ (rb + np.array([BAR_DX, -BAR_DZ]))), z_]), d_)
            dx_, dy_ = DRAWER["front_xy"]
            b0 = np.array([dx_ + HB, dy_, DRAWER["handle_z"]])
            sx_, sy_ = SASH["front_xy"]
            s0 = np.array([sx_ + HB, sy_, SASH["handle_z"][0]])
            off = np.array([-BAR_DZ, 0.0, BAR_DX])
            # (key, fixture arguments, what counts as open, what counts as closed)
            ways = (("door_moves", lambda: fixture("door", DOOR["robot_y"], (0.0, 90.0), lambda: yaw_of("door"), follow, [15.0 * k_ for k_ in range(1, 7)], -4.0,
                                                   "6 moves of 15 deg along the arc, yaw following"), 85.0, 3.0, "deg"),
                    ("door_turn", lambda: fixture("door", DOOR["robot_y"], (0.0, 90.0), lambda: yaw_of("door"), follow, [], -4.0, "one turn of 90 deg about the hinge axis",
                                                  turn=dict(axis=[0, 0, 1], angle_deg=90.0, center=[hx, hy - DOOR["robot_y"], z_], speed_deg_s=20.0)), 85.0, 3.0, "deg"),
                    ("drawer", lambda: fixture("drawer", DRAWER["robot_y"], (0.0, 90.0), lambda: float(dx_ - opose("drawer")[0][0]),
                                               lambda t_: (b0 + np.array([BAR_DX - t_, -BAR_DZ, 0.0]), 0.0), [DRAWER["travel"]], -0.03, "one straight move of 0.30 m"),
                     DRAWER["travel"] - 0.01, 0.005, "m"),
                    ("sash", lambda: fixture("sash", SASH["robot_y"], (-90.0, 0.0), lambda: float(opose("sash")[0][2] - SASH["handle_z"][0]),
                                             lambda t_: (s0 + off + np.array([0.0, 0.0, t_]), 0.0), [SASH["travel"] + 0.015], -0.03, "one move up, one down; grip fingers_up"),
                     SASH["travel"] - 0.01, 0.005, "m"))
            out = dict(rule=f"an operation is done when the fixture's travel is past the open mark / inside the closed mark at its end; a control that ends with a "
                            f"factual stop ({', '.join(FACTUAL)}) is issued again, at most {issues} issues per operation", reps=reps, ways={})
            for key, run, open_ok, closed_ok, unit in ways:
                rows = []
                for r_ in range(reps):
                    rec = run()
                    row = dict(rep=r_ + 1, grip=rec["grip"]["holding"],
                               open=dict(travel=rec["open"]["travel"], done=bool(rec["open"]["travel"] >= open_ok), issued_again=rec["open"]["issued_again"],
                                         stops=rec["open"]["stops_met"], ended=rec["open"]["stopped"], peak_hand_force_n=rec["open"]["peak_hand_force_n"]),
                               close=dict(travel=rec["close"]["travel"], done=bool(abs(rec["close"]["travel"]) <= closed_ok), issued_again=rec["close"]["issued_again"],
                                          stops=rec["close"]["stops_met"], ended=rec["close"]["stopped"], past_closed=rec["past_closed"]["status"],
                                          past_reason=rec["past_closed"]["reason"], peak_hand_force_n=max(rec["close"]["peak_hand_force_n"], rec["past_closed"]["peak_hand_force_n"])),
                               release=rec["release"])
                    rows.append(row)
                    log(f" t {key} rep {r_ + 1}: open {row['open']['travel']} done {row['open']['done']} again {row['open']['issued_again']} | "
                        f"close {row['close']['travel']} done {row['close']['done']} again {row['close']['issued_again']} {[s_['on'] for s_ in row['close']['stops']]}")
                out["ways"][key] = dict(open_mark=open_ok, closed_mark=closed_ok, unit=unit, rows=rows,
                                        open_done=sum(r["open"]["done"] for r in rows), close_done=sum(r["close"]["done"] for r in rows))
                R["t_arc_follow_reps"] = out
                flush()
            out["all_done"] = all(w["open_done"] == reps and w["close_done"] == reps for w in out["ways"].values())
            out["issues_max"] = issues
            R["t_arc_follow_reps"] = out
            flush()
            return
        if not args.sash:
            # ---- (a) the door
            hx, hy = DOOR["hinge_xy"]
            rb = np.array([HB, DOOR["handle_from_hinge"]])                 # the bar's axis from the hinge, door closed
            Rz = lambda d_: np.array([[math.cos(math.radians(d_)), -math.sin(math.radians(d_))], [math.sin(math.radians(d_)), math.cos(math.radians(d_))]])
            bar = lambda d_: np.array([hx, hy]) + Rz(d_) @ rb
            angs = [15.0 * k_ for k_ in range(1, 7)]
            z_ = DOOR["handle_z"]
            const = lambda d_: (np.array([*(bar(d_) + np.array([BAR_DX, -BAR_DZ])), z_]), 0.0)                      # the hand keeps its orientation, the bar swivels in the pinch
            follow = lambda d_: (np.array([*(np.array([hx, hy]) + Rz(d_) @ (rb + np.array([BAR_DX, -BAR_DZ]))), z_]), d_)    # the hand turns with the door
            res["door"] = {}
            for key, label, fn, turn in (("moves_yaw_following", "6 straight moves of 15 deg along the arc, the hand's yaw following the door, whole body", follow, None),
                                         ("turn_about_hinge", "one turn of 90 deg about the hinge axis (that arm only)", follow,
                                          dict(axis=[0, 0, 1], angle_deg=90.0, center=[hx, hy - DOOR["robot_y"], z_], speed_deg_s=20.0)),
                                         ("moves_orientation_kept", "6 straight moves of 15 deg along the arc, hand orientation kept, whole body", const, None)):
                res["door"][key] = fixture("door", DOOR["robot_y"], (0.0, 90.0), lambda: yaw_of("door"), fn, angs, -4.0, label, turn=turn)
                R["q_arc_follow"] = res
                flush()
            # ---- (b) the drawer
            dx_, dy_ = DRAWER["front_xy"]
            b0 = np.array([dx_ + HB, dy_, DRAWER["handle_z"]])
            res["drawer"] = fixture("drawer", DRAWER["robot_y"], (0.0, 90.0), lambda: float(dx_ - opose("drawer")[0][0]), lambda t_: (b0 + np.array([BAR_DX - t_, -BAR_DZ, 0.0]), 0.0),
                                    [DRAWER["travel"]], -0.03, "one straight move of 0.30 m, whole body")
            R["q_arc_follow"] = res
            flush()
        # ---- (c) the sash
        sx_, sy_ = SASH["front_xy"]
        s0 = np.array([sx_ + HB, sy_, SASH["handle_z"][0]])
        up = lambda: float(opose("sash")[0][2] - SASH["handle_z"][0])
        key = "sash_heavy" if args.sash else "sash"
        res[key] = dict(prop=dict(SASH))
        res["grip_sash"] = ("fingers_up: the hand's fingers point up, palm towards the panel (pitch -90), thumb under the bar, two fingers on top of it; "
                            "palm_down: palm down from above, thumb in front of the bar, two fingers behind it")
        for k_, pr, off in (("fingers_up", (-90.0, 0.0), np.array([-BAR_DZ, 0.0, BAR_DX])), ("palm_down", (0.0, 0.0), np.array([BAR_DX, 0.0, BAR_DZ]))):
            res[key][k_] = fixture("sash", SASH["robot_y"], pr, up, lambda t_, off=off: (s0 + off + np.array([0.0, 0.0, t_]), 0.0), [SASH["travel"] + 0.015], -0.03,
                                   f"one straight move up to 15 mm past the top, one down to 30 mm past closed, whole body; grip {k_}")
            R["q_arc_follow"] = res
            flush()

    # ------------------------------------------------------------------------------------------------ r  planar_swirl
    def sec_r():
        res = dict(asked=dict(radius_m=0.020, circles=5, turns_per_s=1.0), rows=[])
        reset()
        n, side = "bottle_typical", "right"
        rec, g0, pose, zg, off = side_grasp(side, n, XB + 0.25, 0.03)
        res["grasp"] = dict(lift=rec["lift"])
        rad = 0.020
        for chords in (8, 6):
            st = ses.observe()
            h0 = np.array(st["hands"][side]["xyz"])
            c = h0 - np.array([rad, 0.0, 0.0])
            track, old = [], ses.on_step

            def watch():
                old()
                po, Ro = opose(n)
                track.append((po[0], po[1], tilt_of(Ro)))

            g_before = rel_pose(side, n)
            ses.on_step = watch
            steps, per, bad = 0, [], None
            for k_ in range(1, 5 * chords + 1):
                a_ = 2 * math.pi * k_ / chords
                o, st = act({"control": "move", "hand": side, "xyz": [c[0] + rad * math.cos(a_), c[1] + rad * math.sin(a_), c[2]], **pose, "use": "arm", "max_steps": 600}, quiet=True)
                steps += o["steps"]
                per.append(o["steps"])
                if o["status"] != "reached":
                    bad = (k_, o["status"], o.get("reason"), o["message"][:120])
                    break
            ses.on_step = old
            T = np.array(track)
            ctr = T[:, :2].mean(0)
            rr = np.linalg.norm(T[:, :2] - ctr, axis=1)
            row = dict(method=f"{chords} straight moves a circle (arm only, default speed)", chords=chords, moves=len(per), stopped=bad, sim_s=round(steps * S.DT, 2),
                       turns_per_s=round(len(per) / chords / (steps * S.DT), 3), steps_per_move=[min(per), max(per)],
                       bottle_radius_mm=dict(mean=round(float(rr.mean()) * 1000, 2), min=round(float(rr.min()) * 1000, 2), max=round(float(rr.max()) * 1000, 2)),
                       bottle_tilt_max_deg=round(float(T[:, 2].max()), 2), slip_in_hand=slip(g_before, rel_pose(side, n)), slip_since_grasp=slip(g0, rel_pose(side, n)),
                       holding=st["hands"][side]["holding"])
            res["rows"].append(row)
            log(f" r {row}")
            R["r_planar_swirl"] = res
            flush()

    # ------------------------------------------------------------------------------------------------ s  tool_use: pipette and spatula
    def sec_s():
        res = dict(why_not_lying_flat=("URDF model: in the closing pinch the thumb pad is 84 mm and the finger pads 72 mm below the grasp line, the finger tips 17 mm lower still; "
                                       "a pipette handle 26 - 30 mm high or a spatula 3.5 mm thick lying flat on the bench top is below what the pads reach. The tools are taken from where they are kept: "
                                       "the pipette from its stand, the spatula from a holder in which it stands."))
        side, roll = "right", 90.0
        KX, KY = XB + 0.20, -0.10                                         # where the tools are kept
        BX, BY = XB + 0.20, -0.38                                         # the beaker
        RIM = BENCH_TOP + BEAKER["height"]

        def tool(name):
            reset()
            put("beaker", BX, BY, BENCH_TOP)
            if name == "pipette":
                put("stand", KX, KY, BENCH_TOP)
                put("pipette", KX, KY, BENCH_TOP + STAND["height"] - 0.162 + 0.001)
                tip_l, top_l, grip_l, seat_l = np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.2195]), np.array([0.0, 0.0, 0.162])
                pre, cx, cz, yaw = -0.35, 0.073, BAR_DZ, -5.0
                out = [((0.0, 0.0, 0.008), 0.05), ((-0.07, 0.0, 0.0), 0.05), ((0.0, 0.0, 0.13), None)]      # up off the prongs, out of the fork towards the robot, up
                how = "pinch, palm sideways (roll +90), thumb and two fingers on the handle's two 0.030 m faces"
            else:
                put("holder", KX, KY, BENCH_TOP)
                put("spatula", KX, KY, BENCH_TOP + SPATULA["size"][1] / 2 + 0.001, quat=KM.mat_to_quat(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])))
                tip_l, top_l, grip_l = np.array([0.0, -SPATULA["size"][1] / 2, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.035, 0.0])
                # URDF model: across a 3.5 mm gap the thumb's tip and the two fingers' end links meet at hand x 0.0775 m, 88 mm below the
                # grasp line (not at the pads' meeting point), with the fingers' end links leaning 11 deg
                pre, cx, cz, yaw = -0.5, 0.0775, 0.088, -11.0
                out = [((0.0, 0.0, 0.075), 0.05), ((0.0, 0.0, 0.06), None)]                                 # straight up out of the pocket
                how = "pinch, palm sideways (roll +90): thumb on one flat face of the blade, two fingers on the other, 28 mm above and below the thumb; 35 mm above the blade's middle"
            ses._step(180)
            ori = dict(yaw_deg=yaw, pitch_deg=0, roll_deg=roll)            # URDF model: at this opening the two fingers' end links lean by this angle; the yaw lays them flat on the face
            Ry_ = SES.hand_rotation(yaw, 0.0, 0.0)
            pt = lambda l_: opose(name)[0] + opose(name)[1] @ l_
            tip = lambda: pt(tip_l)
            ttilt = lambda: round(math.degrees(math.acos(max(-1.0, min(1.0, float((opose(name)[1] @ top_l)[2]))))), 2)
            hand = lambda: np.array(ses.observe()["hands"][side]["xyz"])
            status = lambda o: dict(status=o["status"], reason=o.get("reason"), message=o["message"][:130])

            def rel(d_, v=None):
                a_ = {"control": "move", "hand": side, "xyz": list(hand() + np.array(d_)), **ori, "max_steps": 600}
                if v is not None:
                    a_["speed_m_s"] = v
                return go(a_)

            p_start, tip_start = opose(name)[0].copy(), tip().copy()
            rec = dict(start=dict(tip=[round(float(v), 4) for v in tip_start], tilt_deg=ttilt()), pre_shape_value=pre, hand_yaw_deg=yaw,
                       tool_grip_point_in_hand_m=[cx, 0.0, -cz])
            g_w = pt(grip_l) + Ry_ @ np.array([S.GRASP_X_M - cx, -cz, 0.0])
            act({"control": "hand", "hand": side, "shape": "pinch", "value": pre}, quiet=True)
            ready(side, roll=roll)
            go({"control": "move", "hand": side, "xyz": list(g_w + Ry_ @ np.array([-0.10, -0.08, 0.0])), **ori, "max_steps": 600})
            go({"control": "move", "hand": side, "xyz": list(g_w + Ry_ @ np.array([0.0, -0.08, 0.0])), **ori, "max_steps": 600})
            o, st, _ = go({"control": "move", "hand": side, "xyz": list(g_w), **ori, "max_steps": 600, "speed_m_s": 0.05})
            rec["approach"] = dict(status(o), tool_moved_mm=round(float(np.linalg.norm(opose(name)[0] - p_start)) * 1000, 2))
            pb, Rb = opose(name)
            o, st = act({"control": "hand", "hand": side, "shape": "pinch", "value": -1.0})
            rec["grasp"] = dict(shape=how, status=o["status"], reason=o.get("reason"), opening_mm=round(o["measured_opening_m"] * 1000, 1), fingers_stopped=o["fingers_stopped"],
                                finger_force_n=o["finger_force_n"], tool_moved_by_closing=slip((pb, Rb), opose(name)), holding=st["hands"][side]["holding"])
            g0 = rel_pose(side, name)
            in_hand = lambda: bool(slip(g0, rel_pose(side, name))["mm"] < 30.0)
            rows = []
            for d_, v in out:
                o, st, _ = rel(d_, v)
                rows.append((o["status"], o.get("reason")))
            rec["take_out"] = dict(moves=rows, last=status(o), holding=st["hands"][side]["holding"], in_hand=in_hand(), tilt_deg=ttilt(), slip=slip(g0, rel_pose(side, name)),
                                   tip_rose_mm=round(float(tip()[2] - tip_start[2]) * 1000, 1))
            # over the beaker: the hand is moved by what the tip is away from its target (the tip's place is read from the tool's pose)
            target = np.array([BX, BY, RIM - 0.03])
            o, st, _ = rel([target[0] - tip()[0], target[1] - tip()[1], 0.0])
            d_ = target - tip()
            o, st, _ = rel(d_, 0.05)
            act({"control": "hold", "steps": 240}, quiet=True)
            st = ses.observe()
            e = tip() - target
            snap(f"{name}_in_beaker", f"the {name} held by a pinch with its tip 30 mm below the rim of a 250 mL beaker")
            rec["at_target"] = dict(status(o), target=[round(float(v), 4) for v in target], tip_err_mm=dict(xy=round(float(np.linalg.norm(e[:2])) * 1000, 2), z=round(float(e[2]) * 1000, 2)),
                                    inside_opening=bool(np.linalg.norm((tip() - np.array([BX, BY, 0]))[:2]) < BEAKER["inner_radius"] and tip()[2] < RIM), tool_tilt_deg=ttilt(),
                                    holding_after_2s=st["hands"][side]["holding"], in_hand=in_hand(), slip=slip(g0, rel_pose(side, name)),
                                    outside_force_n=round(float(np.linalg.norm(ses.ext_force(side, name))), 2))
            o, st, _ = rel([0.0, 0.0, -d_[2]])
            if name == "spatula":                                         # the drag: tip on the bench top, 30 mm towards the robot (across the blade's face)
                spot = np.array([XB + 0.20, -0.24, BENCH_TOP])
                o, st, _ = rel([spot[0] - tip()[0], spot[1] - tip()[1], 0.0])
                o, st, _ = rel([0.0, 0.0, spot[2] + 0.004 - tip()[2]], 0.05)
                o, st, _ = rel([0.0, 0.0, spot[2] - 0.0005 - tip()[2]], 0.02)
                touch = dict(status=o["status"], reason=o.get("reason"), tip_above_bench_mm=round(float(tip()[2] - BENCH_TOP) * 1000, 2), force_n=round(float(np.linalg.norm(ses.ext_force(side, name))), 2))
                t0_, fs, old = tip().copy(), [], ses.on_step

                def watch():
                    old()
                    fs.append(float(np.linalg.norm(ses.ext_force(side, name, raw=True))))

                ses.on_step = watch
                o, st, _ = rel([-0.03, 0.0, 0.0], 0.02)
                ses.on_step = old
                t1_ = tip().copy()
                rec["drag"] = dict(touch=touch, **status(o), commanded_mm=30.0, tip_moved_mm=round(float(np.linalg.norm((t1_ - t0_)[:2])) * 1000, 2),
                                   tip_above_bench_mm=round(float(t1_[2] - BENCH_TOP) * 1000, 2),
                                   force_on_tool_n=dict(mean=round(float(np.mean(fs)), 2), max=round(float(np.max(fs)), 2), note="force on the spatula from everything but the hand, every physics step"),
                                   outside_force_end_n=round(float(np.linalg.norm(ses.ext_force(side, name))), 2),
                                   tool_tilt_deg=ttilt(), holding=st["hands"][side]["holding"], in_hand=in_hand(), slip=slip(g0, rel_pose(side, name)))
                rel([0.0, 0.0, 0.13])
            # back to where it is kept
            before_put = slip(g0, rel_pose(side, name))
            rows = []

            def step(d_, v=None):
                o, st, _ = rel(d_, v)
                rows.append((o["status"], o.get("reason")))
                return o, st

            if name == "pipette":                                         # the handle's underside 8 mm above the prongs in front of the fork, in, down
                seat0 = p_start + seat_l
                step([seat0[0] - 0.07 - pt(seat_l)[0], seat0[1] - pt(seat_l)[1], 0.0])
                step([0.0, 0.0, seat0[2] + 0.008 - pt(seat_l)[2]])
                step([seat0[0] - pt(seat_l)[0], seat0[1] - pt(seat_l)[1], 0.0], 0.05)
                o, st = step([0.0, 0.0, seat0[2] + 0.001 - pt(seat_l)[2]], 0.05)
            else:                                                         # the tip over the pocket, then down into its mouth
                step([tip_start[0] - tip()[0], tip_start[1] - tip()[1], 0.0])
                step([0.0, 0.0, BENCH_TOP + HOLDER["height"] + 0.01 - tip()[2]])
                step([tip_start[0] - tip()[0], tip_start[1] - tip()[1], 0.0], 0.05)
                o, st = step([0.0, 0.0, BENCH_TOP + HOLDER["slot_height"] + 0.003 - tip()[2]], 0.05)
            p1 = opose(name)
            rec["put_back"] = dict(moves=rows, lower=status(o), slip_before=before_put, in_hand_before_release=in_hand(), holding_before_release=st["hands"][side]["holding"],
                                   before_release=dict(xy_err_mm=round(float(np.linalg.norm((p1[0] - p_start)[:2])) * 1000, 2), z_err_mm=round(float((p1[0] - p_start)[2]) * 1000, 2), tilt_deg=ttilt()))
            act({"control": "hand", "hand": side, "shape": "pinch", "value": 1.0}, quiet=True)      # wide open: the thumb's tip is behind the tool
            ses._step(60)
            p2 = opose(name)
            o, st, _ = rel(Ry_ @ np.array([0.0, -0.08, 0.0]), 0.05)
            ses._step(240)
            rec["put_back"].update(moved_by_opening=slip(p1, p2), moved_by_hand_leaving=slip(p2, opose(name)))
            dp = opose(name)[0] - p_start
            rec["put_back"].update(hand_away=o["status"], xy_err_mm=round(float(np.linalg.norm(dp[:2])) * 1000, 2), z_err_mm=round(float(dp[2]) * 1000, 2), tilt_deg=ttilt(),
                                   hand_holding=st["hands"][side]["holding"])
            rec["put_back"]["back_in_place"] = bool(rec["put_back"]["xy_err_mm"] < 5.0 and abs(rec["put_back"]["z_err_mm"]) < 5.0 and rec["put_back"]["tilt_deg"] < 10.0)
            rec["dropped"] = not (rec["take_out"]["in_hand"] and rec["at_target"]["in_hand"] and rec["put_back"]["in_hand_before_release"] and rec.get("drag", {}).get("in_hand", True))
            log(f" s {name} {rec}")
            return rec

        for name in ("pipette", "spatula"):
            res[name] = tool(name)
            R["s_tool_use"] = res
            flush()

    # ------------------------------------------------------------------------------------------------ t  arc_follow, 3 times each, re-issue rule
    def sec_t():
        sec_q(reps=3, issues=3)

    # ------------------------------------------------------------------------------------------------ u  round 4: effort limits, whole-body contact stop
    def sec_u():
        res = {}
        names = list(robot.joint_names)
        lim = np.asarray(SES._np(robot.data.joint_effort_limits))[0]
        res["effort_limits_in_sim"] = {n: round(float(lim[names.index(n)]), 3) for n in
                                       ("Left_Wheel_Joint", "Right_Wheel_Joint", "LZ_mt_Joint", "LZ_it_Joint", "Yaw_Joint", "torso_Joint", "left_shoulder_pitch_joint",
                                        "left_elbow_joint", "left_wrist_pitch_joint", "left_hand_thumb_0_joint", "left_hand_index_0_joint")}
        # basic motions under these limits, away from the bench: column up and down, lean, turn, hold 5 s, tuck
        reset_away()
        rows = []
        for a_ in ({"control": "posture", "height_m": 0.42}, {"control": "posture", "lean_deg": 45.0}, {"control": "posture", "turn_deg": 90.0},
                   {"control": "hold", "steps": 300}, {"control": "hold", "steps": 300},
                   {"control": "posture", "height_m": 0.0, "lean_deg": 0.0, "turn_deg": 0.0}, {"control": "tuck", "hand": "both"}):
            o, st = act(a_, quiet=True)
            rows.append(dict(action=a_, status=o["status"], reason=o.get("reason"), steps=o["steps"], posture=st["posture"],
                             height_err_mm=o.get("height_err_mm"), angle_err_deg=o.get("angle_err_deg")))
        res["basic_motions"] = rows
        # arm out at full reach with the column up, held 5 s: the waist and the column hold the posture
        reset_away()
        act({"control": "posture", "height_m": 0.30, "lean_deg": 30.0}, quiet=True)
        o, st = act({"control": "move", "hand": "right", "xyz": [0.75, -0.20, 1.20], "use": "arm", "max_steps": 600}, quiet=True)
        p0 = dict(st["posture"])
        act({"control": "hold", "steps": 300}, quiet=True)
        o2, st2 = act({"control": "hold", "steps": 300}, quiet=True)
        res["hold_with_arm_out"] = dict(move=o["status"], posture_before=p0, posture_after_5s=st2["posture"])
        # the whole-body contact stop at the bench: tucked arms, the torso leans forward until a link meets the bench
        reset()
        o, st = act({"control": "posture", "height_m": 0.20}, quiet=True)
        o, st = act({"control": "posture", "lean_deg": 80.0})
        res["lean_onto_bench"] = {k_: o.get(k_) for k_ in ("status", "reason", "steps", "message", "contact_by", "contact_on", "contact_with", "contact_at", "contact_value",
                                                           "contact_force_n", "contact_peak_n", "contact_peak_body_n")}
        res["lean_onto_bench"]["lean_deg_at_stop"] = st["posture"]["lean_deg"]
        o, st = act({"control": "hold", "steps": 120}, quiet=True)
        res["lean_onto_bench"]["est_force_1s_later_n"] = o.get("est_force_n")
        o, st = act({"control": "posture", "lean_deg": 0.0})
        res["lean_back"] = dict(status=o["status"], reason=o.get("reason"), lean_deg=st["posture"]["lean_deg"])
        R["u_round4"] = res
        log(f" u effort {res['effort_limits_in_sim']} | basic {[(r['action']['control'], r['status']) for r in rows]} | lean {res['lean_onto_bench']} | back {res['lean_back']}")

    reset()                                                             # the tucked pose (a bare Articulation starts at the USD's zero angles)
    w0 = time.monotonic()
    ses._step(240)
    R["sim_speed_steps_per_s"] = round(240 / (time.monotonic() - w0), 1)
    log(f"sim speed {R['sim_speed_steps_per_s']} steps/s; rest balance {ses.balance()}; contact order {ses.contact_order}")
    R["rest"] = dict(balance_margin_m=round(ses.balance()[0], 4), tilt_deg=round(ses.balance()[1], 3), hands={s_: ses.observe()["hands"][s_]["xyz"] for s_ in ("left", "right")},
                     arms_clear=ses.arms_clear())
    for key, fn in (("a", sec_a), ("c", sec_c), ("d", sec_d), ("f", sec_f), ("k", sec_k), ("b", sec_b), ("e", sec_e), ("g", sec_g), ("h", sec_h), ("j", sec_j), ("i", sec_i),
                    ("l", sec_l), ("m", sec_m), ("n", sec_n), ("o", sec_o), ("p", sec_p), ("q", sec_q), ("r", sec_r), ("s", sec_s), ("t", sec_t), ("u", sec_u)):
        section(key, fn)
    R["done_sections"] = sorted(set(R.get("done_sections", [])) | set(SECS))
    flush()


try:
    main()
except Exception:
    R["errors"]["fatal"] = traceback.format_exc()[-3000:]
    print(traceback.format_exc(), flush=True)
    flush()
finally:
    app.close()
