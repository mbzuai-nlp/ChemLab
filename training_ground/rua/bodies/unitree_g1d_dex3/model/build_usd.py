"""Converts g1_d_with_dex3_1.urdf into a USD articulation with Isaac Lab's own URDF converter (Isaac Lab 3.0.0b2,
isaaclab.sim.converters.UrdfConverter -> Isaac Sim 6.0.1 isaacsim.asset.importer.urdf 3.x).

Output:  usd/g1_d_with_dex3_1/g1_d_with_dex3_1.usda (+ payloads/)   what the converter writes (layered asset)
         usd/g1_d_with_dex3_1.usd                                  one-prim entry file that references it (the path sim/cfg.py loads)
         usd/build_info.json                                       the options below + what the importer produced (bodies, joints, mass)

Options, and why:
  fix_base=False            a mobile robot: AGV_link stays a free root
  merge_fixed_joints=False  all 52 URDF links stay bodies, so right_hand_palm_link, head_link, the camera links ... can be addressed by name
  collision_from_visuals=False  the vendor URDF's own <collision> elements are used (LZ_mt_Link / LZ_it_Link have none in the vendor file)
  collision_type="Convex Hull"  every collision mesh becomes ONE convex hull (PhysX needs convex shapes on moving bodies); the URDF's
                            cylinder / box collision primitives stay primitives
  self_collision=False      as in Isaac Lab's Unitree G1 configs (isaaclab_assets/robots/unitree.py: enabled_self_collisions=False);
                            sim/cfg.py can switch it on at spawn time
  joint_drive: position target, gains left as the importer writes them: the real gains are set by the actuators in sim/cfg.py
No mass, inertia, limit or offset is changed here.

Two simulator-side overrides are written into the entry file usd/g1_d_with_dex3_1.usd (the converter's own files stay untouched):
  1. wheel colliders: the six wheels' collision meshes (2 drive wheels, 4 caster wheels) are switched off and replaced by cylinders with the
     radius and width of the vendor mesh.  Reason: the importer's single convex hull is a coarse polygon; measured with the hulls, the 31.5 mm
     caster wheels came to rest on flats 1.8 mm inside their true radius and the chassis sat 1.18 deg nose-down instead of level.
  2. rear caster wheels: their collision cylinder's radius is the mesh radius minus (rear caster bottom - drive wheel bottom) = minus 5.1 mm,
     computed below from the URDF.  Reason: in Unitree's URDF the six wheels are not on one plane: drive wheels and front casters end
     0.1114 / 0.1115 m below the chassis origin, the rear casters 0.1165 m.  With rigid full-size wheels the robot stands on its four casters,
     0.86 deg nose-down, and the drive wheels hang 2.2 mm in the air (no traction; measured).  The real robot must take this up in a
     suspension the URDF does not model; the smaller rear cylinders let the chassis stand level on drive wheels + front casters while the
     rear casters stay just above the floor.  This is our reading, not a Unitree number.  (A negative PhysX rest offset on full-size rear
     cylinders was tried first and had no effect.)  REAR_CLEARANCE (0.5 mm) is taken off on top: with the rear casters exactly touching
     at zero load their contacts switched on and off and the standing robot crept backwards 1-2 mm/s (measured); with 0.5 mm of air it
     stands still, and the rear casters catch the robot when it rocks back by 0.15 deg.
"""
import argparse
import glob
import json
import os
import shutil
import struct
import xml.etree.ElementTree as ET

ap = argparse.ArgumentParser()
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "g1_d_with_dex3_1.urdf")
OUT = os.path.join(HERE, "usd")
OPTS = dict(fix_base=False, merge_fixed_joints=False, collision_from_visuals=False, collision_type="Convex Hull", self_collision=False,
            merge_mesh=False, robot_type="Mobile Manipulators", run_asset_transformer=True, run_multi_physics_conversion=True)


REAR_CLEARANCE = 0.0005
WHEELS = ["Left_Wheel_Link", "RIght_Wheel_Link", "Caster_FL_Wheel_Link", "Caster_FR_Wheel_Link", "Caster_RL_Wheel_Link", "Caster_RR_Wheel_Link"]


def stl_bounds(path):
    with open(path, "rb") as f:
        f.seek(80)
        n = struct.unpack("<I", f.read(4))[0]
        a = np.frombuffer(f.read(n * 50), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
    v = a["v"].reshape(-1, 3)
    return v.min(0), v.max(0)


def wheel_geometry():
    """Per wheel link: cylinder radius / width / centre from the vendor collision mesh, and the wheel bottom below the chassis origin."""
    root = ET.parse(URDF).getroot()
    J = {j.find("child").get("link"): j for j in root.findall("joint")}
    out = {}
    for w in WHEELS:
        link = [l for l in root.findall("link") if l.get("name") == w][0]
        lo, hi = stl_bounds(os.path.join(HERE, link.find("collision/geometry/mesh").get("filename")))
        r = float(max(hi[0], -lo[0], hi[2], -lo[2]))
        z, l = 0.0, w
        while l in J:                                            # joint z offsets up to the chassis (all rpy are 0 on these chains)
            z += float(J[l].find("origin").get("xyz").split()[2])
            l = J[l].find("parent").get("link")
        out[w] = dict(radius=round(r, 5), width=round(float(hi[1] - lo[1]), 5), y_centre=round(float(hi[1] + lo[1]) / 2, 5), bottom_below_origin=round(r - z, 6))
    return out


def wheel_overrides(st, composed, dp_name):
    """Authors the two overrides (see the module text) in the entry layer."""
    geo = wheel_geometry()
    drive_bottom = geo["Left_Wheel_Link"]["bottom_below_origin"]
    done = {}
    for p in composed.Traverse():
        if p.GetName() in geo and p.HasAPI(UsdPhysics.RigidBodyAPI):
            g = geo[p.GetName()]
            off = []
            for c in p.GetChildren():                            # the child that carries the collision mesh
                if any(q.HasAPI(UsdPhysics.CollisionAPI) for q in Usd.PrimRange(c, Usd.TraverseInstanceProxies())):
                    st.OverridePrim(c.GetPath()).SetActive(False)
                    off.append(c.GetName())
            shrink = 0.0
            if p.GetName() in ("Caster_RL_Wheel_Link", "Caster_RR_Wheel_Link"):
                shrink = round(g["bottom_below_origin"] - drive_bottom + REAR_CLEARANCE, 5)
            r = round(g["radius"] - shrink, 5)
            cyl = UsdGeom.Cylinder.Define(st, p.GetPath().AppendChild("wheel_cylinder_collision"))
            cyl.CreateRadiusAttr(r)
            cyl.CreateHeightAttr(g["width"])
            cyl.CreateAxisAttr("Y")
            cyl.CreateExtentAttr([(-r, -g["width"] / 2, -r), (r, g["width"] / 2, r)])
            cyl.CreatePurposeAttr("guide")
            cyl.AddTranslateOp().Set(Gf.Vec3d(0.0, g["y_centre"], 0.0))
            UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
            done[p.GetName()] = dict(g, mesh_collider_switched_off=off, collision_cylinder_radius=r, radius_reduced_by=shrink)
    assert len(done) == len(WHEELS), done
    return done


def main():
    for d in glob.glob(os.path.join(OUT, "g1_d_with_dex3_1*")):          # a leftover folder makes the importer write to "<name>_1"
        shutil.rmtree(d) if os.path.isdir(d) else os.remove(d)
    cfg = UrdfConverterCfg(asset_path=URDF, usd_dir=OUT, force_usd_conversion=True,
                           joint_drive=UrdfConverterCfg.JointDriveCfg(target_type="position", drive_type="force",
                                                                      gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)),
                           **OPTS)
    conv = UrdfConverter(cfg)
    gen = conv.usd_path
    print("[build_usd] converter wrote", gen, flush=True)
    stage = Usd.Stage.Open(gen)
    dp = stage.GetDefaultPrim()
    bodies, joints, mass, cols, roots = [], {}, 0.0, {}, []
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(p.GetPath()))
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(p.GetName())
            m = UsdPhysics.MassAPI(p).GetMassAttr().Get()
            mass += float(m or 0.0)
        if p.IsA(UsdPhysics.Joint):
            joints[p.GetName()] = p.GetTypeName()
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):     # collision shapes sit inside instances
        if p.HasAPI(UsdPhysics.CollisionAPI):
            ap_ = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) else None
            cols[str(p.GetPath()).split("/Geometry/")[-1]] = [p.GetTypeName(), ap_]
    # entry file: one prim that references the converter's interface layer
    entry = os.path.join(OUT, "g1_d_with_dex3_1.usd")
    if os.path.exists(entry):
        os.remove(entry)
    st = Usd.Stage.CreateNew(entry)
    UsdGeom.SetStageUpAxis(st, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(st, UsdGeom.GetStageMetersPerUnit(stage))
    root = st.DefinePrim("/" + dp.GetName(), "Xform")
    root.GetReferences().AddReference("./" + os.path.relpath(gen, OUT))
    st.SetDefaultPrim(root)
    wheels = wheel_overrides(st, stage, dp.GetName())
    st.GetRootLayer().Save()
    print("[build_usd] wheel overrides", json.dumps(wheels), flush=True)
    info = dict(urdf=os.path.relpath(URDF, OUT), converter="isaaclab.sim.converters.UrdfConverter (Isaac Lab 3.0.0b2, Isaac Sim 6.0.1)",
                options=OPTS, generated=os.path.relpath(gen, OUT), entry=os.path.basename(entry), default_prim=dp.GetName(),
                up_axis=str(UsdGeom.GetStageUpAxis(stage)), meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                articulation_roots=roots, n_bodies=len(bodies), mass_sum_kg=round(mass, 4),
                n_joints=len(joints), joint_types={t: sum(1 for v in joints.values() if v == t) for t in sorted(set(joints.values()))},
                bodies=bodies, joints=joints, collisions=cols, simulator_side_overrides_in_entry_file=dict(wheels=wheels))
    json.dump(info, open(os.path.join(OUT, "build_info.json"), "w"), indent=1)
    print("[build_usd] bodies", len(bodies), "mass", round(mass, 3), "joints", info["joint_types"], "roots", roots, "collisions", len(cols), flush=True)
    print("[build_usd] DONE", flush=True)


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
    print("[build_usd] FAILED", flush=True)
finally:
    app.close()
