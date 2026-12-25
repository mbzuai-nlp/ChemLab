"""Converts Unitree's H2_Plus.urdf (rua/bodies/_vendor/unitree_ros/robots/h2_plus, read in place, not copied or edited) into a USD
articulation with Isaac Lab's own URDF converter (Isaac Lab 3.0.0b2, isaaclab.sim.converters.UrdfConverter -> Isaac Sim
isaacsim.asset.importer.urdf 3.x).

Output:  usd/H2_Plus/H2_Plus.usda (+ payloads/)   what the converter writes (layered asset)
         usd/h2_plus.usd                           one-prim entry file that references it (the path sim/cfg.py loads)
         usd/build_info.json                       the options below + what the importer produced (bodies, joints, masses, limits)

Options, and why:
  fix_base=False            a walking robot: `pelvis` stays a free root (checks hold it at run time, the asset does not)
  merge_fixed_joints=False  all 98 URDF links stay bodies, so <side>_hand_C_MC (palm), the *_fingertip and *_elastomer links can be
                            addressed by name
  collision_from_visuals=False  the vendor URDF's own <collision> elements are used (73 elements; 29 links have none in the vendor file)
  collision_type="Convex Hull"  every collision mesh becomes ONE convex hull (PhysX needs convex shapes on moving bodies); the URDF's
                            sphere / cylinder collision primitives (hip roll, knee links) stay primitives
  self_collision=False      as in Isaac Lab's Unitree H1 / G1 configs (isaaclab_assets/robots/unitree.py: enabled_self_collisions=False);
                            sim/cfg.py can switch it on at spawn time
  joint_drive: position target, gains left as the importer writes them: the real gains are set by the actuators in sim/cfg.py
No mass, inertia, limit or offset is changed here; build_info.json compares them with the URDF.
One visual-only repair is written into the entry file: the three visual sub-meshes of head_pitch_link (Unitree's only DAE with a nested
node tree) are put where the DAE's own node transforms place them; the importer had them 0.2 m to 1.7 m off (dae_fix.py).

Run (headless, see the project's Isaac launch rules for the environment):  python build_usd.py --headless
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dae_fix  # noqa: E402
import kin  # noqa: E402

URDF = kin.URDF
OUT = os.path.join(HERE, "usd")
ENTRY = "h2_plus.usd"
OPTS = dict(fix_base=False, merge_fixed_joints=False, collision_from_visuals=False, collision_type="Convex Hull", self_collision=False,
            merge_mesh=False, robot_type="Humanoid", run_asset_transformer=True, run_multi_physics_conversion=True)


def main():
    import glob
    import shutil
    for old in glob.glob(os.path.join(OUT, "H2_Plus*")):          # the importer never overwrites: it would write H2_Plus_1, _2, ...
        shutil.rmtree(old)
    cfg = UrdfConverterCfg(asset_path=URDF, usd_dir=OUT, force_usd_conversion=True,
                           joint_drive=UrdfConverterCfg.JointDriveCfg(target_type="position", drive_type="force",
                                                                      gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)),
                           **OPTS)
    conv = UrdfConverter(cfg)
    gen = conv.usd_path
    print("[build_usd] converter wrote", gen, flush=True)
    stage = Usd.Stage.Open(gen)
    dp = stage.GetDefaultPrim()
    m = kin.Model(URDF)
    bodies, joints, mass, cols, roots, lim_bad, mass_bad = [], {}, 0.0, {}, [], [], []
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):      # collision prims sit inside instances
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(p.GetPath()))
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(p.GetName())
            mm = float(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0)
            mass += mm
            if p.GetName() in m.mass and abs(mm - m.mass[p.GetName()]) > 1e-7 + 1e-5 * m.mass[p.GetName()]:
                mass_bad.append([p.GetName(), mm, m.mass[p.GetName()]])
        if p.IsA(UsdPhysics.Joint):
            joints[p.GetName()] = p.GetTypeName()
            if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() in m.limits:
                j = UsdPhysics.RevoluteJoint(p)
                lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
                ulo, uhi = [x * 57.29577951308232 for x in m.limits[p.GetName()]]
                if lo is None or abs(lo - ulo) > 1e-3 or abs(hi - uhi) > 1e-3:
                    lim_bad.append([p.GetName(), lo, hi, ulo, uhi])
        if p.HasAPI(UsdPhysics.CollisionAPI):
            ap_ = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) else None
            cols[str(p.GetPath())] = [p.GetTypeName(), ap_]
    # entry file: one prim that references the converter's interface layer
    entry = os.path.join(OUT, ENTRY)
    if os.path.exists(entry):
        os.remove(entry)
    st = Usd.Stage.CreateNew(entry)
    UsdGeom.SetStageUpAxis(st, UsdGeom.GetStageUpAxis(stage))
    UsdGeom.SetStageMetersPerUnit(st, UsdGeom.GetStageMetersPerUnit(stage))
    root = st.DefinePrim("/" + dp.GetName(), "Xform")
    root.GetReferences().AddReference("./" + os.path.relpath(gen, OUT))
    st.SetDefaultPrim(root)
    st.GetRootLayer().Save()
    # visual-only repair (see dae_fix.py): written as overrides in the entry file, the converter's files stay as written
    import numpy as np
    from pxr import Gf
    repaired = []
    for link, path in dae_fix.nested_dae_links(m).items():
        parts = dae_fix.dae_parts(path)
        for p in Usd.PrimRange(st.GetPseudoRoot()):
            if p.GetName() == link and p.GetParent().GetName() == link:
                for c in p.GetChildren():
                    mesh = [x for x in Usd.PrimRange(c, Usd.TraverseInstanceProxies()) if x.GetTypeName() == "Mesh"][0]
                    P = np.array(mesh.GetAttribute("points").Get(), float)
                    ops = {o.GetOpName(): o for o in UsdGeom.Xformable(c).GetOrderedXformOps()}
                    sc = float(ops["xformOp:scale"].Get()[0])
                    fits = [dae_fix.fit(P, Q, sc) for Q in parts if len(Q) == len(P)]
                    fits = [f for f in fits if f[2] < 1e-5]
                    rec = dict(prim=str(c.GetPath()), importer_translate=[round(float(v), 5) for v in ops["xformOp:translate"].Get()])
                    if len(fits) == 1:
                        R, t, resid = fits[0]
                        tr, qo = ops["xformOp:translate"], ops["xformOp:orient"]
                        tr.Set(type(tr.Get())(*[float(v) for v in t]))
                        w, x, y, z = dae_fix.quat_wxyz(R)
                        qo.Set(type(qo.Get())(w, Gf.Vec3d(x, y, z)) if "Quatd" in type(qo.Get()).__name__ else Gf.Quatf(w, Gf.Vec3f(x, y, z)))
                        rec.update(repaired_translate=[round(float(v), 5) for v in t], moved_by_m=round(float(np.linalg.norm(
                            np.array(rec["importer_translate"]) - t)), 4), fit_residual_m=resid)
                    else:
                        rec.update(repaired_translate=None, note="no unique DAE part with these points: left as the importer wrote it")
                    repaired.append(rec)
    st.GetRootLayer().Save()
    # check: every link's visual mesh points (entry file, zero pose) against the vendor STL of the same link
    xc = UsdGeom.XformCache()
    T0 = m.fk({})
    vis_dev = {}
    for p in Usd.PrimRange(st.GetPseudoRoot()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() in m.links and m.vis[p.GetName()]:
            pts = []
            stack = [c for c in p.GetChildren() if c.GetName() not in m.links or c.GetName() == p.GetName()]
            while stack:
                c = stack.pop()
                if c.HasAPI(UsdPhysics.CollisionAPI) or any(x.HasAPI(UsdPhysics.CollisionAPI) for x in Usd.PrimRange(c, Usd.TraverseInstanceProxies())):
                    continue
                for x in Usd.PrimRange(c, Usd.TraverseInstanceProxies()):
                    if x.GetTypeName() == "Mesh":
                        M4 = np.array(xc.GetLocalToWorldTransform(x))
                        v = np.array(x.GetAttribute("points").Get(), float)
                        pts.append(v @ M4[:3, :3] + M4[3, :3])
            if not pts:
                vis_dev[p.GetName()] = None
                continue
            pts = np.concatenate(pts)
            ref = m.mesh_vertices(p.GetName(), "visual") @ T0[p.GetName()][0][0].T + T0[p.GetName()][1][0]
            vis_dev[p.GetName()] = round(float(max(np.abs(pts.min(0) - ref.min(0)).max(), np.abs(pts.max(0) - ref.max(0)).max())), 4)
    vis_far = {k: v for k, v in vis_dev.items() if v is None or v > 0.005}
    print("[build_usd] visual repair", len(repaired), "prims; links whose visual bounds differ from the vendor STL by > 5 mm:", vis_far, flush=True)
    info = dict(urdf=os.path.relpath(URDF, OUT), converter="isaaclab.sim.converters.UrdfConverter (Isaac Lab 3.0.0b2)",
                options=OPTS, generated=os.path.relpath(gen, OUT), entry=ENTRY, default_prim=dp.GetName(),
                up_axis=str(UsdGeom.GetStageUpAxis(stage)), meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                articulation_roots=roots, n_bodies=len(bodies), n_urdf_links=len(m.links), mass_sum_kg=round(mass, 5),
                urdf_mass_sum_kg=round(sum(m.mass.values()), 5), masses_differing_from_urdf=mass_bad,
                n_joints=len(joints), joint_types={t: sum(1 for v in joints.values() if v == t) for t in sorted(set(joints.values()))},
                revolute_limits_differing_from_urdf=lim_bad, missing_bodies=[l for l in m.links if l not in bodies],
                visual_prims_repaired=repaired, visual_bounds_differing_from_vendor_stl_by_more_than_5mm=vis_far,
                n_collision_prims=len(cols),
                collision_kinds={k: sum(1 for v in cols.values() if f"{v[0]}:{v[1]}" == k) for k in sorted({f"{v[0]}:{v[1]}" for v in cols.values()})},
                bodies=bodies, joints=joints, collisions=cols)
    json.dump(info, open(os.path.join(OUT, "build_info.json"), "w"), indent=1)
    print("[build_usd] bodies", len(bodies), "mass", round(mass, 4), "joints", info["joint_types"], "roots", roots, "collisions", len(cols),
          "mass_bad", len(mass_bad), "lim_bad", len(lim_bad), "missing", info["missing_bodies"], flush=True)
    print("[build_usd] DONE", flush=True)


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
    print("[build_usd] FAILED", flush=True)
finally:
    app.close()
