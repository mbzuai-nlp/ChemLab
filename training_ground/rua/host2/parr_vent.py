"""The Parr 4591's gas release valve as the real one stands (12-22/23).  Setting HOST2_PARR_VENT=1; default 0 = the asset as shipped.

Parr 4590 micro reactors, operating instructions 399M (references/manuals/parr_4591/operating_manual__parr_399m_4590_micro_bench_top_reactors.pdf):
"The gas release valve is typically connected to a side opening on the gage adapter.  Gas released from this valve will be drawn from the top of the
reactor" (page 9); the figures of pages 9, 16 and 18 show it: an angle valve (parts list: A146VB, 1/8 NPT) whose stem lies LEVEL, away from the head, with a
black bar handle at its end, beside and below the gauge; a thumb and a finger turn the bar about the stem.

What the asset had: the valve's handle as a bar of 29 x 6 x 5 mm lying ON TOP of an upright valve body, turning about the vertical, 1 mm above the body and
16 mm under the 3-1/2 inch gauge's dial, the gauge's stem 12 mm behind one end: no finger gets round it (measured 12-22: a hand that closes on it has its palm
75 mm inside the instrument; a fingertip held on one end with 13.7 N for 5 s turned it 5.4 degrees against the joint's 1.0 N m s/rad).

Here, on the stage before the physics starts (no file of the asset or of the build changes):
1. the valve gets its bonnet and stem, level, towards the instrument's front (the asset's -y; which way a fitter turns the adapter's side opening is free, the
   front is where the operator stands), from the valve body the asset already has;
2. the handle: a bar 40 mm long and 9.5 mm thick across the stem's end, 60 mm in front of the body's axis, at the body's height: 40 mm in front of the
   gauge's face and its sweep (19 mm about the stem) 14 mm below the dial;
3. the joint turns about the stem, the same quarter turn 0 .. 90 degrees (the asset's range, the text world's vent.open; a needle valve has more turns:
   not changed), opening anticlockwise seen from the handle, as a right-hand valve does;
4. the stem's packing holds the handle by friction, not by a viscous drag: FRICTION_NM, no damping (the lab's own way for hand-turned shafts, part knobs).
Also in the parsed description of the asset (gestures._urdf: the step's facts, the helper's hand place, the judge's goal).

ESTIMATES (no number of these is in the saved manual; Parr gives no drawing of the A146VB): the bar's 40 x 9.5 mm and the 60 mm from the figures of pages 9
and 16 scaled by the 3-1/2 inch gauge; the bar's 5 g (phenolic, 1.36 g/cm3, with its insert); the packing's 0.12 N m (a 1/8 inch needle valve with a PTFE
packing turned with two fingers; makers' catalogues state no figure).  For the asset library: a record of the project."""
from __future__ import annotations

import math
import os

ENV = "HOST2_PARR_VENT"
IID = "parr_4591"
JOINT, LINK, VALVE = "vent_handle_joint", "vent_handle", "vent_valve"
VALVE_AT = (-0.014, -0.012, 0.037)          # the fixed link vent_valve in the lid's frame (asset URDF vent_valve_joint)
BODY = (-0.058, -0.024, 0.069)              # the valve body's middle in the lid's frame (asset: an upright cylinder, radius 6 mm, 22 mm)
BODY_R = 0.006
REACH = 0.060                               # the bar's middle in front of the body's axis, m
BAR = (0.040, 0.0095, 0.0095)               # the bar: along x at 0 (shut), across the stem
BONNET_R = 0.0055
GAP = 0.0005                                # between the bonnet's end and the bar
MASS_KG = 0.005
FRICTION_NM = 0.12
WAS = {"at": (-0.058, -0.024, 0.084), "box": (0.029, 0.006, 0.005)}            # the asset as shipped: what is looked for before anything is written
HANDLE = (BODY[0], BODY[1] - REACH, BODY[2])                                    # the joint and the bar's middle in the lid's frame
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def bonnet() -> tuple:
    """(middle in the lid's frame, length along y) of the bonnet and stem between the body and the bar."""
    y0, y1 = BODY[1] - BODY_R + 0.001, HANDLE[1] + 0.5 * BAR[1] + GAP
    return (BODY[0], 0.5 * (y0 + y1), BODY[2]), y0 - y1


def prism_y(r, y0, y1, n=16):
    """(points, face counts, face indices) of an n-sided prism about the y axis from y0 to y1."""
    pts = [(r * math.cos(2 * math.pi * k / n), y, r * math.sin(2 * math.pi * k / n)) for y in (y0, y1) for k in range(n)]
    cnt, idx = [n, n], list(range(n)) + [n + k for k in reversed(range(n))]
    for k in range(n):
        a, b = k, (k + 1) % n
        cnt.append(4)
        idx += [a, a + n, b + n, b]
    return pts, cnt, idx


def prism_x(r, x0, x1, n=16):
    pts, cnt, idx = prism_y(r, x0, x1, n)
    return [(y, z, x) for x, y, z in pts], cnt, idx          # (x, y, z) -> (y, z, x): the same winding, the axis on x


def describe(iid=IID) -> dict:
    """The repair in the parsed description of the asset (read once per process).  -> what changed."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(iid)
    j = (joints or {}).get(LINK)
    if j is None or j.get("name") != JOINT:
        raise RuntimeError(f"parr vent: the description of {iid} has no {JOINT}")
    if j.get("_parr_vent"):
        return {"description": "already"}
    xyz = tuple(round(HANDLE[i] - VALVE_AT[i], 6) for i in range(3))
    j["origin"], j["axis"], j["_parr_vent"] = (xyz, tuple(j["origin"][1])), (0.0, -1.0, 0.0), True
    links[LINK] = [((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), tuple(BAR))]
    c, ln = bonnet()
    links.setdefault(VALVE, []).append((tuple(round(c[i] - VALVE_AT[i], 6) for i in range(3)), (0.0, 0.0, 0.0), (2 * BONNET_R, round(ln, 6), 2 * BONNET_R)))
    return {"origin_in_vent_valve": xyz, "axis": (0.0, -1.0, 0.0), "bar": BAR}


def repair(stage, root) -> dict:
    """The valve on the stage.  Anything that is not as the shipped asset has it raises: the build's own report names it."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    lid = f"{root}/Geometry/base_link/vessel/lid"
    body, joint = stage.GetPrimAtPath(f"{lid}/{LINK}"), stage.GetPrimAtPath(f"{root}/Physics/{JOINT}")
    box, vis = stage.GetPrimAtPath(f"{lid}/{LINK}/urdf_collision_proxies/{LINK}__collision_0000"), stage.GetPrimAtPath(f"{lid}/{LINK}/{LINK}")
    like, vvis = stage.GetPrimAtPath(f"{lid}/urdf_collision_proxies/{VALVE}__collision_0001"), stage.GetPrimAtPath(f"{lid}/{VALVE}/{VALVE}")
    for name, p in (("handle link", body), ("joint", joint), ("handle box", box), ("handle mesh", vis), ("valve body collider", like), ("valve mesh", vvis)):
        if not p or not p.IsValid():
            raise RuntimeError(f"parr vent: {root}: no {name}")
        if p.IsInstanceProxy():
            raise RuntimeError(f"parr vent: {root}: the {name} is an instance proxy (cannot be written)")
    J = UsdPhysics.RevoluteJoint(joint)
    was = tuple(round(float(c), 4) for c in J.GetLocalPos0Attr().Get())
    if was == tuple(round(c, 4) for c in HANDLE):
        return {"already": True}
    if was != WAS["at"] or str(J.GetAxisAttr().Get()) != "Z":
        raise RuntimeError(f"parr vent: {joint.GetPath()}: at {was} about {J.GetAxisAttr().Get()}, the shipped asset has {WAS['at']} about Z")
    # the joint: at the bar's middle, about the lid's -y (the frame of both sides turned half round about z, so the bodies' rest attitude stays)
    half = Gf.Quatf(0.0, Gf.Vec3f(0.0, 0.0, 1.0))
    J.GetLocalPos0Attr().Set(Gf.Vec3f(*HANDLE))
    J.GetLocalRot0Attr().Set(half)
    J.GetLocalRot1Attr().Set(half)
    J.GetAxisAttr().Set("Y")
    # the handle link: its place, its box, its drawn bar, its mass
    body.GetAttribute("xformOp:translate").Set(type(body.GetAttribute("xformOp:translate").Get())(*HANDLE))
    box.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(BAR[0], 0, 0, 0, 0, BAR[1], 0, 0, 0, 0, BAR[2], 0, 0, 0, 0, 1))
    pts, cnt, idx = prism_x(0.5 * BAR[1], -0.5 * BAR[0], 0.5 * BAR[0])
    m = UsdGeom.Mesh(vis)
    V = Vt.Vec3fArray([Gf.Vec3f(*q) for q in pts])
    m.GetPointsAttr().Set(V)
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray(cnt))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray(idx))
    m.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(V))
    for a in ("normals", "primvars:normals", "primvars:st", "primvars:st:indices", "primvars:normals:indices"):
        if vis.HasAttribute(a):
            vis.GetAttribute(a).Block()          # (the old mesh's per-point values: none for the new points)
    m.CreateSubdivisionSchemeAttr("none")
    api = UsdPhysics.MassAPI(body) if body.HasAPI(UsdPhysics.MassAPI) else UsdPhysics.MassAPI.Apply(body)
    api.CreateMassAttr().Set(float(MASS_KG))
    # the valve's bonnet and stem: one collider like the body's, one drawn prism with the valve's own material
    c, ln = bonnet()
    cyl = UsdGeom.Cylinder.Define(stage, f"{lid}/urdf_collision_proxies/{VALVE}__collision_bonnet")
    q = cyl.GetPrim()
    for s in like.GetAppliedSchemas():
        q.AddAppliedSchema(s)
    for a in like.GetAttributes():
        if a.HasAuthoredValue() and not a.GetName().startswith("xformOp") and a.GetName() not in ("radius", "height", "axis", "extent"):
            q.CreateAttribute(a.GetName(), a.GetTypeName(), a.IsCustom()).Set(a.Get())
    for r in like.GetRelationships():
        if r.HasAuthoredTargets():
            q.CreateRelationship(r.GetName(), r.IsCustom()).SetTargets(r.GetTargets())
    cyl.CreateAxisAttr("Y")
    cyl.CreateRadiusAttr(float(BONNET_R))
    cyl.CreateHeightAttr(float(ln))
    cyl.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-BONNET_R, -0.5 * ln, -BONNET_R), Gf.Vec3f(BONNET_R, 0.5 * ln, BONNET_R)]))
    UsdGeom.Xformable(q).ClearXformOpOrder()
    UsdGeom.Xformable(q).AddTransformOp().Set(Gf.Matrix4d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, c[0], c[1], c[2], 1))
    pts, cnt, idx = prism_y(BONNET_R, c[1] - VALVE_AT[1] - 0.5 * ln, c[1] - VALVE_AT[1] + 0.5 * ln)
    pts = [(x + c[0] - VALVE_AT[0], y, z + c[2] - VALVE_AT[2]) for x, y, z in pts]
    dm = UsdGeom.Mesh.Define(stage, f"{lid}/{VALVE}/{VALVE}_bonnet")
    V = Vt.Vec3fArray([Gf.Vec3f(*p_) for p_ in pts])
    dm.CreatePointsAttr(V)
    dm.CreateFaceVertexCountsAttr(Vt.IntArray(cnt))
    dm.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    dm.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(V))
    dm.CreateSubdivisionSchemeAttr("none")
    bind = vvis.GetRelationship("material:binding")
    if bind and bind.HasAuthoredTargets():
        UsdShade.MaterialBindingAPI.Apply(dm.GetPrim())
        dm.GetPrim().CreateRelationship("material:binding", False).SetTargets(bind.GetTargets())
    return {"handle_in_lid": HANDLE, "axis": "-y of the lid", "bar": BAR, "bonnet": (c, round(ln, 4)), "mass_kg": MASS_KG}


def regroup(actuators: dict):
    """The joint out of its actuator group into one of its own: the group's values, friction FRICTION_NM, no damping (the lab's own function of part knobs)."""
    from matterix_tasks.chemlab_embodied import phys1214_knobs as K

    row = {"friction": FRICTION_NM, "dynamic": FRICTION_NM, "damping": 0.0, "control": "valve"}
    return K.regroup(dict(actuators), {"joints": {JOINT: row}, "all_joints": ALL_JOINTS})


ALL_JOINTS = ["knob_release_knob", "vessel_joint", "lid_joint", "split_ring_left_joint", "split_ring_right_joint", "drop_band_joint", "stirrer_joint", "vent_handle_joint",
              "gauge_needle_joint", "key_down_joint", "key_up_joint", "heater_switch_joint", "motor_switch_joint", "speed_knob_joint", "power_switch_joint"]   # the asset's (part joints' table)


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart): before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def apply(built):
        """Once per scene build, before the env is made: the joint's friction in the asset's actuator groups."""
        out = {}
        for name, cfg in (getattr(built, "articulated_assets", None) or {}).items():
            if IID not in str(name) and IID not in str(getattr(getattr(cfg, "spawn", None), "usd_path", "")):
                continue
            acts = getattr(cfg, "actuators", None)
            if not acts:
                continue
            new, applied, notes = regroup(acts)
            if applied:
                cfg.actuators = new
            out[str(name)] = {"applied": applied, "notes": notes}
        print(f"[host2] parr vent: the handle's friction: {out}", flush=True)
        return out

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1]:
                DONE[str(root)] = repair(stage, str(root))
                print(f"[host2] parr vent: {root}: {DONE[str(root)]}; description: {describe()}", flush=True)
