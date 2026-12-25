"""The 10 mL syringe's plunger as a part that slides.  Setting HOST2_SYRINGE_PLUNGER=1; default 0 = the lab as before.

What was wrong: the build's BD 10 mL Luer-Lok syringe (chemsim_labware/bd_luerlok_syringe_10ml_302995/body.usda) is ONE rigid body with its plunger pushed in (rod and
thumb disc are two colliders of that body).  A draw is "the fingers slide away from the still disc" (rua/host2/syringe_hand.py), and the PLGA task's four "Pour all of the
liquid from syringe_10ml_N" are paid for leaning the syringe to 95 deg.  A real syringe gives and takes liquid only as its plunger moves.

What this makes of it, at the spawn, before the physics starts (no file of the build changes; after rua/host2/tongs_hinge.py, the same pattern):
  two bodies   the barrel = the build's own body (same prim, same frame: origin at the tip end, z toward the plunger); the plunger = a new body beside it
               (<name>_plunger): rod and thumb disc with the sizes the model's own two colliders have, the rod as long as the barrel so that it stays in the barrel
               over the whole stroke.  The barrel's own rod and disc colliders are switched off and not drawn.
  one joint    a sliding joint along the syringe's axis: 0 = pushed in, upper stop = the stroke of the brim volume (V / (pi r_bore^2)); friction = a brake toward
               standstill that gives at most FRICTION_N.  Barrel and plunger do not collide with each other: the stops are the joint's.
  the amount   what the plunger has moved is what has flowed: travel x pi r_bore^2 (volume_of / travel_of, the build's own bore).
Every number with its source: PUBLISHED / BUILD / ESTIMATED below.  What is NOT made: the liquid's own pressure (a blocked tip does not hold the plunger), the Luer-Lok
thread, air drawn in when the tip is out of the liquid (the judge refuses such a draw; the plunger moves all the same)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_SYRINGE_PLUNGER"
P_SUFFIX = "_plunger"
JOINT = "plunger_joint"
TYPES = ("labware.bd_luerlok_syringe_10ml_302995", "labware.bd_luer_lok_syringe_10ml_302995")       # the two type ids of the same B-D REF 302995 (tool_specs.SYRINGES)
MARK = "syringe_10ml"            # the room's own names of these syringes (syringe_10ml_1 ..); the model's file name carries 302995
STATE: dict = {"bodies": {}, "spawned": [], "installed": None}

PUBLISHED = {
    "maker": "Becton Dickinson", "ref": "302995", "name": "BD Luer-Lok syringe 10 mL",          # bd.com product page 302995 (read 12-24): 10 mL, Luer-Lok tip, 0.2 mL graduations
    "bore_d_m": 0.01443,         # New Era NE-1000 pump manual, table 12.7 "B-D 10 mL: 14.43 mm" (the build's source: tool_specs.SOURCES chemsim_syringes)
}
BUILD = {
    # matterix chemlab_embodied/assets/tool_specs.SYRINGES (the row of REF 302995) and build_tool_assets.PLUNGER_KG; read again at run time, these are the fallback
    "bore_r_m": 0.007215, "brim_m3": 10.0e-6, "barrel_z": (0.009, 0.0761), "flange_top_z": 0.0781, "plunger_kg": 0.00035,
    "pull_n": (2.0, 5.0),        # tool_specs.SYRINGE_FIXTURE's assumption: "the hold against the plunger pull (2 - 5 N)"
}
ESTIMATED = {
    "friction_n": 5.0,
    # the force that keeps the plunger moving (and starts it): NO maker's number for REF 302995 was found.  Taken: 5 N = the upper end of the build's own assumption (2 - 5 N)
    # and inside the 4.3 - 7.5 N measured on plastic syringes with elastomer stoppers in US 10,918,800 (break-out about 5.5 N, glide about 5.0 N: another maker's
    # plunger, not BD's).  ISO 7886-1 Annex E is the test method (100 mm/min, water-filled); its limit values were not read.  One number for starting and gliding.
    "stick_n_m": 1.0e5,
    "brake_n_s_m": 30.0,
    # numerical, not a claim about the stopper: the friction is a short spring between the plunger and the place where it was left (the anchor), limited to friction_n; the
    # anchor follows as soon as the plunger has been moved further than friction_n / stick_n_m = 0.05 mm (stick()).  So the plunger stays where it is left, gives way to more
    # than friction_n and springs back at most 0.05 mm.  brake_n_s_m damps that spring.  A first version was a brake on the speed alone (5e4 N s/m, 5 N): measured in
    # the lab the plunger then sank 0.043 mm in every physics step under its own 0.35 g (5.4 mm/s; = g dt^2 / 16, the solver's 16 part steps), whatever the limit; with the
    # anchor: 15.7955 mm -> 15.7956 mm in 240 steps (x11.py).
    "sleep_threshold": 5.0e-5,
    # PhysX's own default, as every vessel of the lab has it (0 = never at rest).  A touch wakes it.
    "turn_damping_1_s": 25.0,
    # The syringe stands on its tip's collar (9.5 mm across, middle of mass 47 mm up: over at 5.7 deg).  12-25: the simulator FEEDS its rocking: leaned 1.5 deg and let go with nothing near it,
    # 3 of 4 rocked higher and higher and fell within 1 to 5 s, the build's one-piece barrel the same (leaned 1.5 deg 1 of 4, 3 deg 3 of 4); so one set down upright by a hand fell after the hand had gone
    # (PLGA 385 twice, 390 once).  Solver counts, contact offset, depenetration speed and gyroscopic forces changed nothing.  With 25 1/s of turning damping (the build: 0.05) it stands again within half a
    # second from 3 and 4.5 deg, 12 of 12; with 10 it goes on rocking at 2 deg.  A hand feels nothing of it (4e-5 N m at 1 rad/s); a fall from its foot takes about a fifth longer.
    "end_stop": "the upper stop is the travel of the build's brim volume (10 mL: 61.2 mm); a real 302995 lets the stopper go some mm past its 10 mL mark",
    "plunger_kg": 0.0030,
    # OURS, from its shape, no data sheet: a cross of two 1.2 mm ribs 9.4 mm wide and 75 mm long (1.6 cm3) and the thumb disc (0.4 cm3) in polypropylene at 0.905 g/cm3 = 1.8 g, the rubber stopper
    # 14.4 mm across and 8 mm high, hollow (0.9 cm3 at 1.2 g/cm3) = 1.1 g.  The build's number (tool_specs, 'assumed') is 0.35 g, a tenth.  12-25: with 0.35 g two fingers that closed on the disc
    # pushed the plunger 1.6 to 6.5 mm PAST its inner stop and slid off (4 of 4: the solver cannot hold a stop between a finger's drive and a third of a gram); with 3 g the stop holds and the fingers
    # stand on the disc's edge (3 of 3, 13.7 to 14.6 mm apart), as they do on the one-piece syringe.  The barrel keeps the build's mass (4.5 g).
}
FOLLOW_AXIS_TOL_M = 0.002        # ours: the plunger further than this beside the barrel's axis (or past a stop by more) = the lab has set the barrel somewhere: the plunger is set after it
FOLLOW_TILT_TOL = 0.05           # ... or turned against it by more than this (rad)


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def draws() -> bool:
    """2 = a draw is judged by the plunger's own way as well (PlungerDraw).  1 = the emptyings only; a draw stays with the lab's other judges (rua/host2/syringe_hand.py:
    the pulling hand's way), as it is without this switch: no hand has pulled the plunger by its disc far enough yet (12-25: 6 mm of 29.3 mm, then the fingers slid off)."""
    return os.environ.get(ENV, "0") == "2"


# ---------------------------------------------------------------------------------------------------------------- pure
def travel_of(volume_m3, bore_r_m=BUILD["bore_r_m"]) -> float:
    """The plunger's way (m) for a volume: V / (pi r^2) (as rua/isaac/syringe_rua.travel_of)."""
    return float(volume_m3) / (math.pi * float(bore_r_m) ** 2)


def volume_of(travel_m, bore_r_m=BUILD["bore_r_m"]) -> float:
    """The volume (m3) a way of the plunger moves."""
    return float(travel_m) * math.pi * float(bore_r_m) ** 2


def stroke(sy=None) -> float:
    """The joint's upper stop: the way of the brim volume."""
    sy = sy or BUILD
    return travel_of(sy.get("brim_m3", BUILD["brim_m3"]), sy.get("bore_r_m", BUILD["bore_r_m"]))


def quat_mat(q):
    """3x3 (lists) of a quaternion x y z w."""
    x, y, z, w = (float(c) for c in q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def rel(pa, qa, pb, qb) -> dict:
    """What the two bodies' poses say (positions m, quaternions x y z w, one frame): the plunger's way along the barrel's axis (0 = pushed in), how far it is beside
    that axis, the angle between the two axes, the barrel's axis (toward the plunger)."""
    Ra, Rb = quat_mat(qa), quat_mat(qb)
    az, bz = [Ra[i][2] for i in range(3)], [Rb[i][2] for i in range(3)]
    d = [float(pb[i]) - float(pa[i]) for i in range(3)]
    s = sum(d[i] * az[i] for i in range(3))
    side = math.sqrt(max(0.0, sum(c * c for c in d) - s * s))
    return {"travel_m": s, "beside_m": side, "tilt_rad": math.acos(max(-1.0, min(1.0, sum(az[i] * bz[i] for i in range(3))))), "axis": az}


def pose_at(pa, qa, s) -> tuple:
    """The plunger's pose (p, q x y z w) in the barrel at the way s."""
    R = quat_mat(qa)
    return [float(pa[i]) + R[i][2] * float(s) for i in range(3)], tuple(float(c) for c in qa)


def strayed(r, upper) -> bool:
    """Is the plunger no longer in its barrel (the lab set the barrel somewhere)?"""
    return r["beside_m"] > FOLLOW_AXIS_TOL_M or r["tilt_rad"] > FOLLOW_TILT_TOL or r["travel_m"] < -FOLLOW_AXIS_TOL_M or r["travel_m"] > upper + FOLLOW_AXIS_TOL_M


def flow(s0, s1, bore_r_m=BUILD["bore_r_m"]) -> float:
    """m3 that went INTO the syringe while the plunger went from s0 to s1 (negative: out of it)."""
    return volume_of(float(s1) - float(s0), bore_r_m)


def table() -> dict:
    return {"published": PUBLISHED, "build": BUILD, "estimated": ESTIMATED, "stroke_mm": round(1e3 * stroke(), 2), "mm_per_ml": round(1e3 * travel_of(1e-6), 3)}


# ---------------------------------------------------------------------------------------------------------------- the stage, at the spawn
def is_syringe(prim) -> bool:
    """The build's 10 mL syringe: a body with the five colliders of its model (barrel, tip, flange, rod, disc) whose name or reference says so."""
    c = prim.GetChild("collisions")
    if not c or not all(c.GetChild(n) for n in ("c000", "c001", "c002", "c003", "c004")) or c.GetChild("c005"):
        return False
    if MARK in prim.GetName():
        return True
    try:
        return any("302995" in str(a) for a in prim.GetPrimStack())
    except Exception:  # noqa: BLE001
        return False


def _schema(prim, name, attrs):
    from pxr import Sdf

    if name not in prim.GetAppliedSchemas():
        prim.AddAppliedSchema(name)
    for k, (typ, v) in attrs.items():
        prim.CreateAttribute(k, getattr(Sdf.ValueTypeNames, typ), custom=False).Set(v)


def _range(stage, prim, frame):
    """((x0, y0, z0), (x1, y1, z1)) of a prim's meshes (their points; a collider's mesh is not drawn, so the bound cache skips it) in the frame of ``frame``."""
    from pxr import Usd, UsdGeom

    inv = UsdGeom.Xformable(frame).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for q in Usd.PrimRange(prim):
        if not q.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Xformable(q).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
        for v in UsdGeom.Mesh(q).GetPointsAttr().Get() or ():
            w = m.Transform(type(m.ExtractTranslation())(float(v[0]), float(v[1]), float(v[2])))
            for i in range(3):
                lo[i], hi[i] = min(lo[i], float(w[i])), max(hi[i], float(w[i]))
    return tuple(lo), tuple(hi)


def author(stage, root, sy=None) -> dict:
    """The build's one-piece syringe at ``root`` gets its plunger as a second body on a sliding joint.  Before the physics starts.  -> what was written."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    sy = dict(BUILD, **(sy or {}))
    rp = stage.GetPrimAtPath(root)
    body = next((p for p in Usd.PrimRange(rp) if p.HasAPI(UsdPhysics.RigidBodyAPI)), rp)
    ppath = Sdf.Path(str(root)).GetParentPath().AppendChild(Sdf.Path(str(root)).name + P_SUFFIX)
    if stage.GetPrimAtPath(ppath).IsValid():
        return {"skipped": "there already", "plunger": str(ppath)}
    col = body.GetChild("collisions") if body.GetChild("collisions") else rp.GetChild("collisions")
    rod0, disc0 = col.GetChild("c003"), col.GetChild("c004")
    (rx0, ry0, rz0), (rx1, ry1, rz1) = _range(stage, rod0, body)
    (dx0, dy0, dz0), (dx1, dy1, dz1) = _range(stage, disc0, body)
    if not all(math.isfinite(v) for v in (rx0, ry0, rz0, rx1, ry1, rz1, dx0, dy0, dz0, dx1, dy1, dz1)) or rz0 < sy["flange_top_z"] - 0.002 or dz0 < rz1 - 0.002:
        return {"error": f"the model's rod / disc are not where the build's table has them (rod z {rz0:.4f}..{rz1:.4f}, disc z {dz0:.4f}..{dz1:.4f})"}
    mesh0 = next((p for p in Usd.PrimRange(rod0) if p.HasAPI(UsdPhysics.CollisionAPI)), rod0)
    mat = UsdShade.MaterialBindingAPI(mesh0).GetDirectBinding("physics").GetMaterial()
    off = []
    for c in (rod0, disc0):                                             # the barrel's own rod and disc: no collider any more
        for p in Usd.PrimRange(c):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
                off.append(str(p.GetPath())[len(str(root)):])
    hidden = []
    for v in body.GetChildren():                                        # a drawn part that lies wholly over the flange is the plunger's: not drawn with the barrel
        if v.IsA(UsdGeom.Mesh) and v.GetName().startswith("visual"):
            (_a, _b, vz0), (_c, _d, vz1) = _range(stage, v, body)
            if vz0 >= sy["flange_top_z"] - 0.0005:
                UsdGeom.Imageable(v).MakeInvisible()
                hidden.append(v.GetName())
    px = UsdGeom.Xform.Define(stage, ppath)                             # the plunger: beside the barrel, in the barrel's own frame (pushed in)
    m = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    par = stage.GetPrimAtPath(ppath.GetParentPath())
    if par and par.IsA(UsdGeom.Xformable):
        m = m * UsdGeom.Xformable(par).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    t = Gf.Transform(m)
    px.AddTranslateOp().Set(Gf.Vec3d(t.GetTranslation()))
    px.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(t.GetRotation().GetQuat())
    sc = t.GetScale()
    if max(abs(float(sc[i]) - 1.0) for i in range(3)) > 1e-6:
        px.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(sc))
    pp = px.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(pp)
    for name in body.GetAppliedSchemas():                               # what the build gave the syringe's body (solver counts, contact reporting) the plunger has too
        if name.startswith("Physx") and name not in pp.GetAppliedSchemas():
            pp.AddAppliedSchema(name)
    for a in body.GetAttributes():
        if a.GetName().startswith(("physxRigidBody:", "physxContactReport:")) or a.GetName() in ("physics:rigidBodyEnabled", "physics:kinematicEnabled"):
            v = a.Get()
            if v is not None:
                pp.CreateAttribute(a.GetName(), a.GetTypeName(), custom=False).Set(v)
    _schema(pp, "PhysxContactReportAPI", {"physxContactReport:threshold": ("Float", 0.0)})
    for p in (body, pp):
        _schema(p, "PhysxRigidBodyAPI", {"physxRigidBody:solverPositionIterationCount": ("Int", 16), "physxRigidBody:solverVelocityIterationCount": ("Int", 2),
                                         "physxRigidBody:maxDepenetrationVelocity": ("Float", 1.0), "physxRigidBody:sleepThreshold": ("Float", float(ESTIMATED["sleep_threshold"])),
                                         "physxRigidBody:angularDamping": ("Float", float(ESTIMATED["turn_damping_1_s"]))})
    colour = None
    for v in body.GetChildren():
        if v.IsA(UsdGeom.Mesh) and v.GetName() in hidden:
            colour = UsdGeom.Gprim(v).GetDisplayColorAttr().Get()
    rod_side = (rx1 - rx0, ry1 - ry0)
    z_lo = float(sy["barrel_z"][0])                                     # the rod reaches down to the barrel's floor when pushed in: its stopper end
    parts = {"rod": ("box", (0.5 * (rx0 + rx1), 0.5 * (ry0 + ry1), 0.5 * (z_lo + rz1)), (rod_side[0], rod_side[1], rz1 - z_lo)),
             "disc": ("cyl", (0.5 * (dx0 + dx1), 0.5 * (dy0 + dy1), 0.5 * (dz0 + dz1)), (0.25 * ((dx1 - dx0) + (dy1 - dy0)), dz1 - dz0))}
    for n, (kind, c, z) in parts.items():
        path = f"{ppath}/p_{n}"
        if kind == "box":
            g = UsdGeom.Cube.Define(stage, path)
            g.CreateSizeAttr(1.0)
            g.AddTranslateOp().Set(Gf.Vec3d(*c))
            g.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in z]))
        else:
            g = UsdGeom.Cylinder.Define(stage, path)
            g.CreateAxisAttr("Z")
            g.CreateRadiusAttr(float(z[0]))
            g.CreateHeightAttr(float(z[1]))
            g.AddTranslateOp().Set(Gf.Vec3d(*c))
        if colour:
            g.CreateDisplayColorAttr(colour)
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        offs = {}
        for k in ("physxCollision:contactOffset", "physxCollision:restOffset"):
            a = mesh0.GetAttribute(k)
            if a and a.Get() is not None:
                offs[k] = ("Float", float(a.Get()))
        _schema(g.GetPrim(), "PhysxCollisionAPI", offs or {"physxCollision:contactOffset": ("Float", 0.002), "physxCollision:restOffset": ("Float", 0.0)})
        if mat:
            UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    kg = float(ESTIMATED["plunger_kg"])
    vr, vd = parts["rod"][2][0] * parts["rod"][2][1] * parts["rod"][2][2], math.pi * parts["disc"][2][0] ** 2 * parts["disc"][2][1]
    zc = (vr * parts["rod"][1][2] + vd * parts["disc"][1][2]) / (vr + vd)
    L = rz1 - z_lo + (dz1 - dz0)
    api = UsdPhysics.MassAPI.Apply(pp)
    api.CreateMassAttr().Set(kg)
    api.CreateCenterOfMassAttr().Set(Gf.Vec3f(0.0, 0.0, float(zc)))
    ixx = kg * (L * L / 12.0 + rod_side[0] ** 2 / 12.0)
    api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(float(ixx), float(ixx), float(kg * (rod_side[0] ** 2 + rod_side[1] ** 2) / 12.0)))
    api.CreatePrincipalAxesAttr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    up = stroke(sy)
    jp = f"{root}/{JOINT}"
    if stage.GetPrimAtPath(jp).IsValid():
        stage.RemovePrim(jp)
    j = UsdPhysics.PrismaticJoint.Define(stage, jp)
    j.CreateBody0Rel().SetTargets([body.GetPath()])
    j.CreateBody1Rel().SetTargets([ppath])
    j.CreateAxisAttr("Z")
    for f in (j.CreateLocalPos0Attr, j.CreateLocalPos1Attr):
        f(Gf.Vec3f(0.0, 0.0, 0.0))
    for f in (j.CreateLocalRot0Attr, j.CreateLocalRot1Attr):
        f(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    j.CreateLowerLimitAttr(0.0)
    j.CreateUpperLimitAttr(float(up))
    j.CreateCollisionEnabledAttr(False)
    j.CreateExcludeFromArticulationAttr(True)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear")                # the stopper's friction: a brake toward standstill that gives at most the friction force
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(float(ESTIMATED["stick_n_m"]))
    d.CreateDampingAttr(float(ESTIMATED["brake_n_s_m"]))
    d.CreateTargetPositionAttr(0.0)                                      # the anchor: where the plunger was left (stick() moves it)
    d.CreateTargetVelocityAttr(0.0)
    d.CreateMaxForceAttr(float(ESTIMATED["friction_n"]))
    return {"name": Sdf.Path(str(root)).name, "barrel": str(body.GetPath()), "plunger": str(ppath), "joint": jp, "colliders_off": off, "not_drawn": hidden,
            "rod_mm": [round(1e3 * v, 2) for v in parts["rod"][2]], "disc_r_t_mm": [round(1e3 * v, 2) for v in parts["disc"][2]], "disc_centre_z_mm": round(1e3 * parts["disc"][1][2], 2),
            "stroke_mm": round(1e3 * up, 2), "friction_n": ESTIMATED["friction_n"], "plunger_kg": kg}


class PlungerPart:
    """host2's entry in the build's part list (as tongs_hinge.HingePart)."""
    ON_SPAWN_KINDS = ("objects",)
    ON_SPAWN_LAST = True

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            p = stage.GetPrimAtPath(root)
            if not p.IsValid() or not is_syringe(p):
                continue
            try:
                r = author(stage, str(root))
            except Exception as exc:  # noqa: BLE001 - said in the log; the syringe stays the build's one piece
                r = {"error": f"{type(exc).__name__}: {exc}"[:300], "root": str(root)}
            STATE["spawned"].append(r)
            print(f"[host2] syringe plunger: {r}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- in the simulator
def _np(v):
    import numpy as np

    if hasattr(v, "torch"):
        v = v.torch
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    if hasattr(v, "numpy"):
        return np.asarray(v.numpy())
    return np.asarray(v)


def _like(t, a, kind):
    if hasattr(t, "cpu"):
        import torch

        return torch.tensor(a, device=t.device)
    if type(t).__module__.startswith("warp"):
        import warp as wp

        return wp.array(a, dtype=kind(wp), device=t.device)
    return a


def _sim_view():
    from isaaclab_physx.physics import PhysxManager

    return PhysxManager.get_physics_sim_view()


def _poses(b) -> tuple:
    """(pa, qa, pb, qb) of barrel and plunger, the simulator's world frame, quaternions x y z w."""
    out = []
    for k in ("va", "vb"):
        x = _np(b[k].get_transforms()).reshape(-1)[:7].astype(float)
        out += [[float(c) for c in x[:3]], tuple(float(c) for c in x[3:7])]
    return tuple(out)


def now(name) -> dict | None:
    """rel() of the named syringe now, with the volume its plunger's way stands for; None when it has no plunger of its own in this room."""
    b = STATE["bodies"].get(name)
    if b is None:
        return None
    r = rel(*_poses(b))
    r["volume_ml"] = 1e6 * volume_of(r["travel_m"], b["bore_r_m"])
    r["stroke_m"] = b["stroke_m"]
    return r


def slip_m() -> float:
    """How far the plunger is from its anchor when the friction force is reached."""
    return float(ESTIMATED["friction_n"]) / float(ESTIMATED["stick_n_m"])


def anchor_after(s, a, lim, stroke_m) -> float:
    """The anchor after the plunger stands at s: where it was while the plunger is within lim of it (it sticks), else lim behind the plunger (it has slipped; the friction
    force stays against the move), inside the stops."""
    d = float(s) - float(a)
    if abs(d) <= lim:
        return float(a)
    return min(max(float(s) - (lim if d > 0 else -lim), 0.0), float(stroke_m))


def _anchor(b, a) -> None:
    """The anchor written to the joint's drive (only when it changes)."""
    a = float(a)
    if b.get("anchor") is not None and abs(a - b["anchor"]) < 1e-7:
        return
    at = b.get("anchor_attr")
    if at is None:
        import isaaclab.sim as sim_utils

        at = b["anchor_attr"] = sim_utils.get_current_stage().GetPrimAtPath(b["a"] + "/" + JOINT).GetAttribute("drive:linear:physics:targetPosition")
    at.Set(a)
    b["anchor"] = a
    b["anchored"] = b.get("anchored", 0) + 1


def stick(name, s=None) -> float | None:
    """One look of the friction: the anchor follows a plunger that was moved further than slip_m().  -> the anchor."""
    b = STATE["bodies"].get(name)
    if b is None:
        return None
    if s is None:
        s = rel(*_poses(b))["travel_m"]
    _anchor(b, anchor_after(s, b.get("anchor") or 0.0, slip_m(), b["stroke_m"]))
    return b["anchor"]


def set_travel(name, s) -> bool:
    """The plunger set into its barrel at the way s (clamped to the stops), at rest.  For the lab's own settings (a helper's step, an instrument that pushed it, a reset)."""
    import numpy as np

    b = STATE["bodies"].get(name)
    if b is None:
        return False
    pa, qa, _pb, _qb = _poses(b)
    p, q = pose_at(pa, qa, min(max(float(s), 0.0), b["stroke_m"]))
    t = b["vb"].get_transforms()
    i = _like(t, np.array([0], np.int32), lambda wp: wp.int32)
    b["vb"].set_transforms(_like(t, np.array([[*p, *q]], np.float32), lambda wp: wp.float32), i)
    b["vb"].set_velocities(_like(t, np.zeros((1, 6), np.float32), lambda wp: wp.float32), i)
    b["set"] = b.get("set", 0) + 1
    b["last_s"] = min(max(float(s), 0.0), b["stroke_m"])
    _anchor(b, b["last_s"])
    return True


def follow(name) -> bool:
    """The plunger set back into its barrel when the lab has set the barrel somewhere (a place, a hand-over, a reset): its last way kept.  True when it was set."""
    b = STATE["bodies"].get(name)
    if b is None:
        return False
    r = rel(*_poses(b))
    if not strayed(r, b["stroke_m"]):
        b["last_s"] = min(max(r["travel_m"], 0.0), b["stroke_m"])
        stick(name, r["travel_m"])
        return False
    set_travel(name, b.get("last_s", 0.0))
    try:                                           # a pose written past with_barrel() and one step of the joint pulling the two together: the barrel is at least stood still
        import numpy as np

        t = b["va"].get_transforms()
        b["va"].set_velocities(_like(t, np.zeros((1, 6), np.float32), lambda wp: wp.float32), _like(t, np.array([0], np.int32), lambda wp: wp.int32))
    except Exception:  # noqa: BLE001
        pass
    b["followed"] = b.get("followed", 0) + 1
    return True


def with_barrel(asset, name) -> list:
    """The lab sets a thing somewhere by writing its pose (the asset's write_root_..pose.. / ..state.. functions).  A barrel written alone leaves its plunger behind for
    one step, and the joint then throws both (played 12-24: three of four syringes 60 to 120 m away after the helper's places).  On THIS syringe's own asset object
    each of those functions sets the plunger into the barrel right after it has written, at the way it had, at rest.  -> the functions' names."""
    done = []
    for m in dir(asset):
        if not m.startswith("write_root") or not ("pose" in m or "state" in m):
            continue
        f0 = getattr(asset, m, None)
        if not callable(f0) or getattr(f0, "_knob7", False):
            continue

        def after(*args, _f=f0, **kw):
            r = _f(*args, **kw)
            b = STATE["bodies"].get(name)
            if b is not None:
                try:
                    set_travel(name, b.get("last_s", 0.0))
                    b["with_barrel"] = b.get("with_barrel", 0) + 1
                except Exception as exc:  # noqa: BLE001 - said once; the step hook's follow() is still there
                    STATE["with_barrel_error"] = f"{type(exc).__name__}: {exc}"[:200]
            return r

        after._knob7 = True
        try:
            setattr(asset, m, after)
            done.append(m)
        except Exception:  # noqa: BLE001
            pass
    return done


RECORD_EVERY = 25                # ours: every so many steps of the lab the recorded volume of each syringe is looked at


def recorded(inner, name) -> bool:
    """When the lab's RECORD of a syringe's volume has changed (a helper's step, the instrument that pushed its plunger, the amount booked at a step's end), the plunger is
    set to that volume's way: between the hands' own moves the record and the plunger never say two things.  A plunger the hands moved without the record changing
    stays where they left it.  True when it was set."""
    b = STATE["bodies"].get(name)
    if b is None:
        return False
    v = record_ml(inner, b.get("cid"), name)
    if v is None or (b.get("rec_ml") is not None and abs(v - b["rec_ml"]) < 1e-4):
        return False
    b["rec_ml"] = v
    want = min(travel_of(v * 1e-6, b["bore_r_m"]), b["stroke_m"])
    if abs(rel(*_poses(b))["travel_m"] - want) <= SYNC_TOL_M:
        return False
    set_travel(name, want)
    b["by_record"] = b.get("by_record", 0) + 1
    return True


def felt(objects: dict) -> dict:
    """rua/host2/bodies.py rewatch ({name: body path} of what the body's hands are to feel): a syringe's plunger is felt with its barrel.  {} without one; never raises."""
    try:
        return {n + P_SUFFIX: b["b"] for n, b in STATE["bodies"].items() if n in objects and n + P_SUFFIX not in objects}
    except Exception:  # noqa: BLE001
        return {}


def with_own(names) -> tuple:
    """The names of things a hand's look leaves out, and with every syringe among them its plunger: it is part of the syringe.  12-25 (seen 14:08 at PLGA k 211): the plunger stands on the syringe's axis
    as a body of its own, so every hold round the barrel was refused by it and the text said "No hand was found" where the hand has room.  A room without such a syringe: the names as they are."""
    return (*names, *(n + P_SUFFIX for n in names if n in STATE["bodies"] and n + P_SUFFIX not in names))


def whole_name(n):
    """A plunger by its syringe's name; any other name as it is."""
    return n[:-len(P_SUFFIX)] if isinstance(n, str) and n.endswith(P_SUFFIX) and n[:-len(P_SUFFIX)] in STATE["bodies"] else n


def chain(cls) -> list:
    """The body's questions about what goes with a named thing, answered for a syringe with a plunger (as tongs_hinge.chain): `fitted` (whose finger forces count for the
    grip), `screwed` (whose contact with the arm is no meeting with the world), and the name of what a hand grips / holds: the syringe, also with the fingers on its plunger."""
    done = []
    for k in ("fitted", "screwed"):
        if k not in cls.__dict__:
            continue
        f0 = cls.__dict__[k].__func__
        f0 = getattr(f0, "_knob7_base", f0)

        def more(name, _f=f0):
            return (*_f(name), *((name + P_SUFFIX,) if name in STATE["bodies"] else ()))

        more._knob7_base = f0
        setattr(cls, k, staticmethod(more))
        done.append(k)
    for k in ("_gripped_now", "_holding_now"):
        if k not in cls.__dict__:
            continue
        f0 = cls.__dict__[k]
        f0 = getattr(f0, "_knob7_base", f0)

        def one(self, side, _f=f0):
            return whole_name(_f(self, side))

        one._knob7_base = f0
        setattr(cls, k, one)
        done.append(k)
    if "_finger_on" in cls.__dict__:                                      # (unitree_g1d_dex3) a finger on the barrel and one on the plunger are on ONE syringe, wherever it stands and whoever else has it
        f0 = cls.__dict__["_finger_on"]
        f0 = getattr(f0, "_knob7_base", f0)

        def whole(self, side, name, _f=f0):
            own = _f(self, side, name)
            if name not in STATE["bodies"] or name + P_SUFFIX not in self.obj_names:
                return own
            rod = _f(self, side, name + P_SUFFIX)
            if not any(rod.values()):
                return own
            k = self.obj_names.index(name)                                # the barrel's own (_f has the plunger's in it already where nothing but this hand carries the syringe)
            return one_syringe({f: _norm(sum(self.f_mat[self.si[l], k] for l in ls)) for f, ls in self.finger_links[side].items()}, rod)

        whole._knob7_base = f0
        cls._finger_on = whole
        done.append("_finger_on")
    if "_gripped" in cls.__dict__:                                       # (unitree_h2plus)
        g0 = cls.__dict__["_gripped"]
        g0 = getattr(g0, "_knob7_base", g0)

        def grips(self, side, _g=g0):
            out = whole_name(_g(self, side))
            if out is None and hasattr(self, "onames"):
                from rua.bodies.unitree_h2plus import spec as S2
                for n in STATE["bodies"]:
                    ks = [self.onames.index(m) for m in (n, n + P_SUFFIX) if m in self.onames]
                    on = {f: any(_norm(self.mat[self.cl[(side, f)], k].sum(0)) > S2.TOUCH_N for k in ks) for f in S2.FINGERS}
                    if on["thumb"] and any(v for f, v in on.items() if f != "thumb"):
                        self.grip_keep[side] = out = n
                        break
            return out

        grips._knob7_base = g0
        cls._gripped = grips
        done.append("_gripped")
    return done


def said(name: str) -> str:
    """The plunger as a finger that stopped on it is told: "the plunger of syringe_10ml_2", not its body's name on the stage.  Any other name as it is."""
    n = name[:-len(P_SUFFIX)] if name.endswith(P_SUFFIX) else ""
    return next((f"the plunger of {k}" for k in STATE["bodies"] if n == k or n.endswith("_" + k)), name)


def _norm(v) -> float:
    return float(sum(float(c) ** 2 for c in v) ** 0.5)


def one_syringe(barrel, plunger) -> dict:
    """N per finger on a syringe: on its barrel and on its plunger together.  12-25 (an earlier check: a pick at the barrel's middle, thumb on the barrel, index on the plunger's rod inside it: "holding nothing"; as one
    piece, before the plunger was a body of its own, the same closing was a hold).  Pure."""
    return {f: float(barrel[f]) + float(plunger.get(f, 0.0)) for f in barrel}


def install(inner, bs=None) -> dict:
    """At a task's opening (rua/host2/room/port.py; bs = the body's session): the room's syringes with a plunger found, the lab's readers told.  {} with the setting
    off; never raises."""
    if not on():
        return {}
    try:
        return _install(inner, bs)
    except Exception as exc:  # noqa: BLE001 - said in the room's log, the room opens
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _install(inner, bs=None) -> dict:
    import isaaclab.sim as sim_utils

    stage, view = sim_utils.get_current_stage(), _sim_view()
    STATE["bodies"] = {}
    sc = inner.scene
    try:
        from matterix_tasks.chemlab_embodied.assets import tool_specs as TS
    except Exception:  # noqa: BLE001
        TS = None
    for cid, n in dict(getattr(sc, "containers", None) or {}).items():
        try:
            a = str(inner._tool_body_path(n))
            root = str(inner.env.scene[n].cfg.prim_path).replace("env_.*", f"env_{getattr(inner, 'env_index', 0)}")
        except Exception:  # noqa: BLE001
            continue
        b = root + P_SUFFIX
        if not stage.GetPrimAtPath(b).IsValid():
            continue
        typ = (getattr(sc.spec, "containers", {}).get(cid) or {}).get("type")
        sy = dict(BUILD, **((getattr(TS, "SYRINGES", {}) or {}).get(typ) or {})) if TS is not None else dict(BUILD)
        STATE["bodies"][n] = {"cid": cid, "type": typ, "a": a, "b": b, "va": view.create_rigid_body_view(a), "vb": view.create_rigid_body_view(b),
                              "bore_r_m": float(sy["bore_r_m"]), "stroke_m": stroke(sy), "last_s": 0.0}
        try:
            STATE["bodies"][n]["disc_r_m"] = float(stage.GetPrimAtPath(b + "/p_disc").GetAttribute("radius").Get())
        except Exception:  # noqa: BLE001
            pass
        try:
            STATE["bodies"][n]["written_with"] = with_barrel(inner.env.scene[n], n)
        except Exception as exc:  # noqa: BLE001
            STATE["bodies"][n]["written_with"] = f"{type(exc).__name__}: {exc}"[:200]
    if not STATE["bodies"]:
        return {"syringes": 0, "note": "no syringe of this room got a plunger at the spawn", "spawned": len(STATE["spawned"])}
    out = {"syringes": sorted(STATE["bodies"]), "set_with_the_barrel_by": sorted({m for v in STATE["bodies"].values() for m in (v.get("written_with") if isinstance(v.get("written_with"), list) else [str(v.get("written_with"))])})}
    if not inner.__dict__.get("_knob7_plunger"):
        hook0 = getattr(inner, "step_hook", None)

        def hook(ex):
            if hook0 is not None:
                hook0(ex)
            STATE["hook_n"] = k_ = STATE.get("hook_n", 0) + 1
            for n in list(STATE["bodies"]):
                try:
                    follow(n)
                    if k_ % RECORD_EVERY == 0:
                        recorded(inner, n)
                except Exception as exc:  # noqa: BLE001 - views of a room that is gone: no longer read (said once)
                    STATE["dropped"] = {n: f"{type(exc).__name__}: {exc}"[:200]}
                    STATE["bodies"].pop(n, None)

        inner.step_hook = hook
        inner.__dict__["_knob7_plunger"] = True
    cls = next((c for c in type(bs).__mro__ if "fitted" in c.__dict__), None) if bs is not None else None
    if cls is not None:
        out["body"], out["part_of_the_syringe"] = cls.__name__, chain(cls)
    out["set_after_the_barrel"] = [n for n in STATE["bodies"] if follow(n)]
    try:
        from rua.host2 import scene as SC

        ad, objs = SC.STATE.get("adapter"), getattr(bs, "objects", None)
        if ad is not None and isinstance(objs, dict) and felt(objs):
            ad.rewatch(bs, {n: (None, p[-1] if isinstance(p, tuple) else p) for n, p in objs.items()})
            out["felt"] = sorted(n for n in getattr(bs, "objects", {}) if n.endswith(P_SUFFIX))
    except Exception as exc:  # noqa: BLE001
        out["felt_error"] = f"{type(exc).__name__}: {exc}"[:200]
    out["now"] = {n: {k: round(v, 5) for k, v in now(n).items() if k in ("travel_m", "beside_m", "tilt_rad", "volume_ml")} for n in STATE["bodies"]}
    STATE["installed"] = out
    return out


# ---------------------------------------------------------------------------------------------------------------- the two steps a plunger does
MOVE_EPS_M = 2.0e-5              # ours: the plunger's way changed by more than this between two samples = it moved (the simulator's own noise at rest is under 1e-6)
SYNC_TOL_M = 0.0003              # ours: when a plunger step begins, a plunger further than this from the way of the lab's recorded volume is set there (the record wins between steps)
AIR_TOL_M = 0.0005               # as syringe_rua.PULL_MIN_M: less drawn with the tip out of the liquid is not counted as air
EMPTY_TOL_M = 0.0005             # ours: "all of it" = the plunger within this of its inner stop (0.08 mL of the 10 mL syringe)
TIP_DOWN_DEG = 45.0              # ours (ESTIMATE): what leaves the tip counts as into the receiver only with the tip pointing down within this of straight down ...
TIP_OVER_RIM_M = 0.030           # ... and not higher than this over the receiver's rim (pour_check.LIP_MAX_MM is the pour's own; a jet from a syringe is narrow: 30 mm, an estimate)


def record_ml(inner, cid, name, plan=None):
    """The lab's recorded volume in the syringe (mL) | None."""
    try:
        from matterix_tasks.chemlab_embodied import pour_check as PC

        v = PC.fill_ml(inner, plan or {}, getattr(inner, "world", None), name, cid)[0]
        return None if v is None else float(v)
    except Exception:  # noqa: BLE001
        return None


def sync(inner, name, cid=None, plan=None, ml=None) -> dict:
    """The plunger of ``name`` set to the way of the lab's recorded volume when it stands elsewhere.  -> what was done."""
    b = STATE["bodies"].get(name)
    if b is None:
        return {}
    v = record_ml(inner, cid or b.get("cid"), name, plan) if ml is None else float(ml)
    r = now(name)
    if v is None:
        return {"record_ml": None, "travel_mm": round(1e3 * r["travel_m"], 2)}
    want = min(travel_of(v * 1e-6, b["bore_r_m"]), b["stroke_m"])
    was = r["travel_m"]
    if abs(was - want) > SYNC_TOL_M:
        set_travel(name, want)
    return {"record_ml": round(v, 4), "travel_mm": round(1e3 * want, 2), "was_mm": round(1e3 * was, 2), "set": abs(was - want) > SYNC_TOL_M}


def _mat(inner, name):
    """(origin, 3x3) of a thing now, env frame."""
    import numpy as np

    from rua.isaac import syringe_rua as SY

    p, q = inner.pose(name)
    return np.array([float(c) for c in p]), np.array(SY._mods()[1].quat_mat(tuple(float(c) for c in q)), float)


def tip_point(inner, name, sy):
    """(the point liquid leaves or enters by: the needle's point when a needle is on, else the Luer tip's end; the direction it points; 'needle point' | 'Luer tip'), env frame."""
    o, R = _mat(inner, name)
    ax = R[:, 2]
    z = float(sy.get("tip_z", 0.0))
    what = "Luer tip"
    nm = (getattr(inner, "syringe_needle", None) or {}).get(name)
    if nm is not None:
        rel_ = ((getattr(inner, "needle_at", None) or {}).get(nm) or {}).get("rel") or (0.0, 0.0, 0.0)
        z, what = float(rel_[2]), "needle point"
    return o + z * ax, -ax, what


def over_opening(tip, way, rim_c, rim_ax, r_open) -> dict:
    """Pure: is the tip over (or in) a receiver's opening?  tip / way: the tip's point and the direction it points; rim_c / rim_ax: the opening's centre and the
    receiver's axis (up); r_open its radius.  -> beside_m (from the axis), above_m (over the rim; negative = inside), down_deg (the tip's direction from the
    receiver's axis downward), ok."""
    d = [float(tip[i]) - float(rim_c[i]) for i in range(3)]
    up = sum(d[i] * float(rim_ax[i]) for i in range(3))
    beside = math.sqrt(max(0.0, sum(c * c for c in d) - up * up))
    cosd = -sum(float(way[i]) * float(rim_ax[i]) for i in range(3))
    down = math.degrees(math.acos(max(-1.0, min(1.0, cosd))))
    return {"beside_m": beside, "above_m": up, "down_deg": down, "ok": bool(beside <= float(r_open) and up <= TIP_OVER_RIM_M and down <= TIP_DOWN_DEG)}


def pour_code(*, held, pushed_m, into_ml, beside_ml, want_ml, band_ml, end_travel_m, kind) -> str:
    """Pure: the emptying's verdict.  kind 'all': the plunger at its inner stop and all of it into the opening; else the asked amount within its band."""
    if not held:
        return "DROPPED"
    if pushed_m < AIR_TOL_M:
        return "NO_FLOW"
    if beside_ml > band_ml:
        return "SPILLED"
    if kind == "all":
        return "OK" if end_travel_m <= EMPTY_TOL_M and into_ml >= want_ml - band_ml else "WRONG_AMOUNT"
    return "OK" if abs(into_ml - want_ml) <= band_ml else "WRONG_AMOUNT"


class PlungerPour:
    """The pour step of a syringe with a plunger: what the plunger pushes out is what leaves (rua/skills/pour/scene.py puts this in the pour watch's place;
    the judge reads readout()).  Sampled with the session's watches."""

    def __init__(self, sess, ctx, sn, tn, plan):
        self.s, self.inner, self.src, self.tgt, self.ctx = sess, sess.inner, sn, tn, ctx
        self.b = STATE["bodies"][sn]
        self.cid = ctx.get("container")
        from matterix_tasks.chemlab_embodied.assets import tool_specs as TS

        self.sy = dict(BUILD, **(TS.SYRINGES.get(self.b.get("type")) or {}))
        self.v0 = (ctx.get("fill0") or (None,))[0]
        self.synced = sync(self.inner, sn, self.cid, plan, ml=self.v0)
        self.s0 = self.s_last = self.s_low = now(sn)["travel_m"]
        self.into_m = self.beside_m = self.back_m = 0.0
        self.events, self.moving, self.first, self.held_all = [], False, None, True

    def where(self) -> dict:
        import numpy as np
        from matterix_tasks.chemlab_embodied import crosswalk as X
        from matterix_tasks.chemlab_embodied import pour_check as PC

        inner = self.inner
        ta = inner.scene.assets[self.tgt]
        op = PC.opening(ta)
        tbo = float(X.asset_spec(ta).get("base_offset_m", 0.0))
        o, R = _mat(inner, self.tgt)
        tip, way, what = tip_point(inner, self.src, self.sy)
        if op is None:
            return {"ok": False, "why": "the receiver has no opening in the lab's records", "tip": tip, "what": what}
        rim_c = o + R[:, 2] * (float(op[0]) - tbo)
        r = over_opening(tip, way, rim_c, R[:, 2], float(op[1]))
        r.update(tip=np.asarray(tip, float), way=np.asarray(way, float), rim=rim_c, r_open=float(op[1]), what=what)
        from rua.skills.pour import closed as CL

        if CL.closed(inner, self.tgt):                     # HOST2_POUR_CLOSED: nothing gets into a closed receiver, as in the pour by leaning
            r.update(ok=False, closed=True)
        return r

    def sample(self):
        try:
            s = now(self.src)["travel_m"]
            d = s - self.s_last
            if abs(d) <= MOVE_EPS_M:
                if self.moving:
                    self.moving = False
                    self.events.append({"event": "the plunger stands", "travel_mm": round(1e3 * s, 2)})
                return
            w = self.where() if d < 0 else None
            if d < 0:
                low = min(self.s_low, max(0.0, s))         # only below the lowest place reached so far does liquid come out (a plunger that came back drew air in at the
                out, self.s_low = self.s_low - low, low    # tip and gives that air first), and none past the stop: one press of a syringe with 4.8 mm left went 1.3 to 1.7 mm past it and
                                                           # came back, 6.1 and 6.5 mm of ways in: read as 1.0 and 1.06 of 0.79 mL
                if w["ok"]:
                    self.into_m += out
                else:
                    self.beside_m += out
                if self.first is None:
                    self.first = {k: (round(1e3 * w[k], 1) if k.endswith("_m") else round(w[k], 1) if k == "down_deg" else w[k]) for k in ("beside_m", "above_m", "down_deg", "ok") if k in w}
            else:
                self.back_m += d
            if not self.moving:
                self.moving = True
                self.events.append({"event": "the plunger moves " + ("in" if d < 0 else "out"), "travel_mm": round(1e3 * self.s_last, 2), **({"tip_over_the_opening": bool(w["ok"])} if w else {})})
            self.s_last = s
        except Exception as exc:  # noqa: BLE001 - a sample never breaks the motion
            if len(self.events) < 40:
                self.events.append({"event": "sample error", "error": f"{type(exc).__name__}: {exc}"[:200]})

    def readout(self, ctx) -> dict:
        from matterix_tasks.chemlab_embodied import pour_check as PC

        from rua.skills.pour import judge as PJ

        self.sample()
        inner, b = self.inner, self.b
        hold = ctx.get("hold_watch")
        held = bool(inner.held(self.src)) if hold is None else hold.carried()
        s = now(self.src)["travel_m"]
        ml = lambda m: 1e6 * volume_of(m, b["bore_r_m"])              # noqa: E731
        base = {"source": self.cid, "receiver": ctx.get("receiver"), "by": "the plunger", "still_held": held, "fill_basis": (ctx.get("fill0") or (None, ""))[1],
                "plunger_travel_start_mm": round(1e3 * self.s0, 2), "plunger_travel_mm": round(1e3 * s, 2), "pushed_in_mm": round(1e3 * (self.into_m + self.beside_m), 2),
                "drawn_back_mm": round(1e3 * self.back_m, 2), "events": list(self.events[-12:]), "first_flow": self.first, "set_at_start": self.synced}
        shut = False
        try:
            w = self.where()
            shut = bool(w.get("closed"))
            base["tip_now"] = {"beside_mm": round(1e3 * w["beside_m"], 1), "over_rim_mm": round(1e3 * w["above_m"], 1), "from_straight_down_deg": round(w["down_deg"], 1), "counts": bool(w["ok"])}
        except Exception:  # noqa: BLE001 - a line less
            pass
        if self.v0 is None:
            return dict(base, success=False, code="NO_LIQUID_MODEL", progress=0.0, message="no recorded fill for this syringe: the emptying cannot be read")
        ak = PC.asked_of(ctx.get("plan") or {}, ctx.get("args"), self.v0, getattr(inner, "world", None), self.cid)
        want = float(self.v0 if ak.get("asked_ml") is None else ak["asked_ml"])
        kind = "all" if ak.get("kind") == "all" or ak.get("asked_ml") is None else "amount"
        band = PJ.SMALL_SHARE * self.v0 if (kind == "all" and self.v0 < PJ.SMALL_ML) else float(PC.band_ml(want, ak.get("sd")))
        into, beside = ml(self.into_m), ml(self.beside_m)
        code = pour_code(held=held, pushed_m=self.into_m + self.beside_m, into_ml=into, beside_ml=beside, want_ml=want, band_ml=band, end_travel_m=s, kind=kind)
        prog = 1.0 if code == "OK" else max(0.0, min(0.99, into / max(1e-6, want)))
        if shut and code != "OK":
            base["message"] = f"the cap of {ctx.get('receiver')} is on: a closed vessel gives and takes nothing"
        return dict(base, success=code == "OK", code=code, progress=round(prog, 3), asked_basis=ak.get("basis"), asked_kind=kind, fill_ml=round(self.v0, 4), want_ml=round(want, 4),
                    band_ml=float(f"{band:.4g}"), flowed_ml=round(into + beside, 4), into_opening_ml=round(into, 4), spilled_ml=round(beside, 4),
                    left_in_source_ml=round(ml(max(0.0, s)), 4), friction_n=ESTIMATED["friction_n"])

    def short_facts(self, sess) -> list:
        from rua.skills import _facts as AF

        inner, sy, b = self.inner, self.sy, self.b
        o, R = _mat(inner, self.src)
        ax = R[:, 2]
        s = now(self.src)["travel_m"]

        def r3(p):
            return [round(float(c), 3) for c in AF.at(sess, p)]

        w = self.where()
        disc_z = float(sy["flange_top_z"]) + 0.013 + s
        v0 = "an unknown amount" if self.v0 is None else f"{self.v0:g} mL"
        L = [f"This step empties the syringe {self.cid} into {self.ctx.get('receiver')}. A syringe gives its liquid only as its plunger goes in: leaning it lets nothing out. "
             f"It holds {v0}; its plunger stands {1e3 * s:.1f} mm out of {1e3 * b['stroke_m']:.1f} mm ({1e3 * travel_of(1e-6, b['bore_r_m']):.2f} mm of plunger travel = 1 mL; pushed in to its stop = empty).",
             f"{self.cid}: its {w.get('what', 'Luer tip')} at {r3(w['tip'])}, pointing along {AF.way(sess, -ax)}; barrel O {sy['od_m'] * 1e3:.1f} mm; finger flange "
             f"{sy['flange_m'][0] * 1e3:.0f} x {sy['flange_m'][1] * 1e3:.1f} mm, its top at {r3(o + float(sy['flange_top_z']) * ax)}; the plunger's thumb disc O {2e3 * b.get('disc_r_m', 0.00794):.0f} mm, "
             f"its centre at {r3(o + disc_z * ax)}; a push on it goes along {AF.way(sess, -ax)}. The plunger moves when it is pushed or pulled along the syringe with more than about "
             f"{ESTIMATED['friction_n']:.0f} N, and stays where it is left."]
        if w.get("rim") is not None:
            L.append(f"{self.ctx.get('receiver')}: its opening's centre at {r3(w['rim'])}, radius {1e3 * w['r_open']:.1f} mm. What the plunger pushes out counts as in it while the {w.get('what')} is "
                     f"within that radius of the receiver's axis, not more than {1e3 * TIP_OVER_RIM_M:.0f} mm over its rim and points down within {TIP_DOWN_DEG:.0f} deg; else it counts as spilled. "
                     f"Now: {1e3 * w['beside_m']:.0f} mm beside the axis, {1e3 * w['above_m']:.0f} mm over the rim, pointing {w['down_deg']:.0f} deg from straight down: "
                     + ("counts." if w["ok"] else "does not count."))
        L.append("Done: all of it pushed into the opening, the plunger at its inner stop, the syringe still in the hand at the end. A plunger pulled out again takes nothing back from the receiver.")
        return L


def next_act(port, item, name=None) -> str | None:
    """"empty" when the task's next act with this syringe (after the verbs that port.next_k counts) is an emptying by its plunger; else None.  The helper then hands it over held under
    its flange with the plunger's end free (grips.json, "acts"): in the hold from above (the first of the table) the palm lies 54 mm over the thumb disc and no other hand gets to it."""
    from rua.skills import _next_place as NP

    d = getattr(port, "__dict__", {})
    if not on() or (name or item) not in STATE["bodies"] or not isinstance(d.get("next_k"), int):
        return None
    v = next((v for v in NP.verbs_of(d.get("next_task"))[max(0, d["next_k"]):] if v.get("item") == item), None)
    return "empty" if v and v.get("verb_class") == "pour" else None


def pour_now(sess) -> dict | None:
    """what the target line of an emptying by the plunger says (rua/skills/_now.py), action frame; None: this pour is not one.  The line of a pour by leaning told a syringe's
    lip at its plunger's end and the tilt at which liquid leaves it, which is false for it."""
    from rua.skills import _facts as F

    w = sess.ctx.get("plunger_watch")
    if w is None:
        return None
    q = w.where()
    if q.get("rim") is None:
        return None
    o, R = _mat(sess.inner, w.src)
    ax, s = R[:, 2], now(w.src)["travel_m"]
    disc = o + (float(w.sy["flange_top_z"]) + 0.013 + s) * ax
    goal = q["rim"] + 0.5 * TIP_OVER_RIM_M * _mat(sess.inner, w.tgt)[1][:, 2]
    return {"left_mm": 1e3 * max(0.0, s), "what": q["what"], "tip": F.at(sess, q["tip"]), "beside_mm": 1e3 * q["beside_m"], "over_mm": 1e3 * q["above_m"], "down_deg": q["down_deg"], "counts": bool(q["ok"]), "closed": bool(q.get("closed")),
            "way": [b - a for a, b in zip(F.at(sess, q["tip"]), F.at(sess, goal))], "disc": F.at(sess, disc), "push": F.way(sess, -ax)}


def pour_words(d, name, to, hand) -> str:
    v = lambda p, n=3: "[" + ", ".join(f"{float(c):.{n}f}" for c in p) + "]"          # noqa: E731
    s = f"; its plunger {d['left_mm']:.1f} mm from its inner stop (at the stop = empty); now {'in the ' + hand + ' hand' if hand else 'not in a hand'}, its {d['what']} at {v(d['tip'])}, "
    s += f"{d['beside_mm']:.0f} mm beside the axis of {to}'s mouth, {abs(d['over_mm']):.0f} mm {'over' if d['over_mm'] >= 0 else 'below'} the rim, pointing {d['down_deg']:.0f} deg from straight down: "
    s += f"the cap of {to} is on: what the plunger pushes out counts as spilled" if d.get("closed") else "what the plunger pushes out there counts as in it" if d["counts"] else (f"what the plunger pushes out there counts as spilled; from the {d['what']} to the middle of the mouth, {500.0 * TIP_OVER_RIM_M:.0f} mm over the rim: ["
                                                                                  + ", ".join(f"{float(c):+.3f}" for c in d["way"]) + "]")
    return s + f"; the plunger's disc at {v(d['disc'])}, a push on it goes along {v(d['push'], 2)}"


def phi(inner, ctx, r) -> dict:
    """rua/skills/pour/reward.py for an emptying by the plunger (the pour's own shaping pays for leaning, which lets nothing out here): the tip comes over the opening,
    pointing down (0 .. 0.35, half of it over the last 12 cm); while it counts there, the other hand comes to the thumb disc (0.2 more, over the last 12 cm); then the
    share of the asked amount pushed in (0.55 .. 0.95).  Pushed out beside the opening does not come back: half.  The syringe out of the hand: a fifth."""
    from rua.skills import _reward as RW

    w = ctx["plunger_watch"]
    near_, dh = RW.reach(ctx, "item", RW.item_dist(inner, w.src))
    wh = w.where()
    if wh.get("rim") is None:
        return RW.out(0.1 * near_, "reach", hand_m=dh)
    d = math.hypot(max(0.0, wh["beside_m"] - 0.8 * wh["r_open"]), max(0.0, wh["above_m"] - TIP_OVER_RIM_M))
    down = RW.clip(1.0 - max(0.0, wh["down_deg"] - TIP_DOWN_DEG) / (180.0 - TIP_DOWN_DEG))
    over = 0.5 * (RW.near(d, RW.start(ctx, "over0", d)) + RW.fine(d)) * down
    o, R = _mat(inner, w.src)
    disc = o + R[:, 2] * (float(w.sy["flange_top_z"]) + 0.013 + now(w.src)["travel_m"])
    free = [h for h in ctx["hands"] if getattr(h, "holding", None) != w.src and getattr(h, "gripped", None) != w.src]
    dd = min((math.dist([float(c) for c in h.p], [float(c) for c in disc]) for h in free), default=None)
    held = RW.in_hand(ctx, w.src) is not None or (ctx.get("hold_watch") is not None and bool(r.get("still_held")))
    want, into, spilled = float(r.get("want_ml") or r.get("fill_ml") or 0.0), float(r.get("into_opening_ml") or 0.0), float(r.get("spilled_ml") or 0.0)
    left = float(r.get("left_in_source_ml") or 0.0)
    v = 0.35 * over + (0.2 * RW.fine(dd) if wh["ok"] and dd is not None else 0.0)
    if want > 0.0 and into > 0.0:
        got = into / want
        v = RW.moved(v, got if got <= 1.0 else 2.0 - got, 0.55, 0.95)
    if spilled > float(r.get("band_ml") or 0.0):
        v *= 0.5 * (RW.clip((into + left) / want) if want > 0.0 else 1.0)
    stage = "push" if into > 0.0 else ("disc" if wh["ok"] else "over")
    if not held:
        v, stage = 0.2 * v, "let_go"
    return RW.out(v, stage, over_m=d, across_m=wh["beside_m"], above_rim_m=wh["above_m"], from_down_deg=wh["down_deg"], disc_hand_m=dd if dd is not None else -1.0,
                  into_ml=into, want_ml=want, spilled_ml=spilled, hand_m=dh)


def pour_begin(sess, ctx, sn, tn, plan) -> bool:
    """rua/skills/pour/scene.py, after the pour watch is made: a syringe with a plunger is emptied by its plunger (its own watch in the pour watch's place).  False = not this."""
    if not on() or sn not in STATE["bodies"]:
        return False
    try:
        w = PlungerPour(sess, ctx, sn, tn, plan)
    except Exception as exc:  # noqa: BLE001 - said; the pour stays the build's
        print(f"[host2] syringe plunger: pour of {sn}: {type(exc).__name__}: {exc}"[:300], flush=True)
        return False
    pw = ctx.get("pour_watch")                    # the pour's own watch stays where its readers look (rua/skills/pour/*.py); on THIS object only, for this step: its samples
    if pw is None:                                # also sample the plunger and its read-out is the plunger's
        sess.watch = ctx["pour_watch"] = w
    else:
        s0 = pw.sample

        def both():
            s0()
            w.sample()

        pw.sample, pw.readout = both, w.readout
    ctx["plunger_watch"] = w
    w.sample()
    return True


def draw_code(*, net_m, air_m, travel_m, tol_m, syringe_ok, still_held) -> tuple:
    """Pure: the draw's verdict from the plunger's own way."""
    if net_m < AIR_TOL_M and air_m < AIR_TOL_M:
        return False, "PLUNGER_NOT_TAKEN"
    if air_m >= AIR_TOL_M:
        return False, "NEEDLE_NOT_IN_LIQUID"
    if net_m < travel_m - tol_m:
        return False, "PULL_SHORT"
    if net_m > travel_m + tol_m:
        return False, "PULL_OVER"
    if still_held:
        return False, "PLUNGER_STILL_HELD"
    if not syringe_ok:
        return False, "SYRINGE_DROPPED"
    return True, "OK"


def start(sess, cls, plan, world):
    """rua/skills/pipette/scene.py: the draw into a syringe that has a plunger of its own -> its episode, else None (the lab's other draws as they are)."""
    if cls != "pipette" or not draws() or not STATE["bodies"]:
        return None
    try:
        from rua.isaac import syringe_rua as SY

        inner = sess.inner
        dst = (plan or {}).get("target")
        obj = inner.scene.containers.get(dst)
        if obj not in STATE["bodies"] or obj in (getattr(inner, "clamp_state", None) or {}):
            return None
        _STL, T, TS = SY._mods()
        if not T.is_syringe((inner.scene.spec.containers.get(dst) or {}).get("type")):
            return None
    except Exception:  # noqa: BLE001
        return None
    return _draw_class()(sess, plan, world)


def _draw_class():
    from rua.host2 import syringe_hand as SH
    from rua.isaac import syringe_rua as SY

    class PlungerDraw(SH.HandDraw):
        """The draw by the plunger's own way (the two-hand draw's episode with the plunger read instead of the pulling hand)."""

        def _init(self, plan, world):
            super()._init(plan, world)
            self.mode = "by the plunger"
            if self.error:
                return
            self.pb = STATE["bodies"][self.obj_y]
            self.synced = sync(self.inner, self.obj_y, self.dst, plan)
            self.s0 = self.s_last = now(self.obj_y)["travel_m"]
            self.ok_m = self.air_m = self.back_m = 0.0
            self.moving = False

        def disc_now(self):
            o, ax, R = self._axis()
            z = self.disc_s + now(self.obj_y)["travel_m"]
            return tuple(float(c) for c in o + z * ax), tuple(float(c) for c in ax), tuple(float(c) for c in o), R

        def sample(self):
            if self.error:
                return
            try:
                s = now(self.obj_y)["travel_m"]
                d = s - self.s_last
                if abs(d) <= MOVE_EPS_M:
                    if self.moving:
                        self.moving = False
                        self.events.append({"event": "the plunger stands", "travel_mm": round(1e3 * s, 2)})
                    return
                chk = self._needle() if d > 0 else {}
                if d > 0:
                    if chk.get("ok"):
                        self.ok_m += d
                    else:
                        self.air_m += d
                else:
                    self.back_m -= d
                if not self.moving:
                    self.moving = True
                    self.ever_on = True
                    self.events.append({"event": "the plunger moves " + ("out" if d > 0 else "in"), "travel_mm": round(1e3 * self.s_last, 2),
                                        **({"tip_in_liquid": bool(chk.get("ok")), "under_liquid_mm": chk.get("under_liquid_mm"), "why": chk.get("why")} if d > 0 else {})})
                self.s_last = s
            except Exception as exc:  # noqa: BLE001
                if len(self.events) < 40:
                    self.events.append({"event": "sample error", "error": f"{type(exc).__name__}: {exc}"[:200]})

        def _on_plunger(self):
            """The hand whose fingers press on the plunger now | None."""
            import numpy as np

            for h in self.ad.hands(self.bs):
                try:
                    f = self.ad.part_forces_w(self.bs, h, self.obj_y + P_SUFFIX) or {}
                    if sum(float(np.linalg.norm(v)) for v in f.values()) > 0.3:
                        return h
                except Exception:  # noqa: BLE001
                    pass
            return None

        def readout(self, collateral_knocked) -> dict:
            inner = self.inner
            base = {"verb": "pipette", "syringe_draw": self.mode, "transfer": "ledger", "syringe": self.dst, "source": self.src,
                    "volume_ml": round(self.v * 1e6, 4) if hasattr(self, "v") else None,
                    "travel_planned_mm": round(self.travel * 1e3, 2) if hasattr(self, "travel") else None, "events": list(self.events[-16:])}
            if self.error:
                return dict(base, success=False, code=self.err_code or "NO_DRAW_PLAN", progress=0.0, message=self.error)
            self.sample()
            s = now(self.obj_y)["travel_m"]
            net = s - self.s0
            ok_y, loc, hand = self._syringe_ok()
            on_p = self._on_plunger()
            ok, code = draw_code(net_m=net, air_m=self.air_m, travel_m=self.travel, tol_m=SY.TRAVEL_TOL_M, syringe_ok=ok_y, still_held=on_p is not None)
            base.update(plunger_travel_mm=round(net * 1e3, 2), travel_tol_mm=round(SY.TRAVEL_TOL_M * 1e3, 1), plunger_at_mm=round(1e3 * s, 2), plunger_at_start_mm=round(1e3 * self.s0, 2),
                        drawn_in_liquid_mm=round(1e3 * self.ok_m, 2), drawn_out_of_liquid_mm=round(1e3 * self.air_m, 2), pushed_back_mm=round(1e3 * self.back_m, 2),
                        plunger_held=on_p is not None, syringe_held=hand is not None, syringe_hand=hand, syringe_where=loc, set_at_start=self.synced,
                        needle_at_start={k: self.needle0.get(k) for k in ("ok", "under_liquid_mm", "over_floor_mm", "radial_mm", "r_in_mm", "why")}, friction_n=ESTIMATED["friction_n"])
            prog = 1.0 if ok else round(0.9 * max(0.0, min(1.0, net / self.travel)) if self.travel > 0 else 0.0, 3)
            return dict(base, success=ok, code=code, progress=prog)

        def short_facts(self, sess) -> list:
            L = super().short_facts(sess)
            if self.error or not L:
                return L
            s = now(self.obj_y)["travel_m"]
            o, ax, _R = self._axis()
            from rua.skills import _facts as AF

            disc = [round(float(c), 3) for c in AF.at(sess, o + (self.disc_s + s) * ax)]
            L[0] = (f"This step draws {self.v * 1e6:g} mL from {self.src} into the syringe {self.dst}. Its plunger slides in the barrel: what it is pulled out while the tip is in the "
                    f"liquid is what is drawn. {self.v * 1e6:g} mL = {self.travel * 1e3:.1f} mm of plunger travel (bore radius {self.sy['bore_r_m'] * 1e3:.2f} mm); it stands "
                    f"{max(0.0, 1e3 * s):.1f} mm out now, its thumb disc's centre at {disc}; it moves when pulled or pushed along the syringe with more than about {ESTIMATED['friction_n']:.0f} N "
                    f"and stays where it is left; its outer stop is at {1e3 * self.pb['stroke_m']:.1f} mm.")
            keep = [x for x in L[:-2] if not x.startswith("Tip test")]
            tip = "needle point" if (getattr(self.inner, "syringe_needle", None) or {}).get(self.obj_y) is not None else "Luer tip"
            chk = self._needle()
            keep.append(f"Tip test (while the plunger goes out): the {tip} inside {self.src}, at least 1.5 mm under the liquid and at least 0.5 mm over the floor; travel with the "
                        f"test failing draws air and fails the step. Now: {SH.now_words(chk, self.src)}: " + ("passes." if chk.get("ok") else "fails."))
            keep.append(f"Drawn: the plunger {self.travel * 1e3:.1f} mm further out than at the step's start, within {SY.TRAVEL_TOL_M * 1e3:.0f} mm, no hand on the plunger any more. "
                        f"At the end the syringe is in a hand or back {self._home()}; lying about, dropped or standing somewhere else it is not (SYRINGE_DROPPED). "
                        "It is this step's tool: taking it from its place is no fault. The amount follows from the lab's records.")
            return keep

    return PlungerDraw
