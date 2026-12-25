"""12-23: a screw cap has room on its own glass.  Setting HOST2_CAP_FIT; default 0 = the assets as shipped.

What was wrong (HOST2_CAP_TRUE_TURN.md).  The cap's wall in the collision body is a ring of 12 flat planks.  The library's own shape
has room (Chemistry-Sim scripts/labware/containers.py _cap_meshes: inside radius = the neck's outermost corner + 0.3 mm), but the importer that makes
the simulator's files (Matterix scripts/chemsim_labware_import.py) first moves each plank in until its outer corners are inside the cap's real outline
(inscribe) and then grows it to 1.05 mm on its INNER side, because PhysX swells a thinner convex piece (min_thickness).  A real cap wall is thinner than
the two together, so the inner faces of the planks end INSIDE the glass's thread: 20 mL headspace vial -0.08 mm, 20 mL scintillation vial -0.13 mm,
40 mL VOA vial -0.15 mm (cap face less glass corner; a record of the project on the build's files).  The cap turns on its glass only by pushing through
a corner every 30 deg: it followed 0.35 to 0.50 of the hand's turn.

What this does.  At spawn, before the physics starts, the wall planks of the cap of a kind in FITS are rewritten: N planks (24 or more: so many that
1.05 mm thick planks still end inside the cap's present outline, the sagitta of a 12-sided ring is what pushed the wall in), their inner faces at
`inner_flat_m` from the axis, over the height the old planks covered.  The lid plank, the glass, what is drawn, the body's mass and inertia (the build's
table lwmass writes them per file, whatever the pieces) and every other attribute of the pieces stay.  New planks are copies of an old one (schemas,
offsets, visibility); the parts that write the pieces' final contact offsets and materials run after this one.

The numbers (all of them with their sources: a record of the project; every closure against its glass: a record of the project):
  wheaton_scint_vial_20ml_986546   22-400.  Closure 'T' (inside of the closure at its opening) 22.10 mm: WHEATON "Closure Size & Thread Style Guide"
      WCG_007 10/2013, Table 1.  Glass 'T' (over the thread) 0.852 +- 0.010 in = 21.64 +- 0.25 mm: GPI finish table as reproduced by Evergreen Resources
      ("Glass Neck Finish Dimensions", size 22).  Mean room (22.10 - 21.64) / 2 = 0.23 mm.  The glass's ring stands at 10.811 mm (21.62): it stays;
      inner faces of the cap at 22.10 / 2 = 11.05 mm.
  chemglass_cg4907_02_voa_vial_40ml   GPI 24-400 (in no lab task today).  Closure 'T' 24.00 mm, glass 'T' 0.930 +- 0.010 in = 23.62 +- 0.25 mm, same two
      sources: mean room 0.19 mm.  Glass ring at 11.79 mm: it stays; inner faces of the cap at 12.00 mm.
  agilent_hs_vial_20ml   18 mm headspace thread ("precision thread"; not a GPI finish): NO maker's or standard's number was found for the thread of
      glass or cap.  basis "estimated" (yes, marked as ESTIMATED): the library generator's own room, the glass ring's corner + 0.30 mm
      (8.838 + 0.30 = 9.138 mm) - an ENGINEERING VALUE of the library, not a measured one.  Used only with HOST2_CAP_FIT=2 or by name.
Left alone, no number found: the 2 mL vial (9 mm thread, not a GPI finish; its 1.05 mm wall would also leave the cap's outline), the 60 mL Buchi vessel.  Bottles and tubes have 0.19 to 0.97 mm of room already.

  norell_nmr_tube_5mm_7in a push-on cap: a real one is a press fit, and its inside has NO maker's number.  What the lab has is not that press
      fit: the drawn cap's inside stands at 3.02 mm, 0.5 mm off the 2.50 mm tube; the collision wall was moved in by the importer like the others (faces at 2.19 mm, the tube's 8 corners at
      2.45: 0.26 mm inside the glass, 0.24 of it the polygon), so no force puts it on (run3: 0 of 38).  basis "line_to_line": the faces at the tube's own cited outer radius (4.97 / 2 =
      2.485 mm): no room and no press - a press cannot be in rigid bodies; the lab's quarter turn stands for it.  The 1.05 mm wall then passes the old outline by 0.16 mm (the drawn cap by
      0.14 mm).  Used only with HOST2_CAP_FIT=3 or by name.
HOST2_CAP_FIT: 0 off | 1 the kinds with cited numbers | 2 those and the "estimated" kinds | 3 those and the push-on cap set line to line | kind names with commas."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_CAP_FIT"
MIN_WALL_M = 0.00105             # the importer's PHYSX_MIN_T_M: PhysX swells a thinner convex piece
OUTLINE_TOL_M = 0.00002          # the new planks' outer corners may pass the old ones by this much
EDGE = 1.02                      # plank width over the exact polygon side (the planks overlap at their edges, no slit)
SIDES = (24, 32, 36, 48)
FITS = {
    "wheaton_scint_vial_20ml_986546": {"inner_flat_m": 0.01105, "basis": "cited", "old_sides": 12, "thread": "22-400",
                                       "source": "closure T 22.10 mm (WHEATON WCG_007 10/2013 Table 1); glass T 21.64 +- 0.25 mm (GPI, size 22)"},
    "chemglass_cg4907_02_voa_vial_40ml": {"inner_flat_m": 0.01200, "basis": "cited", "old_sides": 12, "thread": "GPI 24-400",
                                          "source": "closure T 24.00 mm (WHEATON WCG_007 10/2013 Table 1); glass T 23.62 +- 0.25 mm (GPI, size 24)"},
    "agilent_hs_vial_20ml": {"inner_flat_m": 0.009138, "basis": "estimated", "old_sides": 12, "thread": "18 mm headspace screw thread",
                             "source": "ESTIMATED, no maker's number found; the library generator's own room: glass ring corner 8.838 mm + 0.30 mm"},
    # as shipped the wall's inner faces stand 4.574 mm from the axis, the glass's corners 4.616: a cap let down onto the mouth jams 3.3 to 3.9 mm over its seat and leans 18 to 27 deg
    # (first set-down good in 0 of 3 steps by hand, 3 of 3 with this row and neck_lip.py).  The drawn cap has 5.18 mm inside, the drawn glass 4.70.
    "agilent_vial_2ml_screw": {"inner_flat_m": 0.004816, "basis": "estimated", "old_sides": 12, "thread": "9 mm short thread",
                               "source": "ESTIMATED, no maker's number found; glass ring corner 4.616 mm + 0.20 mm, between the cited rooms of the 24-400 (0.19) and 22-400 (0.23) closures, less than the drawn 0.48"},
    "norell_nmr_tube_5mm_7in": {"inner_flat_m": 0.002485, "basis": "line_to_line", "old_sides": 12, "thread": "push-on PE cap (no thread)",
                                "source": "ESTIMATED as to the cap (its inside: no maker's number found): the tube's own outer radius, Norell 4.97 mm / 2 (cited), no room and no press"},
}
DONE: dict = {}


def value() -> str:
    return os.environ.get(ENV, "0").strip()


def kinds() -> tuple:
    """The kinds the setting names."""
    v = value()
    if v in ("", "0"):
        return ()
    if v == "1":
        return tuple(k for k, r in FITS.items() if r["basis"] == "cited")
    if v == "2":
        return tuple(k for k, r in FITS.items() if r["basis"] in ("cited", "estimated"))
    if v == "3":
        return tuple(FITS)
    return tuple(k for k in (s.strip() for s in v.split(",")) if k in FITS)


def on() -> bool:
    return bool(kinds())


def kind_of(usd_path) -> str | None:
    """The kind whose CAP file this is (…/chemsim_labware/<kind>/cap.usda), if the setting names it."""
    p = str(usd_path or "").replace("\\", "/")
    if not p.endswith("/cap.usda"):
        return None
    k = p.rsplit("/", 2)[-2]
    return k if k in kinds() else None


# ------------------------------------------------------------------------------------------------ pure (unit-tested)
def plan(old, inner_flat_m, min_wall=MIN_WALL_M, tol=OUTLINE_TOL_M, sides=SIDES, edge=EDGE) -> dict:
    """old: the wall planks as they are [(centre xyz, yaw_rad, (thickness, width, height))] in the cap's frame, upright, around the z axis.
    -> {"n", "planks": [(centre, yaw, size)], "inner_flat_m", "outer_corner_m", "old": {...}}: n planks whose inner faces stand `inner_flat_m`
    from the axis, min_wall thick, over the old planks' height, their outer corners within the old outline (+ tol)."""
    c = np.array([p[0] for p in old], float)
    s = np.array([p[2] for p in old], float)
    rc = np.hypot(c[:, 0], c[:, 1])
    if len(old) < 3 or rc.min() < 1e-5 or np.ptp(rc) > 2e-5 or np.ptp(s, axis=0).max() > 2e-5 or np.ptp(c[:, 2]) > 2e-5:
        raise ValueError(f"cap fit: the wall is not one ring of equal planks ({len(old)} pieces)")
    t0, w0, h0 = (float(v) for v in s.mean(0))
    r0, z0 = float(rc.mean()), float(c[:, 2].mean())
    inner0, corner0 = r0 - t0 / 2, math.hypot(r0 + t0 / 2, w0 / 2)
    was = {"n": len(old), "inner_flat_m": inner0, "outer_corner_m": corner0, "wall_m": t0, "z_m": (z0 - h0 / 2, z0 + h0 / 2)}
    if inner_flat_m <= inner0 + 1e-7:
        raise ValueError(f"cap fit: the wall stands at {inner0:.6f} m already, {inner_flat_m:.6f} m asked")
    out = None
    for n in sides:
        ro = inner_flat_m + min_wall
        w = 2 * ro * math.tan(math.pi / n) * edge
        corner = math.hypot(ro, w / 2)
        out = (n, w, corner)
        if corner <= corner0 + tol:
            break
    n, w, corner = out
    rcn = inner_flat_m + min_wall / 2
    a0 = float(old[0][1])
    planks = [((rcn * math.cos(a0 + 2 * math.pi * k / n), rcn * math.sin(a0 + 2 * math.pi * k / n), z0), a0 + 2 * math.pi * k / n, (min_wall, w, h0)) for k in range(n)]
    return {"n": n, "planks": planks, "inner_flat_m": inner_flat_m, "outer_corner_m": corner, "outline_passed_m": max(0.0, corner - corner0), "wall_m": min_wall, "old": was}


def box_points(size) -> list:
    """The 8 corners of a plank in its own frame (x thickness, y width, z height), in the order the library writes them."""
    t, w, h = (float(v) / 2 for v in size)
    return [(sx * t, sy * w, sz * h) for sz in (1, -1) for sy in (-1, 1) for sx in (-1, 1)]


def yaw_quat(a) -> tuple:
    return (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))


# ---------------------------------------------------------------- on the stage
def wall(stage, root) -> list:
    """The wall planks of the cap at `root`: [(xform prim, mesh prim, centre, yaw, size)] - the 8-point pieces off the axis."""
    from pxr import Usd, UsdGeom

    out = []
    top = stage.GetPrimAtPath(root)
    M0 = np.array(UsdGeom.Xformable(top).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    inv = np.linalg.inv(M0)
    for p in Usd.PrimRange(top):
        if not p.IsA(UsdGeom.Mesh) or "PhysicsCollisionAPI" not in p.GetAppliedSchemas():
            continue
        pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if pts is None or len(pts) != 8:
            continue
        x = p.GetParent()
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ inv      # the piece in the cap's frame (row vectors)
        P = np.c_[np.array(pts, float), np.ones(8)] @ M
        c = P[:, :3].mean(0)
        if math.hypot(c[0], c[1]) < 1e-4:
            continue
        L = np.array(pts, float)
        size = tuple(float(v) for v in (L.max(0) - L.min(0)))
        ex = M[0, :3] / np.linalg.norm(M[0, :3])                                                             # the plank's thickness axis in the cap's frame
        out.append((x, p, tuple(float(v) for v in c), math.atan2(ex[1], ex[0]), size))
    return out


def repair(stage, root, kind) -> dict:
    """The cap at `root` gets the wall of plan(); -> what was done."""
    from pxr import Gf, UsdGeom, Vt

    row = FITS[kind]
    old = wall(stage, root)
    if len(old) != row["old_sides"]:
        raise RuntimeError(f"cap fit: {kind} at {root}: {len(old)} wall planks, {row['old_sides']} expected")
    for x, _m, _c, _a, _s in old:
        ops = [o.GetOpName() for o in UsdGeom.Xformable(x).GetOrderedXformOps()]
        if ops != ["xformOp:translate", "xformOp:orient"]:
            raise RuntimeError(f"cap fit: {kind}: plank {x.GetName()} is placed by {ops}")
    pl = plan([(c, a, s) for _x, _m, c, a, s in old], row["inner_flat_m"])
    scope = old[0][0].GetParent()
    have = {c.GetName() for c in scope.GetChildren()}
    prims = [(x, m) for x, m, _c, _a, _s in old]
    k = 0
    while len(prims) < pl["n"]:                       # the further planks: copies of the first one
        name = f"c{k:03d}"
        k += 1
        if name in have:
            continue
        x0, m0 = prims[0]
        x = UsdGeom.Xform.Define(stage, scope.GetPath().AppendChild(name)).GetPrim()
        m = UsdGeom.Mesh.Define(stage, x.GetPath().AppendChild(m0.GetName())).GetPrim()
        for src, dst in ((x0, x), (m0, m)):
            for sch in src.GetAppliedSchemas():
                if sch not in dst.GetAppliedSchemas():
                    dst.AddAppliedSchema(sch)
            for t in src.GetAttributes():
                if t.HasAuthoredValue():
                    dst.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom(), t.GetVariability()).Set(t.Get())
            for r in src.GetRelationships():
                if r.HasAuthoredTargets():
                    dst.CreateRelationship(r.GetName(), r.IsCustom()).SetTargets(r.GetTargets())
        prims.append((x, m))
    for (x, m), (c, a, size) in zip(prims, pl["planks"]):
        x.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[float(v) for v in c]))
        x.GetAttribute("xformOp:orient").Set(Gf.Quatd(*yaw_quat(a)))
        pts = box_points(size)
        mesh = UsdGeom.Mesh(m)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4] * 6))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 3, 2, 4, 6, 7, 5, 6, 2, 3, 7, 4, 5, 1, 0, 4, 0, 2, 6, 5, 7, 3, 1]))
        if m.GetAttribute("extent").HasAuthoredValue():
            t, w, h = (float(v) / 2 for v in size)
            m.GetAttribute("extent").Set(Vt.Vec3fArray([Gf.Vec3f(-t, -w, -h), Gf.Vec3f(t, w, h)]))
    return {"kind": kind, "basis": row["basis"], "planks": pl["n"], "planks_before": pl["old"]["n"], "inner_flat_mm": round(1e3 * pl["inner_flat_m"], 4),
            "inner_flat_before_mm": round(1e3 * pl["old"]["inner_flat_m"], 4), "outer_corner_mm": round(1e3 * pl["outer_corner_m"], 4),
            "outer_corner_before_mm": round(1e3 * pl["old"]["outer_corner_m"], 4), "wall_mm": round(1e3 * pl["wall_m"], 3)}


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart): before the parts that write a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        k = kind_of(getattr(cfg, "usd_path", None))
        if k is None:
            return
        import isaaclab.sim as sim_utils
        from pxr import Sdf, UsdPhysics

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            top = stage.GetPrimAtPath(str(root))
            if not top.IsValid() or top.GetAttribute("host2:cap_fit").IsValid():
                continue
            if top.IsInstance():                                        # pieces inside an instance cannot be written: a plain prim first
                top.SetInstanceable(False)
            body = top if top.HasAPI(UsdPhysics.RigidBodyAPI) else next((c for c in top.GetChildren() if c.HasAPI(UsdPhysics.RigidBodyAPI)), top)
            DONE[str(root)] = repair(stage, str(body.GetPath()), k)
            top.CreateAttribute("host2:cap_fit", Sdf.ValueTypeNames.String, True).Set(k)        # (asked of the stage: it can be made anew)
            print(f"[host2] cap fit: {root}: {DONE[str(root)]}", flush=True)
