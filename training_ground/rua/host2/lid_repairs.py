"""Lids made as the real ones are, as the room is built.  Setting HOST2_LID_REPAIR=1; default 0 = the room as shipped.

The round glass desiccator of the L6 rooms (unit duran_desiccator_dn250_NN; labs 3 and 5 work in theirs: station desiccator_a2).
The product: DWK DURAN desiccator with knobbed lid, DN 250, cat. 247816604 = bottom 247706605 + lid 244106608 + porcelain plate (the asset's own contract;
dwk.com "DURAN desiccator lid, with knob": flange 274 / 320 mm, lid 122 mm high, borosilicate glass 3.3, "suitable for all types of bases").  The knobbed lid
has no tubulation and no stopcock: it is the desiccator for work without vacuum; nothing but its weight (and, when the user greases the ground flange, the
film) holds the lid.  A person slides it sideways or lifts it by the knob and lays it beside the bottom.  What the room had wrong:

1. The lid was a link of an articulation on a vertical slide of 0.15 m (the asset's place holder: its contract says "the lid is a body of its own once it is
   lifted clear"): it could never be laid aside, the dome stayed over the plate, and it fell back when let go.  Now: the slide is taken out, the lid is a
   free body (2.672 kg, the asset's glass volume x 2230 kg/m3; centre of mass and inertia of the asset's own part file parts/lid.urdf), the bottom is static
   (its colliders were static shapes already), and the bottom's colliders meet the lid (they were filtered against it as the slide's two links).
2. The knob was a straight pin, 40 mm thick and 35 mm tall.  The real knob is a button on a neck (the maker's product pictures; DIN 12491 knob lids): fingers
   go under the button, so the lid hangs in the hand and is not held by friction alone (2.672 kg on a straight glass pin needs 18.7 N from each side at
   friction 0.70; a finger joint of this hand gives about 1 N m).  Sizes are an ESTIMATE from the maker's picture scaled by the lid's 320 mm: neck 38 mm
   thick, button 62 mm across and 14 mm thick with rounded edges, its top at the lid's 122 mm; 28 mm of free height under it.  Drawn and collided alike.
3. No step of the lab's text world opens a desiccator (its record has no lid; chemlab's storage doors are hinged leaves named in the room's station table,
   and the two reference answers have no such step): giving it one means a new state in chemlab's world and new steps in two reference answers, which is not
   a small change.  So (COMMON4, 4 b) the lid of the desiccator a task works in lies, at the start, where a person lays it while working: flange down on the
   bench beside the bottom (BESIDE: lab -> unit -> where, in the unit's own axes).  Every other desiccator keeps its lid on, loose, on the flange.

Written into the live stage right after the room is spawned, before the physics starts (room/place._spawn_room); no file of the room or of the build changes.
What the asset library needs is in the note upstream.md of the agent's folder (applied there later, once)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_LID_REPAIR"
UNIT = "duran_desiccator_dn250_"
# the knob, in the lid's own frame (z = 0: the ground face of its flange), m: (radius, z) rings of the button, and the neck's radius
NECK_R = 0.019
BUTTON = ((0.027, 0.108), (0.031, 0.111), (0.031, 0.119), (0.027, 0.122))
PIN_R, PIN_TOP = 0.02, 0.122                 # the straight pin of the asset: what is redrawn
LID_COM, LID_INERTIA = (0.0, 0.0, 0.0397447), (0.0261135, 0.0261135, 0.0455991)        # the asset's parts/lid.urdf
# where the lid lies at the start: {lab: {unit: (x, y) of its middle from the bottom's, in the unit's axes}}; flange down on the bench the unit stands on.
# lab 3: bench A2 is free from 10.37 to 11.01 beside it (drawer tower on the other side); lab 5: free from 12.66 to 13.06 (clipboard, box): 25 mm from the bottom's flange.
BESIDE = {"lab3": {"duran_desiccator_dn250_01": (0.345, 0.0)}, "lab5": {"duran_desiccator_dn250_01": (0.345, 0.0)}}
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def lathe(rings, n):
    """(points, face counts, face indices) of the solid of revolution through rings [(radius, z)] with n sides: both ends closed by one n-sided face."""
    pts = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for r, z in rings for k in range(n)]
    cnt, idx = [n, n], [k for k in reversed(range(n))] + [n * (len(rings) - 1) + k for k in range(n)]
    for i in range(len(rings) - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            cnt.append(4)
            idx += [a, b, b + n, a + n]
    return pts, cnt, idx


def _mesh(stage, path, rings, n, like=None, binding=None):
    """A mesh prim of the lathe at path; like: a prim whose schemas, authored values and relationships it takes (a collider); binding: a drawn material."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    pts, cnt, idx = lathe(rings, n)
    m = UsdGeom.Mesh.Define(stage, path)
    p = m.GetPrim()
    if like is not None:
        for s in like.GetAppliedSchemas():
            p.AddAppliedSchema(s)
        for a in like.GetAttributes():
            if a.HasAuthoredValue() and a.GetName() not in ("points", "faceVertexCounts", "faceVertexIndices", "extent", "normals") and not a.GetName().startswith("xformOp"):
                p.CreateAttribute(a.GetName(), a.GetTypeName(), a.IsCustom()).Set(a.Get())
        for r in like.GetRelationships():
            if r.HasAuthoredTargets():
                p.CreateRelationship(r.GetName(), r.IsCustom()).SetTargets(r.GetTargets())
        p.GetAttribute("physxConvexHullCollision:hullVertexLimit").Set(max(8, min(64, len(pts)))) if p.GetAttribute("physxConvexHullCollision:hullVertexLimit") else None
    V = Vt.Vec3fArray([Gf.Vec3f(*q) for q in pts])
    m.CreatePointsAttr(V)
    m.CreateFaceVertexCountsAttr(Vt.IntArray(cnt))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(V))
    m.CreateSubdivisionSchemeAttr("none")
    if binding:
        UsdShade.MaterialBindingAPI.Apply(p)
        p.CreateRelationship("material:binding", False).SetTargets(binding)
    return p


def knob(stage, lid) -> dict:
    """The button on its neck, drawn and collided: the pin gets the neck's thickness and ends inside the button; -> what was written."""
    from pxr import Gf, UsdGeom, Vt

    got = {}
    vis = stage.GetPrimAtPath(f"{lid.GetPath()}/visual_0/geo")
    k = NECK_R / PIN_R
    if vis and vis.IsA(UsdGeom.Mesh):
        a = UsdGeom.Mesh(vis).GetPointsAttr()
        P, n = [], 0
        for x, y, z in a.Get():
            r = math.hypot(x, y)
            if z > 0.0865 and r < PIN_R + 5e-4:                       # the pin: its side ring and its top
                x, y, z, n = x * k, y * k, min(z, PIN_TOP - 0.006), n + 1
            P.append(Gf.Vec3f(float(x), float(y), float(z)))
        a.Set(Vt.Vec3fArray(P))
        got["drawn_pin_points"] = n
        b = vis.GetRelationship("material:binding").GetTargets()
        _mesh(stage, f"{lid.GetPath()}/visual_knob/geo", ((NECK_R, BUTTON[0][1] - 0.001),) + BUTTON, 48, binding=b)
        got["drawn_button"] = True
    col = stage.GetPrimAtPath(f"{lid.GetPath()}/collision_0/geo_ngon")
    cyl = stage.GetPrimAtPath(f"{lid.GetPath()}/collision_0/geo")
    if col and col.IsA(UsdGeom.Mesh):
        a = UsdGeom.Mesh(col).GetPointsAttr()
        if max(math.hypot(x, y) for x, y, _z in a.Get()) > NECK_R + 5e-4:
            a.Set(Vt.Vec3fArray([Gf.Vec3f(float(x * k), float(y * k), float(z)) for x, y, z in a.Get()]))
        q = _mesh(stage, f"{lid.GetPath()}/collision_knob/geo_ngon", BUTTON, 16, like=col)
        got["collided"] = "prism"
    elif cyl and cyl.IsA(UsdGeom.Cylinder):                           # (a room without the prism layer: the asset's own cylinder)
        UsdGeom.Cylinder(cyl).GetRadiusAttr().Set(NECK_R)
        q = _mesh(stage, f"{lid.GetPath()}/collision_knob/geo_ngon", BUTTON, 16)
        for s in ("PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxConvexHullCollisionAPI"):
            q.AddAppliedSchema(s)
        from pxr import Sdf

        q.CreateAttribute("physics:approximation", Sdf.ValueTypeNames.Token).Set("convexHull")
        for r in cyl.GetRelationships():
            if r.HasAuthoredTargets():
                q.CreateRelationship(r.GetName(), r.IsCustom()).SetTargets(r.GetTargets())
        got["collided"] = "hull"
    else:
        raise RuntimeError(f"lid repair: no knob collider under {lid.GetPath()}")
    UsdGeom.Imageable(q).CreatePurposeAttr("guide")
    UsdGeom.Imageable(q).CreateVisibilityAttr("invisible")
    return got


def desiccator(stage, unit_path, beside=None) -> dict:
    """One desiccator unit of the room: the lid a free body with its real knob, the bottom static; beside (x, y): the lid lies there, flange down.  -> report."""
    from pxr import Gf, Sdf, Usd

    u = stage.GetPrimAtPath(unit_path)
    base, lid = u.GetChild("base_link"), u.GetChild("lid")
    slide = stage.GetPrimAtPath(f"{unit_path}/joints/lid_joint")
    if not (base and lid and slide):
        raise RuntimeError(f"lid repair: {unit_path}: bottom, lid or slide not found")
    got = {"unit": str(unit_path).rsplit("/", 1)[-1]}
    slide.SetActive(False)
    fix = u.GetChild("physfix_root_joint")
    if fix:
        fix.SetActive(False)
    for s in ("PhysicsArticulationRootAPI", "PhysxArticulationAPI", "PhysicsRigidBodyAPI", "PhysicsMassAPI"):     # the bottom: static; its colliders stand in the room's static copy
        if s in base.GetAppliedSchemas():
            base.RemoveAppliedSchema(s)
    car = stage.GetPrimAtPath(f"{u.GetParent().GetPath()}/StaticCarcass_{u.GetName()}")
    n = 0
    for p in (Usd.PrimRange(car) if car else ()):
        r = p.GetRelationship("physics:filteredPairs")
        if r and any(str(t).startswith(str(lid.GetPath())) for t in r.GetTargets()):
            r.SetTargets([t for t in r.GetTargets() if not str(t).startswith(str(lid.GetPath()))])
            n += 1
    got["bottom_colliders_meeting_the_lid"] = n
    if not car:                                                          # (no static copy: the bottom's own colliders are on, and static now)
        got["bottom_colliders_meeting_the_lid"] = "own"
    lid.AddAppliedSchema("PhysxRigidBodyAPI")                           # as every free body of the room: the flag its contact rule switches is there before the physics starts
    lid.CreateAttribute("physxRigidBody:enableSpeculativeCCD", Sdf.ValueTypeNames.Bool).Set(False)
    lid.CreateAttribute("physics:centerOfMass", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(*LID_COM))
    lid.CreateAttribute("physics:diagonalInertia", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*LID_INERTIA))
    lid.CreateAttribute("physics:principalAxes", Sdf.ValueTypeNames.Quatf).Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    got.update(knob(stage, lid))
    if beside is not None:
        t = lid.GetAttribute("xformOp:translate")
        t.Set(Gf.Vec3d(float(beside[0]), float(beside[1]), 0.0))       # the unit's origin is the bench top: the flange's ground face on it
        got["lid"] = f"beside the bottom, {beside[0]:+.3f} {beside[1]:+.3f} m"
    else:
        got["lid"] = "on the flange"
    return got


def room(stage, root, lab=None) -> list:
    """Every desiccator of the room spawned at root (the room's /World), in the labs named in BESIDE: [report]."""
    if lab is None:
        from rua.host2 import room as ROOM

        lab = (ROOM.active() or {}).get("lab")
    out = []
    if str(lab) not in BESIDE:               # only the labs whose tasks work in it and whose reference answers ran with it (labs 3 and 5); the other labs' desiccators stay as they were
        DONE[str(root)] = out
        return out
    st = stage.GetPrimAtPath(f"{root}/L6/Storage")
    for u in (st.GetChildren() if st else ()):
        if u.GetName().startswith(UNIT) and u.IsActive():
            out.append(desiccator(stage, str(u.GetPath()), (BESIDE.get(str(lab)) or {}).get(u.GetName())))
    DONE[str(root)] = out
    if out:
        print("[host2] lid repair: " + "; ".join(f"{r['unit']}: lid a free body, {r['lid']}, knob {r.get('collided')}" for r in out), flush=True)
    return out
