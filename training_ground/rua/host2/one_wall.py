"""The outer face of a thin-walled vial as ONE body for the finger ends (ENV_FIX_1225 cause A).  Setting HOST2_ONE_WALL=1 (or a list of
kinds, comma separated); absent or 0 = the lab as it was.

What was wrong: the library's vials are hollow, so their wall is a ring of staves 1 mm thick (2 mL screw vial: 36 staves and a foot; its cap: 13 pieces).  A fingertip that is
0.6 mm deep in one stave gets a second, false contact 2 to 5 mm deep with the stave beside it, and the vial is thrown (the record of 12-24: all 8 force jumps over 14 N
came from that).  A person's finger meets one smooth glass face.

What is added: the SAME outer face once more as whole convex shapes (the hull of the staves' own corner points, cut at the heights in KINDS where the outline turns in: body |
neck; no size changes, nothing of the asset file is touched: the shapes are written on the room's stage over the spawned vial, beside its staves: collisions/wN/mesh).  They are met ONLY by the finger ends of both
hands (every collision shape under the links named in FINGER_ENDS).  Everything else - trays, racks, bench, needles, pipette tips, other glass, the rest of the hand - meets
ONLY the staves, as before: needles and tips need the hollow.  Cap against glass stays as the lab has it (its joint, its filtered pair).

How the filter is made (found in a small scene built as the lab is): Isaac Lab's scene has ONE collision group per environment and
the scene-wide inverted filter (isaaclab/cloner/cloner_utils.py filter_collisions: a group's list names whom it MEETS), and the simulator counts a shape in one group only
("Collisions are supported currently only in one collision group": a second membership does nothing).  So finger ends, whole shapes and staves are taken OUT of the
environment's group (its collection's excludes) and each gets a group of its own:
    finger ends   meet  the environment, the global things, the whole shapes, each other
    whole shapes  meet  the finger ends
    staves        meet  the environment, the global things, each other (vial against vial)
and the environment's and the global group get the finger ends and the staves added.  This is written right after Isaac Lab has made its own groups and before the first
simulation step (patch(): its filter_collisions is wrapped once).  A thing that is in NO group (authored after the build, as the racks and stands of rua/host2/room are)
meets every group, so it meets staves AND whole shapes: the same outer face twice; nothing of that kind goes into a vial.

Mass: the asset gives only the mass, the simulator works balance point and inertia out from all collision shapes, so the added shapes would change them.  They are written
down as the simulator has them TODAY (read back in the small scene without the shapes, KINDS "com" / "inertia"); for a kind without such a reading one density over the
staves is used (massprops(), an earlier check's) and the room's line says so.  IN THE LAB the build's own part lwmass (phys1214_lwmass.py) writes the real shell's mass, balance point
and inertia on every labware body AFTER this part (its table: 2 mL vial 15.022 mm, 210.55 / 210.55 / 49.01 e-9), so there the numbers are the table's with this on or off (read
back in a lab 1 room with it on, 12-25 02:44); what is written here counts only where that part is off.  What the lab sets while it runs (the filling) stays the lab's.

How to see it in a running room: the contact report of a finger-end link names the other shape's path: with this on it ends in /collisions/w0/mesh (or w1), never in
/collisions/cNNN/mesh; for the bench or a tray it is the other way round (seen so in lab 1, 12-25 02:50: thumb and index 3.1 and 3.8 N on the whole shape, the pad 4.3 N on the foot stave).  The room's line "[host2] one wall: groups ..." gives the counts.
No judge, tolerance, text, amount or published size changes.  Scene queries (rays, overlaps) do see the whole shapes: they close the mouth for a ray."""
from __future__ import annotations

import os
import re

ENV = "HOST2_ONE_WALL"
NAME = "one_wall"
MARK = "host2:one_wall_shape"                       # on each added shape; they are named w0, w1 beside the staves c000 .. (the lab's texts drop such part names: rua/host2/manual.py _PART)
CONTACT_M, REST_M = 0.002, 0.0                      # as the staves' own offsets in the asset files
FINGER_ENDS = ("thumb_2", "index_1", "middle_1")    # the last link of each digit of the Dex3 hand, both hands
# splits: heights in the part's own frame (m) at which the outline turns in, so that each band is convex.  com / inertia: the simulator's own reading of the part as it is
# today (a record of the project "base", 12-25: processor physics, the asset file alone on a plate), rounded to the last digit that both readings of a pair share.
KINDS = {
    "agilent_vial_2ml_screw": {"body": {"splits": (0.0251,), "round": {0: (0.0058, 0.0, 0.0245)}, "com": (0.0, 0.0, 0.014816), "inertia": (179.94e-9, 179.94e-9, 43.66e-9)},
                               "cap": {"splits": (), "com": (0.0, 0.0, 0.003776), "inertia": (3.723e-9, 3.723e-9, 5.545e-9)}},
    # the 20 mL headspace vial (body to its shoulder | neck): the same filter holds in the small scene (f3.json, 12-25 02:46: fingers 1 pair with the whole shape, needle and tip
    # down to 2.0 mm as today); NOT yet tried in the lab, so only when it is named: HOST2_ONE_WALL=agilent_vial_2ml_screw,agilent_hs_vial_20ml
    "agilent_hs_vial_20ml": {"by_name": True,
                             "body": {"splits": (0.066,), "com": (0.0, 0.0, 0.035477), "inertia": (7322.17e-9, 7322.17e-9, 1329.6e-9)},
                             "cap": {"splits": (), "com": (0.0, 0.0, 0.006622), "inertia": (304.86e-9, 304.86e-9, 469.96e-9)}},
}
STATE = {"whole": [], "pieces": [], "fingers": [], "done": {}, "groups": None, "patched": False, "pad": None}

# 12-25 (the record of the grip that bounces: a 2 g vial between two fingertips of 8 kg each, as the hand's drive makes them, 3 N, then 8.8 N, then
# 0 N for ten steps and the vial falls out).  HOST2_WALL_PAD_N_MM=<N per mm, 0 or absent = nothing>: the whole shapes, which only the finger ends meet,
# get a material of their own: the numbers of the material the lab gave them (friction, restitution, combine modes), and a compliant contact of that
# stiffness, damped critically for the vessel's own mass: a rubber pad between a fingertip and this vessel.  The staves keep the lab's material, so
# the cap in its thread and the vial on its pad are as hard as before.  Small scene (a record of the project, 20 vials between two driven tips,
# 64 passes): force ripple 0.045 N without, 0.012 at 20 N/mm, 0.001 at 5; creep of the held vial in 5 s 3.3 mm without, 0.29 at 20, 0.01 at 5; the
# tips then stand F / stiffness deep in the shape.  The stiffness of a fingertip's pad is ESTIMATED (no maker's number), to be counted in the lab.
PAD_ENV = "HOST2_WALL_PAD_N_MM"
PAD_SCOPE = "/World/one_wall_pad"


def pad_n_mm() -> float:
    try:
        v = float(os.environ.get(PAD_ENV, "0") or 0)
    except ValueError:
        v = 0.0
    return v if on() and v > 0 else 0.0


def pad_numbers(n_mm, mass_kg) -> tuple:
    """(stiffness N/m, damping N s/m): critical for the vessel's own mass on that spring.  Pure."""
    k = 1e3 * float(n_mm)
    return k, 2.0 * (k * float(mass_kg)) ** 0.5


def pad(stage) -> dict:
    """The whole shapes' own material (see above).  Called after the lab's materials are bound (with the groups).  -> {material name: [N/m, N s/m, shapes]}"""
    from pxr import Sdf, UsdPhysics, UsdShade

    n = pad_n_mm()
    out = {}
    if not n:
        return out
    for w in STATE["whole"]:
        q = stage.GetPrimAtPath(w)
        if not q.IsValid():
            continue
        b = q
        while b.IsValid() and not b.HasAPI(UsdPhysics.RigidBodyAPI):
            b = b.GetParent()
        m = b.GetAttribute("physics:mass").Get() if b.IsValid() and b.GetAttribute("physics:mass").IsValid() else None
        m = float(m) if m else 0.002
        src = UsdShade.MaterialBindingAPI(q).ComputeBoundMaterial("physics")[0]
        sp = src.GetPrim() if src else None
        if sp is not None and str(sp.GetPath()).startswith(PAD_SCOPE + "/"):
            continue                                                                # has its pad already
        name = f"{sp.GetName() if sp is not None and sp.IsValid() else 'plain'}_{round(m * 1e6)}mg"
        path = f"{PAD_SCOPE}/{name}"
        mp = stage.GetPrimAtPath(path)
        if not mp.IsValid():
            mp = UsdShade.Material.Define(stage, path).GetPrim()
            UsdPhysics.MaterialAPI.Apply(mp)
            if sp is not None and sp.IsValid():
                for sch in sp.GetAppliedSchemas():
                    if sch not in mp.GetAppliedSchemas():
                        mp.AddAppliedSchema(sch)
                for t in sp.GetAttributes():
                    if t.HasAuthoredValue() and t.GetName().startswith(("physics:", "physxMaterial:")):
                        mp.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom(), t.GetVariability()).Set(t.Get())
            if "PhysxMaterialAPI" not in mp.GetAppliedSchemas():
                mp.AddAppliedSchema("PhysxMaterialAPI")
            k, c = pad_numbers(n, m)
            mp.CreateAttribute("physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float).Set(float(k))
            mp.CreateAttribute("physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float).Set(float(c))
            mp.CreateAttribute("host2:one_wall_pad_of", Sdf.ValueTypeNames.String, True).Set(str(sp.GetPath()) if sp is not None and sp.IsValid() else "")
            out[name] = [round(k, 1), round(c, 3), 0]
        UsdShade.MaterialBindingAPI.Apply(q).Bind(UsdShade.Material(mp), UsdShade.Tokens.strongerThanDescendants, "physics")
        out.setdefault(name, [None, None, 0])[2] += 1
    STATE["pad"] = {"n_mm": n, "materials": out}
    print(f"[host2] one wall: pad {n:g} N/mm on {sum(v[2] for v in out.values())} whole shapes: {out}", flush=True)
    return out


# WHY the fingertips still kicked each other off the smooth wall (read in the lab, contact report of every step): the simulator
# renews a contact between two many-cornered hulls every ten steps or so, and now and then one of its four points comes out 2.3 mm deep where the thumb stands 0.06 to 0.2 mm in
# (the direction is 6 deg off, over a wall 24.5 mm tall that makes 2.3 mm); 22 N push the tips apart and the open vial falls.  A capsule has no such search: its depth is the distance to
# its axis less its radius.  HOST2_WALL_ROUND=1: a band named in KINDS "round" {band: (radius, foot, shoulder)} is a capsule instead of a hull: the drawn glass from the foot to the
# shoulder (11.6 mm across); its two round ends lie in the foot's plane downwards and over the shoulder round the neck, where only finger ends could meet them.
ROUND_ENV = "HOST2_WALL_ROUND"


def round_of(row, i):
    """(radius, foot, shoulder) of band i when it is made as a capsule, else None"""
    return ((row or {}).get("round") or {}).get(i) if os.environ.get(ROUND_ENV, "0") == "1" else None


def chosen() -> tuple:
    v = (os.environ.get(ENV) or "0").strip()
    if v in ("", "0"):
        return ()
    if v == "1":
        return tuple(sorted(k for k in KINDS if not KINDS[k].get("by_name")))
    return tuple(k for k in (x.strip() for x in v.split(",")) if k in KINDS)


def on() -> bool:
    return bool(chosen())


def part_of(usd_path):
    """(kind, 'body' | 'cap') of a labware file .../<kind>/body.usda or cap.usda; None for anything else"""
    m = re.search(r"/([A-Za-z0-9_]+)/(body|cap)\.usd[a-z]?$", str(usd_path or ""))
    return (m.group(1), m.group(2)) if m else None


def pieces(body) -> list:
    """[(path, corner points in the body's frame)] of every collision mesh under the body, the added shapes left out"""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    xc = UsdGeom.XformCache()
    inv = xc.GetLocalToWorldTransform(body).GetInverse()
    out = []
    for q in Usd.PrimRange(body):
        if q.HasAPI(UsdPhysics.CollisionAPI) and q.IsA(UsdGeom.Mesh) and not q.GetAttribute(MARK).IsValid():
            M = xc.GetLocalToWorldTransform(q) * inv
            out.append((str(q.GetPath()), np.array([list(M.Transform(Gf.Vec3d(*map(float, v)))) for v in UsdGeom.Mesh(q).GetPointsAttr().Get()])))
    return out


def massprops(pts, mass):
    """balance point and inertia (about it, diagonal) of the ring of hulls with one density over all pieces"""
    import numpy as np
    from scipy.spatial import ConvexHull

    Vt, C, A = 0.0, np.zeros(3), np.zeros((3, 3))
    for P in pts:
        h = ConvexHull(P)
        c0 = P.mean(0)
        for tri in h.simplices:
            T = np.stack([c0, *P[tri]])
            v = abs(np.linalg.det(T[1:] - T[0])) / 6.0
            c = T.mean(0)
            Vt += v
            C += v * c
            A += v * (T.T @ T + 16 * np.outer(c, c)) / 20.0
    C /= Vt
    A = (A / Vt - np.outer(C, C)) * mass
    return C, np.array([A[1, 1] + A[2, 2], A[0, 0] + A[2, 2], A[0, 0] + A[1, 1]])


def hulls(pts, splits=()) -> list:
    """the outer face: one convex hull per height band (a piece belongs to the band its highest corner is in) -> [(points, triangles wound outward)]"""
    import numpy as np
    from scipy.spatial import ConvexHull

    edges = [-np.inf, *splits, np.inf]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ps = [P for P in pts if lo <= P[:, 2].max() < hi]
        if not ps:
            continue
        Q = np.concatenate(ps)
        Q = Q[ConvexHull(Q).vertices]
        tri = ConvexHull(Q).simplices.copy()
        cen = Q.mean(0)
        for j, (u, v, w) in enumerate(tri):
            if np.dot(np.cross(Q[v] - Q[u], Q[w] - Q[u]), Q[u] - cen) < 0:
                tri[j] = (u, w, v)
        out.append((Q, tri))
    return out


def build(stage, body, row) -> dict:
    """adds the whole shapes under BODY/one_wall and writes the body's balance point and inertia down; -> {"whole": [paths], "pieces": [paths], "com", "inertia", "mass", "from"}"""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    pcs = pieces(body)
    pts = [P for _, P in pcs]
    mass = float(UsdPhysics.MassAPI(body).GetMassAttr().Get() or 0.0)
    d = {"pieces": [p for p, _ in pcs], "whole": [], "mass": mass}
    if not pcs:
        return d
    if mass > 0.0:
        if row.get("com") and row.get("inertia"):
            C, I, d["from"] = row["com"], row["inertia"], "the simulator's reading"
        else:
            C, I = massprops(pts, mass)
            d["from"] = "one density over the pieces (no reading for this kind)"
        ma = UsdPhysics.MassAPI.Apply(body)
        ma.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, C)))
        ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, I)))
        ma.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
        d["com"], d["inertia"] = [float(v) for v in C], [float(v) for v in I]
    # beside the staves, under the same "collisions" and as they lie (cNNN/mesh), named w0, w1: a ray that meets one is then told as the vial itself, as with a stave
    # (rua/isaac/clearance.py body_label gives "<vial>/w1", rua/host2/manual.py _PART drops a part named letter + digits; "one_wall" or "one_wall_w1" came into the text)
    home = str(stage.GetPrimAtPath(pcs[0][0]).GetParent().GetParent().GetPath()) if pcs[0][0].endswith("/mesh") else str(body.GetPath())
    rel = stage.GetPrimAtPath(pcs[0][0]).GetRelationship("material:binding:physics")
    mats = rel.GetTargets() if rel and rel.IsValid() else []
    for i, (Q, tri) in enumerate(hulls(pts, row.get("splits") or ())):
        UsdGeom.Xform.Define(stage, f"{home}/w{i}")
        cap = round_of(row, i)
        if cap:
            r, z0, z1 = map(float, cap)
            g = UsdGeom.Capsule.Define(stage, f"{home}/w{i}/mesh")
            g.CreateAxisAttr("Z")
            g.CreateRadiusAttr(r)
            g.CreateHeightAttr(z1 - z0)
            g.CreateExtentAttr([Gf.Vec3f(-r, -r, -0.5 * (z1 - z0) - r), Gf.Vec3f(r, r, 0.5 * (z1 - z0) + r)])
            g.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5 * (z0 + z1)))
        else:
            g = UsdGeom.Mesh.Define(stage, f"{home}/w{i}/mesh")
            g.CreatePointsAttr([Gf.Vec3f(*map(float, x)) for x in Q])
            g.CreateFaceVertexCountsAttr([3] * len(tri))
            g.CreateFaceVertexIndicesAttr([int(x) for x in tri.reshape(-1)])
        g.CreatePurposeAttr("guide")                                   # a collision shape, never drawn
        p = g.GetPrim()
        UsdPhysics.CollisionAPI.Apply(p)
        if not cap:
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        p.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(CONTACT_M)
        p.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(REST_M)
        p.CreateAttribute(MARK, Sdf.ValueTypeNames.Bool, True).Set(True)
        if mats:
            p.CreateRelationship("material:binding:physics").SetTargets(mats)
        d["whole"].append(str(p.GetPath()))
    return d


def _group(stage, path, includes, meets):
    from pxr import Sdf, UsdPhysics

    g = UsdPhysics.CollisionGroup.Define(stage, path)
    c = g.GetCollidersCollectionAPI()
    c.CreateExpansionRuleAttr("expandPrims")
    c.CreateIncludesRel().SetTargets([Sdf.Path(str(p)) for p in includes])
    g.CreateFilteredGroupsRel().SetTargets([Sdf.Path(str(p)) for p in meets])
    return g


def groups(stage, root="/World/collisions") -> dict:
    """Finger ends, whole shapes and staves out of each environment's group and into their own (see the top).  Called right after Isaac Lab made its groups."""
    from pxr import Sdf, Usd

    top = stage.GetPrimAtPath(root)
    out = {"envs": 0, "fingers": 0, "whole": 0, "pieces": 0}
    if not top or not top.IsValid():
        out["why"] = f"no {root}: the scene has no collision groups, nothing written (fingers would meet both shapes)"
        return out
    glob = f"{root}/global_group" if stage.GetPrimAtPath(f"{root}/global_group").IsValid() else None
    for g in [c for c in top.GetChildren() if re.fullmatch(r"group\d+", c.GetName())]:
        i = g.GetName()[5:]
        envs = [str(t) for t in Usd.CollectionAPI(g, "colliders").GetIncludesRel().GetTargets()]
        mine = {k: [p for p in STATE[k] if any(p.startswith(e + "/") for e in envs) and stage.GetPrimAtPath(p).IsValid()] for k in ("fingers", "whole", "pieces")}
        if not mine["whole"]:
            continue
        F, W, P = (f"{root}/{NAME}_{k}{i}" for k in ("fingers", "whole", "pieces"))
        base = [str(g.GetPath())] + ([glob] if glob else [])
        _group(stage, F, mine["fingers"], base + [W, F])
        _group(stage, W, mine["whole"], [F])
        _group(stage, P, mine["pieces"], base + [P])
        ex = Usd.CollectionAPI(g, "colliders").CreateExcludesRel()
        for p in mine["fingers"] + mine["whole"] + mine["pieces"]:
            ex.AddTarget(Sdf.Path(p))
        for h in [g] + ([stage.GetPrimAtPath(glob)] if glob else []):
            r = h.GetRelationship("physics:filteredGroups")
            r.AddTarget(Sdf.Path(F))
            r.AddTarget(Sdf.Path(P))
        out["envs"] += 1
        for k in mine:
            out[k] += len(mine[k])
    STATE["groups"] = out
    print(f"[host2] one wall: groups {out}", flush=True)
    try:
        pad(stage)
    except Exception as x:                                                          # the groups stand; a pad that could not be made is told
        print(f"[host2] one wall: PAD NOT MADE ({type(x).__name__}: {x})", flush=True)
    return out


# 12-25: QUESTIONS TO THE SCENE.  PhysX's rays, sweeps and overlap questions do not go by the collision groups: they met the whole shapes too.  A whole
# shape lies inside the vessel's own outline (a capsule's round ends do not: 5.8 mm under the foot), and it is solid: a ray straight down into an open
# vial met its lid at the rim, 29 mm above the floor (the live line of what lies below a held thing, rua/host2/below_it.py; 22 readers ask such
# questions).  With the wall on, the question interface the readers fetch (omni.physx.get_physx_scene_query_interface, fetched at each call) is wrapped
# once: a hit on a whole shape is never told (rays and sweeps go on to what lies behind it, overlap counts leave it out, the closest hit is the closest
# that is not a whole shape).  Every other hit is passed on untouched, so with the wall on the readers see the scene exactly as with the wall off.
_QW = {"n": -1, "set": frozenset()}


def whole_set() -> frozenset:
    if _QW["n"] != len(STATE["whole"]):
        _QW.update(n=len(STATE["whole"]), set=frozenset(STATE["whole"]))
    return _QW["set"]


_HIT = (("collision", "collision"), ("rigidBody", "rigid_body"), ("position", "position"), ("normal", "normal"), ("distance", "distance"), ("faceIndex", "face_index"),
        ("material", "material"), ("protoIndex", "protoIndex"))


class Questions:
    """The scene's question interface without the whole shapes (see above)."""

    def __init__(self, inner):
        self._q = inner

    def _all(self, f):
        def g(*a, **k):
            dropped, W = [0], whole_set()

            def wrap(cb):
                def h(hit):
                    if str(hit.collision) in W:
                        dropped[0] += 1
                        return True
                    return cb(hit)
                return h
            r = f(*[wrap(x) if callable(x) else x for x in a], **{n: (wrap(x) if callable(x) else x) for n, x in k.items()})
            return r - dropped[0] if dropped[0] and isinstance(r, int) and not isinstance(r, bool) else r
        return g

    def raycast_closest(self, origin, direction, distance, *a, **k):
        r = self._q.raycast_closest(origin, direction, distance, *a, **k)
        W = whole_set()
        if not W or not r.get("hit") or str(r.get("collision")) not in W:
            return r
        best = []

        def cb(hit):
            if str(hit.collision) not in W and (not best or float(hit.distance) < best[0]["distance"]):
                best[:] = [{d: getattr(hit, a_) for d, a_ in _HIT if hasattr(hit, a_)}]
                best[0]["distance"] = float(hit.distance)
            return True
        self._q.raycast_all(origin, direction, distance, cb)
        if not best:
            return {"hit": False}
        out = dict(r)
        out.update(best[0])
        return out

    def __getattr__(self, n):
        f = getattr(self._q, n)
        return self._all(f) if whole_set() and callable(f) and (n.endswith("_all") or n.startswith("overlap_")) else f


def questions(mod=None) -> bool:
    """omni.physx's get_physx_scene_query_interface is wrapped once (see above).  mod: the module, for the tests."""
    if mod is None:
        import omni.physx as mod
    inner = mod.get_physx_scene_query_interface
    if getattr(inner, "one_wall_inner", None) is not None:
        return False

    def get_physx_scene_query_interface(*a, **k):
        return Questions(inner(*a, **k)) if on() and whole_set() else inner(*a, **k)

    get_physx_scene_query_interface.one_wall_inner = inner
    mod.get_physx_scene_query_interface = get_physx_scene_query_interface
    print("[host2] one wall: questions to the scene leave the whole shapes out", flush=True)
    return True


def patch() -> bool:
    """Isaac Lab's maker of the scene's collision groups is wrapped once: ours are written right after its own (before the first simulation step)."""
    if STATE["patched"]:
        return False
    import isaaclab.cloner as _C
    from isaaclab.cloner import cloner_utils as _U

    inner = _U.filter_collisions

    def filter_collisions(stage, physicsscene_path, collision_root_path, prim_paths, global_paths=[]):
        r = inner(stage, physicsscene_path, collision_root_path, prim_paths, global_paths)
        if on():
            try:
                groups(stage, collision_root_path)
            except Exception as e:                                       # the room must come up; the line says that the filter is missing
                print(f"[host2] one wall: groups NOT written: {e!r}", flush=True)
        return r

    filter_collisions.one_wall_inner = inner
    _U.filter_collisions = filter_collisions
    _C.filter_collisions = filter_collisions
    STATE["patched"] = True
    try:
        questions()
    except Exception as e:                                               # the room must come up; the line says that questions still meet the whole shapes
        print(f"[host2] one wall: questions NOT wrapped: {e!r}", flush=True)
    return True


def hands_spawned(root, stage) -> dict:
    """The robot at `root` stands on the stage: the collision shapes of its finger ends are remembered."""
    from pxr import Usd, UsdPhysics

    found = []
    for b in Usd.PrimRange(stage.GetPrimAtPath(str(root))):
        if b.HasAPI(UsdPhysics.RigidBodyAPI) and "_hand_" in b.GetName() and any(f in b.GetName() for f in FINGER_ENDS):
            found += [str(q.GetPath()) for q in Usd.PrimRange(b) if q.HasAPI(UsdPhysics.CollisionAPI)]
    STATE["fingers"] = sorted(set(STATE["fingers"] + found))
    patch()
    out = {"finger_end_shapes": len(found)}
    print(f"[host2] one wall: hands of {root}: {out}", flush=True)
    return out


class RepairPart:
    """host2's entry in the build's part list, after the parts that change a vessel's pieces (cap_home, neck_cover): the hull is made of the pieces as they then are."""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        kp = part_of(getattr(cfg, "usd_path", None))
        if kp is None or kp[0] not in chosen() or kp[1] not in KINDS[kp[0]]:
            return
        import isaaclab.sim as sim_utils
        from pxr import Sdf, UsdPhysics

        patch()
        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            top = stage.GetPrimAtPath(str(root))
            if not top.IsValid() or top.GetAttribute("host2:one_wall").IsValid():
                continue
            if top.IsInstance():                                        # pieces inside an instance cannot be read or added to: a plain prim first
                top.SetInstanceable(False)
            body = top if top.HasAPI(UsdPhysics.RigidBodyAPI) else next((c for c in top.GetChildren() if c.HasAPI(UsdPhysics.RigidBodyAPI)), top)
            d = build(stage, body, KINDS[kp[0]][kp[1]])
            STATE["whole"] = sorted(set(STATE["whole"] + d["whole"]))
            STATE["pieces"] = sorted(set(STATE["pieces"] + d["pieces"]))
            STATE["done"][str(root)] = {a: (len(b) if a in ("whole", "pieces") else b) for a, b in d.items()}
            top.CreateAttribute("host2:one_wall", Sdf.ValueTypeNames.String, True).Set("/".join(kp))
            print(f"[host2] one wall: {root}: {STATE['done'][str(root)]}", flush=True)
