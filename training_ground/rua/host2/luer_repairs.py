"""12-22: the mouth of a Luer port as a moulded part has it: a small lead-in.  Setting HOST2_LUER_LEADIN=1; default 0 = the asset as shipped.

What was wrong.  The ion chromatograph's manual injection port (thermo_dionexintegrion, link sample_port) is a female 6 % Luer cone, twelve flat plates round
a 4.29 mm opening that ends in a sharp flat rim; the 2 mL syringe's tip is the real taper, 3.93 mm at its end (measured on the stage: 3.926 .. 4.406 mm over
8 mm).  So the tip passes the rim only when it is within 0.18 mm of the port's axis, and a tip that touches the flat rim is not led anywhere: measured by hand
with the model's controls, lab 2 water panel k 47: the tip stood at the mouth ("4.8 mm short") in 13 of 14 pushes, offsets tried up to 0.45 mm to every side.
Real parts are not sharp there: the nose of a moulded male Luer tip is rounded and the female mouth has a broken edge (ISO 80369-7 gives the cone's diameters
and lets the tip's end be rounded; a radius of some tenths of a mm on each part is usual for moulded polypropylene / PEEK - an ENGINEERING ESTIMATE, no
maker's drawing of Thermo's Luer adapter P/N 024305 was found).  The syringe's body is a library asset and stays as it is; both edge radii are given to the
port's mouth: the first LEAD_M (0.6 mm) of every plate is taken away and a facet at 45 deg is set in its place, so the mouth opens to 4.29 + 2 x 0.6 mm and a
tip up to about 0.7 mm beside the axis is led in.  From 0.6 mm depth on the cone is the asset's own: the seat, its depth and the judge's numbers do not change.

Collision bodies and the parsed description (gestures._urdf: facts, reward) get the same plates.  What is drawn is not changed: 0.6 mm at the edge of a 4 mm
hole is under a pixel in every camera of the robot.  Written before the physics starts; no file of the build changes."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_LUER_LEADIN"
LEAD_M = 0.0006                  # depth and width of the lead-in (estimate, see above)
PLATE_T_M = 0.001                # thickness of the facet plates (inside the old plates' 2.855 mm)
PORTS = {"thermo_dionexintegrion": ("sample_port", 12)}        # asset -> (link, number of cone plates)
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ------------------------------------------------------------------------------------------------ pure (unit-tested)
def lead_in(boxes, lead=LEAD_M, t=PLATE_T_M):
    """boxes: the cone's plates [(centre (3), R (3x3, columns = the box's unit edges: along the cone toward its mouth or away, tangential, radial), size (3))]
    in one frame.  -> (the plates shortened by `lead` at the mouth, the facet plates [(centre, R, size)]).  The mouth is the wide end."""
    C = np.array([b[0] for b in boxes], float)
    c0 = C.mean(0)
    out, facets = [], []
    ax = np.zeros(3)
    for c, R, s in boxes:
        R = np.asarray(R, float)
        rad = np.asarray(c, float) - c0
        ux = R[:, 0] if float(R[:, 0] @ rad) > 0 else -R[:, 0]          # along the plate toward the wide end (it leans outward that way)
        ax += ux
    a = ax / np.linalg.norm(ax)                                          # the port's axis, toward its mouth
    for c, R, s in boxes:
        c, R, s = np.asarray(c, float), np.asarray(R, float), np.asarray(s, float)
        rad = c - c0
        o = rad - (rad @ a) * a
        o /= np.linalg.norm(o)                                           # outward
        ux = R[:, 0] if float(R[:, 0] @ o) > 0 else -R[:, 0]
        uz = R[:, 2] if float(R[:, 2] @ o) > 0 else -R[:, 2]
        cut = lead / float(ux @ a)                                       # along the plate for `lead` along the axis
        s2 = s.copy()
        s2[0] = s[0] - cut
        c2 = c - ux * cut / 2
        out.append((c2, R, s2))
        A = c2 + ux * s2[0] / 2 - uz * s[2] / 2                          # the inner face's edge where the shortened plate ends
        u = (a + o) / np.sqrt(2.0)                                       # the facet: 45 deg outward toward the mouth
        n = (o - a) / np.sqrt(2.0)                                       # into the material
        w = np.cross(n, u)
        lc = lead * np.sqrt(2.0)
        facets.append((A + u * lc / 2 + n * t / 2, np.stack([u, w, n], 1), np.array([lc, s[1], t])))
    return out, facets


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def mat_rpy(R):
    R = np.asarray(R, float)
    return (float(np.arctan2(R[2, 1], R[2, 2])), float(-np.arcsin(max(-1.0, min(1.0, R[2, 0])))), float(np.arctan2(R[1, 0], R[0, 0])))


def cone_rows(rows, n):
    """The indices of the cone's plates among a link's rows [(xyz, rpy, size)]: the n boxes of one size, longest edge first."""
    by = {}
    for i, (_xyz, _rpy, size) in enumerate(rows):
        if len(size) == 3:
            key = next((q for q in by if max(abs(a - float(v)) for a, v in zip(q, size)) < 2e-5), None)
            by.setdefault(key or tuple(float(v) for v in size), []).append(i)
    got = [v for v in by.values() if len(v) == n]
    return got[0] if len(got) == 1 else []


def lead_rows(rows, n, lead=LEAD_M) -> list:
    """A link's rows with the lead-in: the cone's plates shortened in place, the facets at the end.  No cone found: the rows as they are."""
    idx = cone_rows(rows, n)
    if not idx:
        return list(rows)
    out, facets = lead_in([(rows[i][0], rpy_mat(*rows[i][1]), rows[i][2]) for i in idx], lead)
    new = list(rows)
    for i, (c, _R, s) in zip(idx, out):
        new[i] = (tuple(float(v) for v in c), tuple(rows[i][1]), tuple(float(v) for v in s))
    return new + [(tuple(float(v) for v in c), mat_rpy(R), tuple(float(v) for v in s)) for c, R, s in facets]


def describe(iid) -> bool:
    """The lead-in in the parsed description of the asset (read once per process)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    _joints, links = G._urdf(iid)
    link, n = PORTS[iid]
    if links is None or link not in links or len(cone_rows(links[link], n)) != n or len(links[link]) > 2 * n + 2:
        return False
    links[link] = lead_rows(links[link], n)
    return True


# ---------------------------------------------------------------- on the stage
def repair(stage, root, iid) -> int:
    """The cone's collision plates of the asset at `root` shortened, the facets made beside them with everything else they have.  -> facets made."""
    from pxr import Gf, Usd, UsdGeom

    link, n = PORTS[iid]
    cubes = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdGeom.Cube) and p.GetName().startswith(link + "__collision_")]
    by = {}
    for p in cubes:
        m = np.array(UsdGeom.Xformable(p).GetLocalTransformation())
        k = float(UsdGeom.Cube(p).GetSizeAttr().Get() or 2.0)
        e = m[:3, :3] * k                                               # rows: the cube's edges in its parent
        s = np.linalg.norm(e, axis=1)
        key = next((q for q in by if q[0] == str(p.GetParent().GetPath()) and max(abs(a - float(v)) for a, v in zip(q[1], s)) < 2e-5), None)       # one size: within 0.02 mm
        by.setdefault(key or (str(p.GetParent().GetPath()), tuple(float(v) for v in s)), []).append((p, m[3, :3].copy(), (e / s[:, None]).T, s, k))
    sets = [v for v in by.values() if len(v) == n]
    if len(sets) != 1:
        raise RuntimeError(f"luer lead-in: {link} of {root}: {len(cubes)} collision boxes, {len(sets)} cones of {n} plates")
    cone = sets[0]
    out, facets = lead_in([(c, R, s) for _p, c, R, s, _k in cone])

    def put(prim, c, R, s, k):
        E = (np.asarray(R, float) * (np.asarray(s, float) / k)).T        # rows: the edges over the cube's own size
        if np.linalg.det(E) < 0:
            E[1] = -E[1]
        M = Gf.Matrix4d(*[float(v) for v in E[0]], 0.0, *[float(v) for v in E[1]], 0.0, *[float(v) for v in E[2]], 0.0, *[float(v) for v in c], 1.0)
        UsdGeom.Xformable(prim).MakeMatrixXform().Set(M)

    for (p, _c, R, _s, k), (c2, _R2, s2), (cf, Rf, sf) in zip(cone, out, facets):
        q = UsdGeom.Cube.Define(stage, p.GetParent().GetPath().AppendChild(f"{p.GetName()}_lead")).GetPrim()
        for sch in p.GetAppliedSchemas():
            q.AddAppliedSchema(sch)
        for t in p.GetAttributes():
            if t.HasAuthoredValue() and not t.GetName().startswith("xformOp"):
                q.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom()).Set(t.Get())
        for r in p.GetRelationships():
            if r.HasAuthoredTargets():
                q.CreateRelationship(r.GetName()).SetTargets(r.GetTargets())
        put(q, cf, Rf, sf, k)
        put(p, c2, R, s2, k)
    return len(facets)


class RepairPart:
    """host2's entry in the build's part list: before the parts that copy a collider's final offsets and materials (as door_repairs.RepairPart)."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils
        from pxr import Usd

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            for iid in PORTS:
                if iid in str(root).rsplit("/", 1)[-1] and not any(p.GetName().endswith("_lead") for p in Usd.PrimRange(stage.GetPrimAtPath(root))):
                    DONE[str(root)] = repair(stage, str(root), iid)
                    try:
                        described = describe(iid)
                    except Exception as exc:  # noqa: BLE001 - the description's rows are not as expected: say so, the lab still starts
                        described = False
                        print(f"[host2] luer lead-in: description: {type(exc).__name__}: {exc}"[:300], flush=True)
                    print(f"[host2] luer lead-in: {iid}: {DONE[str(root)]} facets at the port's mouth, description {'changed' if described else 'NOT changed'}", flush=True)
