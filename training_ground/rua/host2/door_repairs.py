"""Instrument doors made as the real ones are, as the lab is built.  Setting HOST2_DOOR_REPAIR=1; default 0 = the assets as shipped.

Ion chromatograph (thermo_dionexintegrion), two things its asset has wrong:

1. Nothing to pull at.  The asset has a solid rib (170 x 17 x 9 mm) on the leaf, no room behind it, and the housing's side wall ends 3 mm in front of the
   leaf's back: no finger gets behind the leaf, a pinch slides off (six tries, 4 to 9 deg of 86).  The real door has a finger recess in its free side, right
   behind the front panel's edge, at half height: photographs on pages 1 and 13 of the maker's brochure BR71858-EN (assets.thermofisher.com, "Dionex Integrion HPIC
   system"); scaled by the door's height (0.414 m in the asset) and depth (90 .. 110 mm) it is about 93 mm high, 14 .. 18 mm from front to back, its middle 47 .. 48 % of the
   door's height below its top.  Here: that much is taken out of the front edge of the housing's left wall, behind the leaf: 92 x 17 mm.
2. The leaf shuts over the manual injection port.  On the real instrument the port sits beside the status lights, outside the shut door, whose upper free corner is cut out
   round it (brochure page 15; operator manual 22153-97003 figures 3 and 27), and the syringe stays in it while the sample is injected and the run goes on (the manual's
   step 6 on page 55; an open column door stops a run with an error).  Here: that corner of the leaf is cut out round the asset's port: 26 x 67 mm.

The collision boxes, what is drawn and the parsed description (gestures._urdf: the step's facts, the judge's grip, the reward) all lose the same volumes.  Written before the
physics starts; masses, joints and no file of the build change.  Everything is given in the frame of the part it belongs to, m."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_DOOR_REPAIR"
EPS = 1e-5
REPAIRS = {
    "thermo_dionexintegrion": {
        # (link, the prim of its frame under the asset, lo, hi of what is taken out)
        "cuts": (("main_door", "Geometry/base_link/main_door", (-0.287, -0.007, 0.347), (-0.2595, 0.007, 0.415)),
                 ("left_shell", "Geometry/base_link", (-0.151, -0.268, 0.218), (-0.137, -0.247, 0.310))),
        # joint: (link, lo, hi, normal, room): the strip of the leaf's inner side a fingertip gets behind while the leaf is shut
        "pull": {"main_door_joint": ("main_door", (-0.286, 0.006, 0.175), (-0.269, 0.006, 0.267), (0.0, 1.0, 0.0), 0.017)},
    },
}
DONE: dict = {}                      # prim path of the asset -> what was written


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def left_over(lo, hi, clo, chi) -> list:
    """The boxes that stay of lo..hi when clo..chi is taken out: [(lo, hi)], the largest first; [(lo, hi)] when they do not meet."""
    lo, hi, clo, chi = (np.array(x, float) for x in (lo, hi, clo, chi))
    whole, out = [(lo.copy(), hi.copy())], []
    for k in (2, 1, 0):
        a, b = max(lo[k], clo[k]), min(hi[k], chi[k])
        if b - a <= EPS:
            return whole
        if a - lo[k] > EPS:
            q = hi.copy()
            q[k] = a
            out.append((lo.copy(), q))
        if hi[k] - b > EPS:
            q = lo.copy()
            q[k] = b
            out.append((q, hi.copy()))
        lo[k], hi[k] = a, b
    return sorted(out, key=lambda t: -float(np.prod(t[1] - t[0])))


def cut_rows(rows, lo, hi) -> list:
    """A link's rows [(xyz, rpy, size)] of the parsed description with lo..hi taken out (rows turned in their link are left alone)."""
    out = []
    for xyz, rpy, size in rows:
        c, h = np.array(xyz, float), 0.5 * np.array(size, float)
        if max(abs(float(a)) for a in rpy) > 1e-6:
            out.append((xyz, rpy, size))
            continue
        out += [(tuple(float(v) for v in 0.5 * (a + b)), tuple(rpy), tuple(float(v) for v in b - a)) for a, b in left_over(c - h, c + h, lo, hi)]
    return out


def describe(iid) -> bool:
    """The repair in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    _joints, links = G._urdf(iid)
    if links is None:
        return False
    for link, _prim, lo, hi in REPAIRS[iid]["cuts"]:
        links[link] = cut_rows(links[link], lo, hi)
    return True


def pull(iid, joint):
    """(link, lo, hi, normal, room) of the strip behind the shut leaf, None without a repair."""
    return REPAIRS.get(str(iid), {}).get("pull", {}).get(joint) if on() else None


# ---------------------------------------------------------------- on the stage
def _box_in(prim, frame):
    """(lo, hi) of a unit cube prim in the frame prim's axes, and the matrix parent of the prim -> frame; None when it is turned there."""
    from pxr import UsdGeom

    xc = UsdGeom.XformCache()
    w = xc.GetLocalToWorldTransform(frame).GetInverse()
    m, p = np.array(xc.GetLocalToWorldTransform(prim) * w), xc.GetLocalToWorldTransform(prim.GetParent()) * w
    s = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0)
    A = m[:3, :3] * s                                       # rows: the cube's edges
    if np.count_nonzero(np.abs(A) > 1e-6) != 3:
        return None, p
    h = 0.5 * np.abs(A).sum(0)
    return (m[3, :3] - h, m[3, :3] + h), p


def _put(prim, lo, hi, parent, size=1.0):
    from pxr import Gf, UsdGeom

    c, d = 0.5 * (lo + hi), (hi - lo) / size
    T = Gf.Matrix4d(d[0], 0, 0, 0, 0, d[1], 0, 0, 0, 0, d[2], 0, float(c[0]), float(c[1]), float(c[2]), 1)
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(T * parent.GetInverse())


def cut_cube(stage, prim, frame, lo, hi) -> int:
    """A collision cube without lo..hi: the prim becomes the largest box that stays, the others are made beside it, with everything else it has.  -> boxes, 0: not met."""
    from pxr import UsdGeom

    b, parent = _box_in(prim, frame)
    if b is None:
        return 0
    boxes = left_over(*b, lo, hi)
    if len(boxes) == 1 and np.allclose(boxes[0][0], b[0]) and np.allclose(boxes[0][1], b[1]):
        return 0
    size = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0)
    for i, (a, e) in enumerate(boxes[1:], 1):
        q = UsdGeom.Cube.Define(stage, prim.GetParent().GetPath().AppendChild(f"{prim.GetName()}_cut{i}")).GetPrim()
        for s in prim.GetAppliedSchemas():
            q.AddAppliedSchema(s)
        for t in prim.GetAttributes():
            if t.HasAuthoredValue() and not t.GetName().startswith("xformOp"):
                q.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom()).Set(t.Get())
        for r in prim.GetRelationships():
            if r.HasAuthoredTargets():
                q.CreateRelationship(r.GetName()).SetTargets(r.GetTargets())
        _put(q, a, e, parent, size)
    _put(prim, *boxes[0], parent, size)
    return len(boxes)


def cut_mesh(prim, frame, lo, hi) -> int:
    """A drawn box without lo..hi (its small bevels go): six flat faces a box, in the mesh's own prim, material and all.  -> boxes, 0: not met or no box."""
    from pxr import Gf, UsdGeom, Vt

    xc = UsdGeom.XformCache()
    M = xc.GetLocalToWorldTransform(prim) * xc.GetLocalToWorldTransform(frame).GetInverse()
    m, back = UsdGeom.Mesh(prim), M.GetInverse()
    P = np.array([list(M.Transform(Gf.Vec3d(*[float(c) for c in p]))) for p in m.GetPointsAttr().Get()])
    a, b = P.min(0), P.max(0)
    d = np.minimum(np.abs(P - a), np.abs(P - b))
    if float(d.min(1).max()) > 0.002:                       # every corner on the box's own faces: it is one
        return 0
    boxes = left_over(a, b, lo, hi)
    if len(boxes) == 1 and np.allclose(boxes[0][0], a) and np.allclose(boxes[0][1], b):
        return 0
    pts, n = [], 0
    for p, q in boxes:
        for k in range(3):
            u, w = (k + 1) % 3, (k + 2) % 3
            for s in (0, 1):
                f = []
                for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)) if s else ((0, 0), (0, 1), (1, 1), (1, 0)):
                    v = np.zeros(3)
                    v[k], v[u], v[w] = (p, q)[s][k], (p, q)[x][u], (p, q)[y][w]
                    f.append(v)
                pts += f
                n += 1
    V = [Gf.Vec3f(*[float(c) for c in back.Transform(Gf.Vec3d(*[float(c) for c in v]))]) for v in pts]
    m.GetPointsAttr().Set(Vt.Vec3fArray(V))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray([4] * n))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray(list(range(4 * n))))
    m.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(V)))
    return len(boxes)


def repair(stage, root, iid) -> dict:
    """Both changes on the stage: {link: (collision boxes, drawn boxes)}.  A part that is not found raises: the build's own report names it."""
    from pxr import Usd, UsdGeom

    got = {}
    for link, at, lo, hi in REPAIRS[iid]["cuts"]:
        frame, cubes, meshes = stage.GetPrimAtPath(f"{root}/{at}"), 0, 0
        for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
            if p.IsA(UsdGeom.Cube) and p.GetName().startswith(link + "__collision_"):
                cubes += cut_cube(stage, p, frame, lo, hi)
            elif p.IsA(UsdGeom.Mesh) and p.GetName() == f"{iid}__{link}":
                meshes += cut_mesh(p, frame, lo, hi)
        if not cubes or not meshes:
            raise RuntimeError(f"door repair: {link} of {root}: {cubes} collision boxes, {meshes} drawn boxes")
        got[link] = (cubes, meshes)
    return got


class RepairPart:
    """host2's entry in the build's part list: before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils
        from pxr import Usd

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            for iid in REPAIRS:
                if iid in str(root).rsplit("/", 1)[-1] and not any(p.GetName().endswith("_cut1") for p in Usd.PrimRange(stage.GetPrimAtPath(root))):      # (asked of the stage: it can be made anew)
                    DONE[str(root)] = repair(stage, str(root), iid)
                    describe(iid)
                    print(f"[host2] door repair: {iid}: " + ", ".join(f"{k} {a} collision and {b} drawn boxes" for k, (a, b) in DONE[str(root)].items()), flush=True)
