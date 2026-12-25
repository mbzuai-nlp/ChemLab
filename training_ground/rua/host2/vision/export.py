"""export.py - runs INSIDE the simulator: the visible geometry of the live stage as plain arrays.

export(path) walks every visible mesh / basic shape (instances included), triangulates it and stores its points in the frame of the
rigid body that carries it (the nearest ancestor with a rigid-body schema) or in the world frame when nothing carries it.  One colour
per triangle: the bound material's constant diffuse colour (per face subset when the mesh has subsets), else the display colour,
else mid grey.  Textures are not read.  Result (np.savez): pts (V,3) float32, vbody (V) int32 (-1 = static), tris (F,3) int32,
fcol (F,3) uint8, bodies (paths), pose0 (B,7) x y z qx qy qz qw of each body as the stage has it, fixed (B) uint8: 1 = a body that
stays where the room puts it (kinematic, not switched on, or held to the world by a fixed joint: a pad, a stand, an instrument's housing).
"""
from __future__ import annotations

import time

import numpy as np

GREY = (0.62, 0.62, 0.62)
COLOR_INPUTS = ("diffuseColor", "diffuse_color_constant", "base_color", "baseColor", "diffuse_tint", "albedo_color", "color")


def tri_fan(counts, idx):
    """faces (vertex counts + indices) -> triangles (T,3) and the face each triangle came from."""
    counts = np.asarray(counts, np.int64)
    idx = np.asarray(idx, np.int64)
    if counts.size == 0 or idx.size == 0:
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    if (counts == 3).all():
        return idx.reshape(-1, 3), np.arange(len(counts))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris, face = [], []
    for k in range(1, int(counts.max()) - 1):
        m = counts > k + 1
        s = starts[m]
        tris.append(np.stack([idx[s], idx[s + k], idx[s + k + 1]], 1))
        face.append(np.nonzero(m)[0])
    return np.concatenate(tris), np.concatenate(face)


def _grid(nu, nv, f):
    """a closed parametric surface f(u, v) -> points, on an nu x nv grid -> (pts, tris)."""
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1), indexing="ij")
    pts = f(u.ravel(), v.ravel())
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = (i * (nv + 1) + j).ravel()
    b, c, d = a + nv + 1, a + 1, a + nv + 2
    return pts, np.concatenate([np.stack([a, b, c], 1), np.stack([c, b, d], 1)])


def basic_shape(kind, g):
    """UsdGeom Cube / Sphere / Cylinder / Capsule / Cone / Plane -> (pts, tris) in the prim's own frame, or None."""
    ax = {"X": 0, "Y": 1, "Z": 2}

    def along(axis, r, h):      # points with the shape's axis on Z -> on the prim's axis
        def f(p):
            k = ax.get(axis, 2)
            return p if k == 2 else (p[:, [2, 0, 1]] if k == 0 else p[:, [1, 2, 0]])
        return f
    tau = 2 * np.pi
    if kind == "Cube":
        s = float(g.GetAttribute("size").Get() or 2.0) / 2
        p = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)], float)
        q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return p, np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))])
    if kind == "Sphere":
        r = float(g.GetAttribute("radius").Get() or 1.0)
        return _grid(24, 12, lambda u, v: r * np.stack([np.cos(tau * u) * np.sin(np.pi * v), np.sin(tau * u) * np.sin(np.pi * v), np.cos(np.pi * v)], 1))
    if kind in ("Cylinder", "Cone", "Capsule"):
        r = float(g.GetAttribute("radius").Get() or 1.0)
        h = float(g.GetAttribute("height").Get() or 2.0)
        fix = along(g.GetAttribute("axis").Get() or "Z", r, h)
        if kind == "Capsule":
            def f(u, v):
                th = np.pi * v
                z = np.where(v < 0.5, h / 2, -h / 2) + r * np.cos(th)
                return np.stack([r * np.sin(th) * np.cos(tau * u), r * np.sin(th) * np.sin(tau * u), z], 1)
            p, t = _grid(24, 12, f)
            return fix(p), t
        # profile radius along v in 4 segments: axis -> rim -> rim -> axis (caps included)
        prof_r = np.array([0.0, r, r if kind == "Cylinder" else 0.0, 0.0])
        prof_z = np.array([-h / 2, -h / 2, h / 2, h / 2])

        def f(u, v):
            k = np.clip((v * 3).astype(int), 0, 2)
            w = v * 3 - k
            rr = prof_r[k] * (1 - w) + prof_r[k + 1] * w
            zz = prof_z[k] * (1 - w) + prof_z[k + 1] * w
            return np.stack([rr * np.cos(tau * u), rr * np.sin(tau * u), zz], 1)
        p, t = _grid(24, 3, f)
        return fix(p), t
    if kind == "Plane":
        w = float(g.GetAttribute("width").Get() or 2.0) / 2
        ln = float(g.GetAttribute("length").Get() or 2.0) / 2
        k = ax.get(g.GetAttribute("axis").Get() or "Z", 2)
        p = np.zeros((4, 3))
        o = [i for i in range(3) if i != k]
        p[:, o[0]] = [-w, w, w, -w]
        p[:, o[1]] = [-ln, -ln, ln, ln]
        return p, np.array([[0, 1, 2], [0, 2, 3]])
    return None


def export(path, root="/"):
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    t0 = time.perf_counter()
    stage = get_current_stage()
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    mat_col, body_of, bodies, pose0, fixed = {}, {}, [], [], []
    stats = {"meshes": 0, "shapes": 0, "skipped_invisible": 0, "skipped_purpose": 0, "empty": 0, "no_material_colour": 0,
             "textured": 0}

    def material_colour(prim):
        try:
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        except Exception:      # noqa: BLE001 - a broken binding is 'no material'
            return None
        if not mat:
            return None
        key = str(mat.GetPath())
        if key in mat_col:
            return mat_col[key]
        col = None
        for ctx in ("mdl", None):
            src = mat.ComputeSurfaceSource(ctx) if ctx else mat.ComputeSurfaceSource()
            sh = src[0] if isinstance(src, tuple) else src
            if not sh:
                continue
            textured = False
            for name in COLOR_INPUTS:
                inp = sh.GetInput(name)
                if not inp:
                    continue
                if inp.HasConnectedSource():
                    textured = True
                    continue
                v = inp.Get()
                if v is not None and len(v) >= 3:
                    col = (float(v[0]), float(v[1]), float(v[2]))
                    break
            if col is None and textured:
                stats["textured"] += 1
            if col is not None:
                break
        mat_col[key] = col
        return col

    def body_index(prim):
        p = prim
        chain = []
        while p and str(p.GetPath()) != "/":
            key = str(p.GetPath())
            if key in body_of:
                idx = body_of[key]
                break
            chain.append(key)
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                m = np.array(xc.GetLocalToWorldTransform(p), float)
                rot = m[:3, :3] / np.linalg.norm(m[:3, :3], axis=1, keepdims=True)
                idx = len(bodies)
                bodies.append(key)
                pose0.append((m[3, :3].copy(), rot))
                rb = UsdPhysics.RigidBodyAPI(p)
                fixed.append(bool(rb.GetKinematicEnabledAttr().Get()) or rb.GetRigidBodyEnabledAttr().Get() is False)
                break
            p = p.GetParent()
        else:
            idx = -1
        for key in chain:
            body_of[key] = idx
        return idx

    P, VB, TR, FC = [], [], [], []
    nv = 0
    it = Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
    for prim in it:
        kind = prim.GetTypeName()
        if kind not in ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Plane"):
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            stats["skipped_invisible"] += 1
            continue
        if img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            stats["skipped_purpose"] += 1
            continue
        fsub = None
        if kind == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            if pts is None or len(pts) == 0:
                stats["empty"] += 1
                continue
            pts = np.asarray(pts, float)
            tris, face = tri_fan(mesh.GetFaceVertexCountsAttr().Get() or [], mesh.GetFaceVertexIndicesAttr().Get() or [])
            if len(tris) == 0:
                stats["empty"] += 1
                continue
            fsub = face
            stats["meshes"] += 1
        else:
            got = basic_shape(kind, prim)
            if got is None:
                continue
            pts, tris = got
            stats["shapes"] += 1
        col = material_colour(prim)
        if col is None:
            dc = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
            if dc is not None and len(dc):
                col = tuple(float(c) for c in np.asarray(dc, float).reshape(-1, 3).mean(0))
            else:
                col = GREY
                stats["no_material_colour"] += 1
        fc = np.tile(np.asarray(col, float), (len(tris), 1))
        if kind == "Mesh":
            subs = UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim))
            if subs:
                nfaces = int(fsub.max()) + 1
                fcol = np.tile(np.asarray(col, float), (nfaces, 1))
                for sb in subs:
                    c2 = material_colour(sb.GetPrim())
                    ind = sb.GetIndicesAttr().Get()
                    if c2 is not None and ind is not None and len(ind):
                        ind = np.asarray(ind, np.int64)
                        fcol[ind[ind < nfaces]] = c2
                fc = fcol[fsub]
        m = np.array(xc.GetLocalToWorldTransform(prim), float)
        pw = pts @ m[:3, :3] + m[3, :3]
        b = body_index(prim)
        if b >= 0:
            tb, rb = pose0[b]
            pw = (pw - tb) @ rb.T
        P.append(pw.astype(np.float32))
        VB.append(np.full(len(pw), b, np.int32))
        TR.append((tris + nv).astype(np.int32))
        FC.append(np.clip(fc * 255.0, 0, 255).astype(np.uint8))
        nv += len(pw)

    def quat(rot):      # rows = body axes in the world (row-vector convention) -> x y z w of the column-convention rotation rot.T
        r = rot.T
        w = np.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
        if w > 1e-6:
            return [(r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w), w]
        i = int(np.argmax(np.diag(r)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(1e-12, 1 + r[i, i] - r[j, j] - r[k, k])) * 2
        q = [0.0, 0.0, 0.0, (r[k, j] - r[j, k]) / s]
        q[i], q[j], q[k] = s / 4, (r[j, i] + r[i, j]) / s, (r[k, i] + r[i, k]) / s
        return q
    p0 = np.array([list(t) + quat(r) for t, r in pose0], np.float32).reshape(-1, 7)
    at = {b: i for i, b in enumerate(bodies)}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if prim.IsA(UsdPhysics.FixedJoint):                      # one side empty = the world
            j = UsdPhysics.FixedJoint(prim)
            ends = [[str(t) for t in rel.GetTargets()] for rel in (j.GetBody0Rel(), j.GetBody1Rel())]
            on = [at[t[0]] for t in ends if t and t[0] in at]
            if len(on) == 1 and j.GetJointEnabledAttr().Get() is not False and any(not t or t[0] not in at for t in ends):
                fixed[on[0]] = True
    pts, vb, tr, fc = np.concatenate(P), np.concatenate(VB), np.concatenate(TR), np.concatenate(FC)
    np.savez(path, pts=pts, vbody=vb, tris=tr, fcol=fc, bodies=np.array(bodies), pose0=p0, fixed=np.array(fixed, np.uint8))
    stats.update(points=int(len(pts)), triangles=int(len(tr)), bodies=len(bodies), materials=len(mat_col),
                 static_triangles=int((vb[tr[:, 0]] < 0).sum()), wall_s=round(time.perf_counter() - t0, 1), path=str(path))
    return stats
