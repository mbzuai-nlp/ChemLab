"""The bore of a thin tube (HOST2_TUBE_BORE=1; 0, the default: as the build has it).  A 5 mm NMR tube is drawn with a bore of 2.1 mm radius and a wall of 0.4 mm.  Its collision model
is eight boxes 1.04 to 1.26 mm thick: their inner faces stand 1.16 mm from the axis at the rim and 1.0 mm below it.  The pipette's tip is 0.88 mm at its end and 1.17 mm from 6 mm up: it has 0.28 mm of
play at the rim and cannot go in deeper than 6 mm, while the release place the lab reads and the text names is 2 mm above to 20 mm below the rim, its middle 9 mm down.  By hand: the tip 0.2 to 0.6 mm
off the axis (measured) met the rim with 14 N at 0.0 mm, the pipette turned in the pinch, the load was spilled or the pipette fell (k 200, 228).
1: in the last 22 mm under the rim (a tip goes at most 20 mm down; round_sides.OPEN_M) each wall is as thick as the asset is drawn at its rim; below that, and everywhere on its outside, the tube is as it
was: cap, rack, clamp and fingers meet the same faces.  Items of the inventory field round_ends (absent: nothing), the material of the wall, the mass as it was.  Not with HOST2_ROUND_SIDE (its own walls).
The new pieces are box shapes, not meshes: the first try made them as convex meshes like the build's, and the solver's hull maker, which joins faces closer than 0.7 mm, turned the 0.4 mm walls
into slanted wedges (rays met them 0.3 mm inside their inner face and 4 mm under the rim).
2: also the cuvettes of INSIDE, over their whole height; 3: and the reflux tube.  Their collision walls are 4 mm thick whatever the glass is: a cuvette of 10 x 9.5 mm leaves 4.5 x 4.5, the
reflux tube of 20 mm leaves 16.0.  The 10 mL pipette's tip is 3.8 mm thick over its first 8.7 mm, 5.0 from there on, 15.8 at 88 mm up, 17.0 from 96 mm up: let go 9 to 10 mm under a cuvette's rim, as the text says, it lifted the cuvette
out (by hand 2 of 2); through the reflux tube, which stands in the flask's mouth and ends 88 mm over it, it does not go at all (acetanilide 121, 123: 0 of 9)."""
from __future__ import annotations

import os
from fnmatch import fnmatchcase

ENV, NAME, OPEN_M = "HOST2_TUBE_BORE", "box_tube_bore", 0.022    # NAME of the new pieces: "box..": host2/manual.py takes such a part's name off the thing's in every text ("cuvette_qs_2", not "cuvette_qs_2/tube_bore_03")
# Half the free width inside (m).  x, y: of a square cell, along its own x (the light path) and y.  r: of a round tube, (from height, to height, radius).
INSIDE = {
    # maker's: outside 12.5 x 12.5 x 45, inner width 9.5, light path 10 mm (Hellma catalogue, art. 100-10-40)
    "labware.hellma_100_10_40_quartz_cuvette": {"x": 0.005, "y": 0.00475},
    # maker's: outside 12.5 x 12.5 x 45, light path 10 mm (BRAND 759005); the width across it is not published: 10.5 as the asset is drawn
    "labware.brand_ps_macro_cuvette_759005": {"x": 0.005, "y": 0.00525},
    # maker's: a B24/29 tube for a 24 mm ring (Radleys RR99918/1), ISO 383 joint; the wall is not published: 2.0 mm as the asset is drawn, so 20 mm
    # inside.  Only the tube over the joint: the joint's own tapered pieces (16.0 free, 17.5 drawn) carry it in the flask's neck and stay; a tip is 4 to 7 mm thick down there
    "labware.radleys_rr99918_1_reflux_tube": {"r": ((0.029, 0.117, 0.0100),)},
}


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2", "3")


def shapes() -> dict:
    v = os.environ.get(ENV, "0")
    return {k: d for k, d in INSIDE.items() if v == "3" or v == "2" and "r" not in d}


def wide(spans, shape) -> list:
    """As pieces(), for a thing of INSIDE: each wall piece whose inner face stands closer to the axis than the glass does gets it where the glass has it, over its whole height."""
    out = []
    for k, b in spans:
        if b is None:
            continue
        n, lo, hi, a, e = b[0], b[2], b[3], b[5], b[6]
        if "r" in shape:
            to = next((r for z0, z1, r in shape["r"] if z0 - 1e-4 <= a and e <= z1 + 1e-4), None)
        else:
            to = shape["x"] if abs(n[0]) > 0.999 else shape["y"] if abs(n[1]) > 0.999 else None
        if to is not None and lo + 1e-5 < to < hi - 5e-4:
            out.append((k, [part(b, to)]))
    return out


def box(q):
    """The 8 corners of a wall piece (the tube's frame) as (unit direction from the axis to its middle, along the wall, inner and outer distance, half width, z lowest, z highest); None: not such a box."""
    import numpy as np

    q = np.asarray(q, float)
    c = q[:, :2].mean(0)
    if len(q) != 8 or np.linalg.norm(c) < 1e-5:
        return None
    n = c / np.linalg.norm(c)
    t = np.array([-n[1], n[0]])
    d, w = q[:, :2] @ n, q[:, :2] @ t
    lo, hi = float(d.min()), float(d.max())
    flat = all(min(abs(x - lo), abs(x - hi)) < 2e-5 for x in d) and np.ptp(np.abs(w)) < 2e-5
    return (n, t, lo, hi, float(np.abs(w).max()), float(q[:, 2].min()), float(q[:, 2].max())) if flat else None


def part(b, inner=None, z0=None, z1=None) -> dict:
    """That piece with its inner face at `inner`, from z0 to z1 (None: as it is), as a box: {centre, yaw (deg, its thin side along x), size}, metres."""
    import math

    n, _t, lo, hi, w, a, e = b
    lo, a, e = lo if inner is None else inner, a if z0 is None else z0, e if z1 is None else z1
    d = 0.5 * (lo + hi)
    return {"centre": (float(d * n[0]), float(d * n[1]), 0.5 * (a + e)), "yaw": math.degrees(math.atan2(n[1], n[0])), "size": (hi - lo, 2.0 * w, e - a)}


def pieces(spans, top, wall) -> list:
    """spans: [(name, box)] of a tube whose rim is at `top`.  [(name, [part()s that take its place])] of those that reach into the last OPEN_M and are thicker than `wall`."""
    out, cut = [], top - OPEN_M
    for k, b in spans:
        if b is None or b[6] <= cut or b[3] - b[2] <= wall + 1e-5:
            continue
        up = part(b, b[3] - wall, max(cut, b[5]))
        out.append((k, [up] if b[5] >= cut else [part(b, z1=cut), up]))
    return out


def drawn_wall(root, inv_w, top):
    """The thickness of the wall at the rim as the asset is drawn (its meshes that are no collision shapes); None: not drawn as a ring."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    r = []
    for p in Usd.PrimRange(root):
        if p.IsA(UsdGeom.Mesh) and not p.HasAPI(UsdPhysics.CollisionAPI):
            pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(pts):
                q = np.c_[pts, np.ones(len(pts))] @ np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) * inv_w)
                r += list(np.hypot(q[:, 0], q[:, 1])[np.abs(q[:, 2] - top) < 2e-4])
    return max(r) - min(r) if r and min(r) > 1e-4 and max(r) - min(r) > 1e-5 else None


def install(inner, inv, stage=None) -> dict:
    from . import round_sides as RS

    want, known = (inv or {}).get("round_ends") or [], shapes()
    if not (want or known) or not on() or RS.mode():
        return {}
    import numpy as np
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    from .light_caps import _index, _torch

    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    out, names = {}, getattr(inner.scene, "containers", None) or {}
    for cid in sorted((inv.get("items") or {}).keys() | (inv.get("add") or {}).keys()):
        n = names.get(cid, cid)
        shape = known.get(((inv.get("items") or {}).get(cid) or (inv.get("add") or {}).get(cid) or {}).get("type"))
        if not (shape or any(fnmatchcase(cid, w) for w in want)) or n not in inner.env.scene.keys():
            continue
        a = inner.env.scene[n]
        view = a.root_view if hasattr(a, "root_view") else a.root_physx_view
        root = stage.GetPrimAtPath(list(view.prim_paths)[0])
        inv_w = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).GetInverse()
        spans, prims = [], {}
        for p in Usd.PrimRange(root):
            if p.GetName().startswith(NAME) or not p.HasAPI(UsdPhysics.CollisionAPI) or not p.IsA(UsdGeom.Mesh):
                continue
            e = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr()
            pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(pts) and not (e and e.Get() is False):
                q = (np.c_[pts, np.ones(len(pts))] @ np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) * inv_w))[:, :3]
                k = str(p.GetPath())
                spans.append((k, q))
                prims[k] = p
        if not spans:
            continue
        top = max(float(q[:, 2].max()) for _k, q in spans)
        boxes = [(k, box(q)) for k, q in spans]
        wall = None if shape else drawn_wall(root, inv_w, top)
        new = wide(boxes, shape) if shape else pieces(boxes, top, wall) if wall else []
        if not new:
            out[cid] = "its wall is as thick as it is drawn, or not made of such pieces"
            continue
        m0, i0 = _torch(view.get_masses())[0], _torch(view.get_inertias())[0]
        i = 0
        for k, sets in new:
            old = prims[k]
            mat, _rel = UsdShade.MaterialBindingAPI(old).ComputeBoundMaterial("physics")
            for g in sets:
                w = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(f"{NAME}_{i:02d}"))
                i += 1
                w.CreateSizeAttr(1.0)
                w.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
                if not w.GetOrderedXformOps():
                    w.AddTranslateOp().Set(Gf.Vec3d(*g["centre"]))
                    w.AddRotateZOp().Set(g["yaw"])
                    w.AddScaleOp().Set(Gf.Vec3f(*g["size"]))
                q = w.GetPrim()
                UsdPhysics.CollisionAPI.Apply(q)
                if old.HasAPI(PhysxSchema.PhysxCollisionAPI):
                    was, now = PhysxSchema.PhysxCollisionAPI(old), PhysxSchema.PhysxCollisionAPI.Apply(q)
                    for r, c in ((was.GetContactOffsetAttr, now.CreateContactOffsetAttr), (was.GetRestOffsetAttr, now.CreateRestOffsetAttr)):
                        if r() and r().HasAuthoredValue():
                            c().Set(r().Get())
                if mat:
                    UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
                UsdGeom.Imageable(q).MakeInvisible()
            UsdPhysics.CollisionAPI(old).CreateCollisionEnabledAttr().Set(False)
        was = [box(q) for k, q in spans if k in dict(new)]
        now = [b[3] - g["size"][0] for (_k, sets), b in zip(new, was) for g in sets[-1:]]
        out[cid] = {"wall_mm": round(1e3 * (wall or min(g["size"][0] for _k, sets in new for g in sets)), 2), "free_radius_mm": [round(1e3 * min(b[2] for b in was), 2), round(1e3 * min(now), 2)], "pieces": [len(new), i], "mass_g": round(1e3 * float(m0.flatten()[0]), 3),
                    "_": (view, m0, i0)}
    try:
        inner.env.sim.forward() if hasattr(inner.env.sim, "forward") else None
    except Exception:  # noqa: BLE001
        pass
    for d in out.values():                               # the solver keeps the mass it had
        if not isinstance(d, dict):
            continue
        view, m0, i0 = d.pop("_")
        m1, back_m = _torch(view.get_masses())
        i1, back_i = _torch(view.get_inertias())
        if abs(float(m1.flatten()[0]) - float(m0.flatten()[0])) > 1e-6 or float((i1 - i0).abs().max()) > 1e-3 * float(i0.abs().max()):
            d["mass_put_back_from_g"] = round(1e3 * float(m1.flatten()[0]), 3)
            view.set_masses(back_m(m0), _index(view.get_masses(), m0.shape[0]))
            view.set_inertias(back_i(i0), _index(view.get_masses(), m0.shape[0]))
    return out
