"""The round side of a thin tube (HOST2_ROUND_SIDE; 0, the default: as the build has it).  An NMR tube is a round rod of 5 mm; its collision model in the build is a prism of eight flat
strips, 1.9 mm wide, each a body of its own: two digits that do not press exactly against each other push it from strip to strip, 2 to 7 mm at a time, until it is out of the hand.
1: a rod of the tube's own radius from its foot to 22 mm under its rim (a pipette's end goes at most 20 mm down into it), above that a ring of 24 strips; 2: the ring alone, all the way.
The strips it stands for are switched off, those of the last 8 mm under the rim stay.  Same items as round_ends (inventory field), same material; mass, size, place and looks stay."""
from __future__ import annotations

import math
import os
from fnmatch import fnmatchcase

ENV = "HOST2_ROUND_SIDE"
NAMES = ("round_side", "round_ring")
STRIPS = 24
OPEN_M = 0.022              # this much of the tube under its rim stays hollow


def mode() -> int:
    v = os.environ.get(ENV, "0")
    return int(v) if v in ("1", "2") else 0


def strip(i: int, n: int, r_in: float, r_out: float, lo: float, hi: float) -> list:
    """The eight corners of strip i of n of a ring: its outer corners on the circle r_out, its inner ones on r_in."""
    a = [2 * math.pi * (i + d) / n for d in (0, 1)]
    return [(r * math.cos(t), r * math.sin(t), z) for z in (lo, hi) for r in (r_in, r_out) for t in a]


FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def tall(spans, height: float) -> list:
    """Of the pieces [(name, z lowest, z highest)]: the strips of its side (longer than half the tube)."""
    return [n for n, lo, hi in spans if hi - lo > 0.5 * height]


def install(inner, inv, stage=None) -> dict:
    want, m = (inv or {}).get("round_ends") or [], mode()
    if not want or not m:
        return {}
    import numpy as np
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    from .light_caps import _index, _torch

    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    out, names = {}, getattr(inner.scene, "containers", None) or {}
    for cid in sorted((inv.get("items") or {}).keys() | (inv.get("add") or {}).keys()):
        n = names.get(cid, cid)
        if not any(fnmatchcase(cid, w) for w in want) or n not in inner.env.scene.keys():
            continue
        spec = X.asset_spec(inner.scene.assets[n])
        r, base = float(spec["radius_m"]), -float(spec.get("base_offset_m") or 0.0)
        a = inner.env.scene[n]
        view = a.root_view if hasattr(a, "root_view") else a.root_physx_view
        root = stage.GetPrimAtPath(list(view.prim_paths)[0])
        inv_w = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).GetInverse()
        spans, prims, inside = [], {}, {}
        for p in Usd.PrimRange(root):
            if p.GetName().startswith(NAMES) or not p.HasAPI(UsdPhysics.CollisionAPI) or not p.IsA(UsdGeom.Mesh):
                continue
            e = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr()
            pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(pts) and not (e and e.Get() is False):
                q = np.c_[pts, np.ones(len(pts))] @ np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) * inv_w)
                k = str(p.GetPath())
                spans.append((k, float(q[:, 2].min()), float(q[:, 2].max())))
                prims[k], inside[k] = p, float(np.hypot(q[:, 0], q[:, 1]).min())
        if not spans:
            continue
        top = max(s[2] for s in spans)
        sides = tall(spans, top - base)
        if len(sides) < 4:
            out[cid] = "its side is not made of strips"
            continue
        lo, hi, r_in = min(s[1] for s in spans if s[0] in sides), max(s[2] for s in spans if s[0] in sides), min(inside[k] for k in sides)
        m0, i0 = _torch(view.get_masses())[0], _torch(view.get_inertias())[0]
        wall = prims[sides[0]]
        mat, _rel = UsdShade.MaterialBindingAPI(wall).ComputeBoundMaterial("physics")

        def as_wall(q):
            UsdPhysics.CollisionAPI.Apply(q)
            if wall.HasAPI(PhysxSchema.PhysxCollisionAPI):
                old, new = PhysxSchema.PhysxCollisionAPI(wall), PhysxSchema.PhysxCollisionAPI.Apply(q)
                for g, c in ((old.GetContactOffsetAttr, new.CreateContactOffsetAttr), (old.GetRestOffsetAttr, new.CreateRestOffsetAttr)):
                    if g() and g().HasAuthoredValue():
                        c().Set(g().Get())
            if mat:
                UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
            UsdGeom.Imageable(q).MakeInvisible()

        cut = lo
        if m == 1:
            cut = top - OPEN_M
            rod = UsdGeom.Capsule.Define(stage, root.GetPath().AppendChild(NAMES[0]))
            rod.CreateRadiusAttr(r)
            rod.CreateHeightAttr(cut - base - 2 * r)
            rod.CreateAxisAttr("Z")
            rod.CreateExtentAttr([Gf.Vec3f(-r, -r, -0.5 * (cut - base)), Gf.Vec3f(r, r, 0.5 * (cut - base))])
            if not rod.GetOrderedXformOps():
                rod.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.5 * (base + cut)))
            as_wall(rod.GetPrim())
            cut -= r
        for i in range(STRIPS):
            w = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(f"{NAMES[1]}_{i:02d}"))
            w.CreatePointsAttr([Gf.Vec3f(*p) for p in strip(i, STRIPS, r_in, r, cut, hi)])
            w.CreateFaceVertexCountsAttr([4] * 6)
            w.CreateFaceVertexIndicesAttr([j for f in FACES for j in f])
            as_wall(w.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(w.GetPrim()).CreateApproximationAttr().Set("convexHull")
        for k in sides:
            UsdPhysics.CollisionAPI(prims[k]).CreateCollisionEnabledAttr().Set(False)
        out[cid] = {"radius_mm": round(1e3 * r, 2), "strips_off": len(sides), "rod_to_mm": round(1e3 * (cut - base), 1) if m == 1 else 0, "ring_to_mm": round(1e3 * (hi - base), 1), "mass_g": round(1e3 * float(m0.flatten()[0]), 3)}
        out[cid]["_"] = (view, m0, i0)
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
