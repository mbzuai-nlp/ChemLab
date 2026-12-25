"""The round end of a tube.  An NMR tube ends in a half ball; its collision model in the build is cut off flat, a disc of 2.0 mm radius for a tube of 2.5 mm.  Its rack's holes
are 6 mm wide: with the flat end the tube has to come down within 1 mm of the middle or stands on the plate, a round one finds the hole from 2.5 mm off, as in a lab.
Inventory field round_ends ["nmr_tube_*"] (items of the task; absent: nothing is changed): the pieces of those items' collision model that lie within one radius of the
foot are switched off and a ball of the tube's own radius takes their place, with the material of the wall above it.  Size, mass, place and looks stay.
HOST2_ROUND_ENDS=0: as the build has them."""
from __future__ import annotations

import os
from fnmatch import fnmatchcase

NAME = "round_end"


def end_pieces(spans, base: float, radius: float) -> list:
    """Of the pieces [(name, z lowest, z highest)] of a tube standing with its foot at `base`: those of its end, [] when what is left would not reach the ball."""
    end = [n for n, _lo, hi in spans if hi <= base + 1.1 * radius]
    rest = [lo for n, lo, _hi in spans if n not in end]
    return end if end and rest and min(rest) <= base + 1.1 * radius else []


def install(inner, inv, stage=None) -> dict:
    want = (inv or {}).get("round_ends") or []
    if not want or os.environ.get("HOST2_ROUND_ENDS", "1") == "0":
        return {}
    import numpy as np
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    from .light_caps import _index, _torch

    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    out, names = {}, getattr(inner.scene, "containers", None) or {}
    for cid in (inv.get("items") or {}).keys() | (inv.get("add") or {}).keys():
        n = names.get(cid, cid)
        if not any(fnmatchcase(cid, w) for w in want) or n not in inner.env.scene.keys():
            continue
        spec = X.asset_spec(inner.scene.assets[n])
        r, base = float(spec["radius_m"]), -float(spec.get("base_offset_m") or 0.0)
        a = inner.env.scene[n]
        view = a.root_view if hasattr(a, "root_view") else a.root_physx_view
        root = stage.GetPrimAtPath(list(view.prim_paths)[0])
        inv_w = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0).GetInverse()
        spans, prims, wall = [], {}, None
        for p in Usd.PrimRange(root):
            if p.GetName() == NAME or not p.HasAPI(UsdPhysics.CollisionAPI) or not p.IsA(UsdGeom.Mesh):
                continue
            pts = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(pts):
                z = (np.c_[pts, np.ones(len(pts))] @ np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0) * inv_w))[:, 2]
                k = str(p.GetPath())
                spans.append((k, float(z.min()), float(z.max())))
                prims[k] = p
        end = end_pieces(spans, base, r)
        if not end:
            out[cid] = "its collision model is not one with an end of its own"
            continue
        m0, i0 = _torch(view.get_masses())[0], _torch(view.get_inertias())[0]
        wall = prims[max((s for s in spans if s[0] not in end), key=lambda s: s[2] - s[1])[0]]
        ball = UsdGeom.Sphere.Define(stage, root.GetPath().AppendChild(NAME))
        ball.CreateRadiusAttr(r)
        ball.CreateExtentAttr([Gf.Vec3f(-r), Gf.Vec3f(r)])
        if not ball.GetOrderedXformOps():
            ball.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, base + r))
        q = ball.GetPrim()
        UsdPhysics.CollisionAPI.Apply(q)
        if wall.HasAPI(PhysxSchema.PhysxCollisionAPI):
            old, new = PhysxSchema.PhysxCollisionAPI(wall), PhysxSchema.PhysxCollisionAPI.Apply(q)
            for g, c in ((old.GetContactOffsetAttr, new.CreateContactOffsetAttr), (old.GetRestOffsetAttr, new.CreateRestOffsetAttr)):
                if g() and g().HasAuthoredValue():
                    c().Set(g().Get())
        mat, _rel = UsdShade.MaterialBindingAPI(wall).ComputeBoundMaterial("physics")
        if mat:
            UsdShade.MaterialBindingAPI.Apply(q).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        UsdGeom.Imageable(q).MakeInvisible()
        for k in end:
            UsdPhysics.CollisionAPI(prims[k]).CreateCollisionEnabledAttr().Set(False)
        out[cid] = {"radius_mm": round(1e3 * r, 2), "pieces_off": len(end), "mass_g": round(1e3 * float(m0.flatten()[0]), 3)}
        out[cid]["_"] = (view, m0, i0)
    try:
        inner.env.sim.forward() if hasattr(inner.env.sim, "forward") else None
    except Exception:  # noqa: BLE001
        pass
    for cid, d in out.items():                               # the solver keeps the mass it had
        if not isinstance(d, dict):
            continue
        view, m0, i0 = d.pop("_")
        m1, back_m = _torch(view.get_masses())
        i1, back_i = _torch(view.get_inertias())
        if abs(float(m1.flatten()[0]) - float(m0.flatten()[0])) > 1e-6:
            d["mass_put_back_from_g"] = round(1e3 * float(m1.flatten()[0]), 3)
            view.set_masses(back_m(m0), _index(view.get_masses(), m0.shape[0]))
            view.set_inertias(back_i(i0), _index(view.get_masses(), m0.shape[0]))
    return out
