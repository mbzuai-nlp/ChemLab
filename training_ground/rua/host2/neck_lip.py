"""the lip of a screw vial's neck.  Setting HOST2_NECK_LIP: kinds, comma-separated; default 0 = the assets as shipped.

What was wrong.  The collision body of the 2 mL vial's neck is one straight ring of 12 planks up to its very top, as wide there as over the thread (corner 4.616 mm).  A cap let down onto it has
only the cap's own room (0.2 mm, cap_fit.py) for all errors of the hand; the hand's place is told to it to the millimetre.  A real screw finish is narrower above the thread: over the first turn
of the thread stands the plain lip, from the top to S below it (S = 0.56 to 1.32 mm for the 400 finishes, eBottles 'Guide for Fitting Closures on Bottles', S.P.I. table), at the finish's 'E'
diameter (thread depth (T - E) / 2 = 1.07 mm there), and its edge is fire-polished round.  The cap finds the mouth on that lip.

What this does.  At spawn, before the physics starts, the two OUTER top corners of each neck plank go `in_m` inward; `down_m` below the top the plank is as before.  Four more points a plank, so each piece stays
one convex body.  The mouth's inside, the thread, the seat, what is drawn, mass and inertia stay.  The numbers are smaller than the cited ones of the 400 finishes (the 9 mm short thread is in no GPI table)."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_NECK_LIP"
LIPS = {"agilent_vial_2ml_screw": {"z_m": (0.0250, 0.0305), "sides": 12, "in_m": 0.0005, "down_m": 0.0008, "source": "ESTIMATED: under the cited S and thread depth of the 400 finishes (no table has the 9 mm short thread)"}}
DONE: dict = {}


def kinds() -> tuple:
    return tuple(k for k in (s.strip() for s in os.environ.get(ENV, "0").split(",")) if k in LIPS)


def on() -> bool:
    return bool(kinds())


def kind_of(usd_path) -> str | None:
    """The kind whose BODY file this is (.../chemsim_labware/<kind>/body.usda), if the setting names it."""
    p = str(usd_path or "").replace("\\", "/")
    if not p.endswith("/body.usda"):
        return None
    k = p.rsplit("/", 2)[-2]
    return k if k in kinds() else None


def bevel(pts, in_m, down_m):
    """pts: the 8 corners of one upright plank in the vessel's frame (z up the axis).  -> 12 points: the outer top edge goes in_m inward, down_m lower the plank is as it was.  Pure."""
    P = np.asarray(pts, float)
    r = np.hypot(P[:, 0], P[:, 1])
    top = P[:, 2] > P[:, 2].mean()
    outer = r > r.mean()
    if len(P) != 8 or top.sum() != 4 or outer.sum() != 4 or (top & outer).sum() != 2:
        raise ValueError("neck lip: not an upright plank off the axis")
    m = P.mean(0)
    n = np.array([m[0], m[1], 0.0]) / math.hypot(m[0], m[1])
    keep = P[~(top & outer)]
    edge = P[top & outer]
    return np.vstack([keep, edge - n * in_m, edge - np.array([0.0, 0.0, down_m])])


def repair(stage, root, kind) -> dict:
    from pxr import Gf, Usd, UsdGeom, Vt
    from scipy.spatial import ConvexHull

    row, n = LIPS[kind], 0
    top = stage.GetPrimAtPath(root)
    inv = np.linalg.inv(np.array(UsdGeom.Xformable(top).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
    lo, hi = row["z_m"]
    for p in Usd.PrimRange(top):
        if not p.IsA(UsdGeom.Mesh) or "PhysicsCollisionAPI" not in p.GetAppliedSchemas():
            continue
        g = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if g is None or len(g) != 8:
            continue
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ inv
        P = (np.c_[np.array(g, float), np.ones(8)] @ M)[:, :3]
        if abs(P[:, 2].min() - lo) > 2e-4 or abs(P[:, 2].max() - hi) > 2e-4:
            continue
        Q = bevel(P, row["in_m"], row["down_m"])
        L = (np.c_[Q, np.ones(len(Q))] @ np.linalg.inv(M))[:, :3]
        h = ConvexHull(L * 1e3)
        c, F = (L * 1e3).mean(0), []
        for s, e in zip(h.simplices, h.equations):
            a, b, d = L[s] * 1e3
            F += [int(v) for v in (s if np.dot(np.cross(b - a, d - a), e[:3]) > 0 else s[::-1])]
        mesh = UsdGeom.Mesh(p)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in q]) for q in L]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * (len(F) // 3)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(F))
        if p.GetAttribute("extent").HasAuthoredValue():
            p.GetAttribute("extent").Set(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in L.min(0)]), Gf.Vec3f(*[float(v) for v in L.max(0)])]))
        n += 1
    if n != row["sides"]:
        raise RuntimeError(f"neck lip: {kind} at {root}: {n} neck planks, {row['sides']} expected")
    return {"kind": kind, "planks": n, "in_mm": 1e3 * row["in_m"], "down_mm": 1e3 * row["down_m"]}


class RepairPart:
    """host2's entry in the build's part list (as cap_fit.RepairPart): before the parts that write a collider's final offsets and materials."""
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
            if not top.IsValid() or top.GetAttribute("host2:neck_lip").IsValid():
                continue
            if top.IsInstance():
                top.SetInstanceable(False)
            body = top if top.HasAPI(UsdPhysics.RigidBodyAPI) else next((c for c in top.GetChildren() if c.HasAPI(UsdPhysics.RigidBodyAPI)), top)
            DONE[str(root)] = repair(stage, str(body.GetPath()), k)
            top.CreateAttribute("host2:neck_lip", Sdf.ValueTypeNames.String, True).Set(k)
            print(f"[host2] neck lip: {root}: {DONE[str(root)]}", flush=True)
