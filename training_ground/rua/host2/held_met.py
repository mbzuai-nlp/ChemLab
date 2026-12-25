"""(HOST2_HELD_MET=1, default 0; read by the simulator only; found by an earlier check): what a held thing met, where the line said "the left arm met something (largest force on: held X)".

Counted (run5 and run6 rounds 1 to 4): 1,407 motions ended with the force on the held thing.  1,294 name the other side ("X in the left hand met Y"), 113 do not: 52 pipettes and other tools of 118, 45
caps of 747 (44 at a recap, over their own bottle), 16 other things of 542.  The finder (rua/skills/_facts.py held_met) feels 6 mm round the outline of ONE box round the thing: round a pipette with its hook, or a cap that has
sprung back from the rim since the stop, there is nothing.
Now, only where that finder comes back empty: (1) every collision part of the thing by its own box, 3 mm against the push that is on it now (HOST2_HELD_ALONE's reading: the force from all but this robot); (2) no push any more, or
nothing there: what the call itself has written down of the pushes on it in its last 0.5 s (held_loss.Felt, HOST2_HELD_LOSS_BY=1).  Nothing found: the line as before.  The robot is never named here: its own force is not in the push.
A fact for one line; no judge, no motion."""
from __future__ import annotations

import math
import os

FELT_N, BY_M, LESS_M, LAST_S = 0.3, 0.003, 0.0005, 0.5


def on() -> bool:
    return os.environ.get("HOST2_HELD_MET", "0") == "1"


def boxes(inner, n) -> list:
    """[(middle, half sizes, axes as rows)] of every collision part of the body n in its own frame (kept: the parts do not move in it)."""
    import numpy as np

    kept = inner.__dict__.setdefault("_held_met_boxes", {})
    if n in kept:
        return kept[n]
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    from . import one_wall

    root = omni.usd.get_context().get_stage().GetPrimAtPath((getattr(inner.env.scene[n].cfg, "prim_path", "") or "").replace("env_.*", "env_0").replace(".*", "0"))
    G, out = UsdGeom.Tokens, []
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [G.default_, G.guide, G.proxy, G.render], False, True)
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
            continue
        if p.GetAttribute(one_wall.MARK).IsValid():                           # the whole shapes only the finger ends meet: a tip in a held vial's mouth does not touch it
            continue
        b = cache.ComputeRelativeBound(p, root)
        r, M = b.GetRange(), np.asarray(b.GetMatrix(), float)
        if r.IsEmpty():
            continue
        lo, hi = np.asarray(r.GetMin(), float), np.asarray(r.GetMax(), float)
        long = np.linalg.norm(M[:3, :3], axis=1)
        if not (long > 1e-9).all():
            continue
        out.append(((np.append(0.5 * (lo + hi), 1.0) @ M)[:3], 0.5 * (hi - lo) * long, M[:3, :3] / long[:, None]))
    kept[n] = out
    return out


def quat(A) -> tuple:
    """(x, y, z, w) of the rotation whose axes are the rows of A."""
    import numpy as np

    R = np.asarray(A, float).T
    if np.linalg.det(R) < 0:                                                   # a mirrored part: the box is the same one
        R = R * np.array([1.0, 1.0, -1.0])
    w = 0.5 * math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2]))
    if w > 1e-4:
        return ((R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    v = [0.0, 0.0, 0.0]
    v[i] = 0.5 * math.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k]))
    v[j], v[k] = (R[i, j] + R[j, i]) / (4 * v[i]), (R[i, k] + R[k, i]) / (4 * v[i])
    return v[0], v[1], v[2], (R[k, j] - R[j, k]) / (4 * v[i])


def _times(a, b) -> tuple:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz


def against(sess, n, f, overlap=None) -> list:
    """The scene's keys of what stands against the push f on n (world, N), the one that meets most of its parts first; without itself, its cap, and the robot."""
    from rua.host2.below_it import turned
    from rua.isaac import observe as OB

    inner, size = sess.inner, math.hypot(*f)
    if overlap is None:
        from omni.physx import get_physx_scene_query_interface

        overlap = get_physx_scene_query_interface().overlap_box
    own = [(getattr(inner.env.scene[m].cfg, "prim_path", "") or "").replace("env_.*", "env_0").replace(".*", "0").rstrip("/") for m in (n, f"{n}_cap") if m in inner.env.scene.keys()]
    p, q = inner.pose(n)
    p, q, met = [float(a) + float(b) for a, b in zip(p, OB.env_origin(inner))], tuple(float(c) for c in q), {}
    for mid, half, axes in boxes(inner, n):
        at = [float(a) + b - BY_M * float(c) / size for a, b, c in zip(p, turned(q, [float(c) for c in mid]), f)]
        got = set()
        overlap(tuple(max(float(c) - LESS_M, 5e-4) for c in half), tuple(at), _times(q, quat(axes)), lambda h: got.add(str(h.collision)) or True, False)
        for h in {k for k in got if "robot" not in k.lower() and not any(o and (k == o or k.startswith(o + "/")) for o in own)}:
            k = str((sess._key_of_path(h) if hasattr(sess, "_key_of_path") else None) or "/".join(h.split("/")[-3:]))
            met[k] = met.get(k, 0) + 1
    return sorted(met, key=lambda k: -met[k])


def of(sess, n, felt=None) -> dict:
    """{"contact_with": name} of what pushes on the held thing n, now or in the last LAST_S of the call; {}: not found."""
    if not on():
        return {}
    try:
        f = [float(c) for c in sess.ad.pushed_by_else(sess.bs, n)]
        if math.hypot(*f) >= FELT_N and (k := against(sess, n, f)):
            return {"contact_with": k[0]}
    except Exception as exc:  # noqa: BLE001 - a fact for one line, never the end of a motion
        print(f"[rua] held_met: not asked: {exc!r}"[:300], flush=True)
    rows = [r for r in (getattr(felt, "rows", None) or {}).get(n, []) if r[0] >= float(sess.sim_s) - LAST_S - 1e-9 and r[2]]
    return {"contact_with": max(rows, key=lambda r: r[1])[2][0]} if rows else {}
