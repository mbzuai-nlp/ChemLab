"""pick: reads whether the named item is in the gripper (the scene's where()), how far it moved and, when it is not held,
what stands between the hand and it.  Of an open vessel nothing may have run out in the step (rua/skills/_spill.py).

check(inner, ctx) -> the read-out {success, code, progress, ...} (rua.skills.check; collateral is added by
rua.isaac.checks.check).  Moved verbatim from rua/isaac/checks.py on 12-17."""
from __future__ import annotations

import math

from rua.isaac.checks import STORAGE_CLOSED_FRAC, scene_name, storage_parts, sync_part
from rua.skills._in_hand import where_now
from rua.skills._spill import spill


def check_pick(inner, ctx: dict) -> dict:
    cid = ctx["container"]
    n = scene_name(inner, cid)
    loc, text, nums = where_now(inner, n, ctx)
    held = loc == {"robot": "gripper"}
    p, _q = inner.pose(n)
    p = [float(c) for c in p]
    start = ctx.get("pre_pos") or {}
    moved = math.dist(p, start.get(n, p)) if start.get(n) else 0.0
    tcp_w = ctx.get("tcp_world")
    near = tcp_w is not None and math.dist(p[:2], tcp_w[:2]) < 0.06
    sp = spill(inner, n, ctx) if held else None
    runs = bool(sp and sp["spills"])
    if held:
        prog = 0.66 if runs else 1.0
    elif near and ctx.get("closed_cmd") and float(inner._finger_width()) > 0.002:
        prog = 0.66
    elif moved > 0.002 or ctx.get("touched"):
        prog = 0.33
    else:
        prog = 0.0
    ro = {"success": held and not runs, "code": "SPILLS" if runs else "OK" if held else "PICK_FAILED", "progress": prog, "container": cid, "where": loc,
          "where_text": text, "moved_mm": round(moved * 1e3, 1), **({"spill": sp} if sp else {})}
    if not held and sync_part() is not None:
        try:                                   # SYNC: what physically stands between the hand and the item (a shut cabinet leaf ...)
            w = in_the_way(inner, n, p, tcp_w)
            if w:
                ro["in_the_way"] = w
        except Exception:  # noqa: BLE001
            pass
    return ro


def in_the_way(inner, n, p, tcp_w) -> dict | None:
    """SYNC: the first collider on the straight line from the hand (TCP, world) to body n's centre that is neither the body, nor the robot
    (PhysX raycast), plus the shut storage leaves of that articulation.  {path, dist_m, of_m, articulation, shut_parts} or None."""
    if tcp_w is None:
        return None
    try:
        from omni.physx import get_physx_scene_query_interface

        sq = get_physx_scene_query_interface()
        o = inner.env.scene[n]
        own = (getattr(o.cfg, "prim_path", "") or "").replace("env_.*", "env_0").replace(".*", "0")
        o0 = [float(c) for c in inner.env.scene.env_origins[inner.env_index]]
    except Exception:  # noqa: BLE001
        return None
    a = [float(tcp_w[k]) + o0[k] for k in range(3)]       # tcp_world is in the frame of pose() (check_pick compares the two)
    b = [float(p[k]) + o0[k] for k in range(3)]
    d = math.dist(a, b)
    if d < 1e-3:
        return None
    u = [(b[k] - a[k]) / d for k in range(3)]
    hits = []

    def cb(h):
        try:
            hits.append((float(h.distance), str(h.collision)))
        except Exception:  # noqa: BLE001
            pass
        return True

    sq.raycast_all(tuple(a), tuple(u), float(d), cb)
    hits = sorted(h for h in hits if not (own and h[1].startswith(own)) and "/robot" not in h[1].lower())
    if not hits:
        return None
    dist, path = hits[0]
    art = None
    try:
        for k in (getattr(inner.env.scene, "articulations", {}) or {}):
            if f"_{k}/" in path or path.endswith(f"_{k}") or f"/{k}/" in path:
                art = k
                break
    except Exception:  # noqa: BLE001
        art = None
    shut = []
    if art is not None:
        for j, e in (storage_parts(inner, None).get(art) or {}).items():
            rg = e.get("range") or [None, None]
            if rg[0] is not None and rg[1] > rg[0] and (e["value"] - rg[0]) / (rg[1] - rg[0]) <= STORAGE_CLOSED_FRAC:
                shut.append(j)
    return {"path": path, "dist_m": round(dist, 3), "of_m": round(d, 3), "articulation": art, "shut_parts": shut}


def check(inner, ctx: dict):
    return check_pick(inner, ctx)
