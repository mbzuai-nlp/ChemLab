"""12-13 (wave 2, round 1213_1814): the free space around an item or a place, measured in the live scene.

The wave-2 sessions were given an item's pose and the joints of an instrument's doors, but nothing about what stands over or beside
the item: a beaker on a balance pan under the draft shield (16 picks tried from above, the hand stopped 102-125 mm over the base), a
bottle under a desiccator's shelf (3 uncaps from above), a watch glass in a freezer drawer that had slid back under the drawer above
(the text said 'open').  This module states what the scene's own colliders are: rays (PhysX scene queries) from the item upward and
level outward, the first collider that is not the item itself nor the robot, by distance and body name.  Facts only: no advice on
how to approach.  Nothing here is place-specific: the same rays for every item and every place."""
from __future__ import annotations

import math

import numpy as np

UP_REACH_M = 0.60          # rays upward look this far
SIDE_REACH_M = 0.40        # level rays look this far
RING_M = 0.06              # the upward rays beside the axis start on a circle of this radius (or the item's own radius + 10 mm)
START_GAP_M = 0.002        # rays start this far outside the item's surface
DIRS = (("+x", 0.0), ("+x+y", 45.0), ("+y", 90.0), ("-x+y", 135.0), ("-x", 180.0), ("-x-y", 225.0), ("-y", 270.0), ("+x-y", 315.0))


GENERIC = ("geometry", "collisions", "collision", "visuals", "mesh", "meshes", "looks")
KEY_PREFIXES = ("StaticCarcass_Articulations_Storage_", "Articulations_Equipment_", "Articulations_Storage_", "Articulations_",
                "RigidObjects_Labware_", "RigidObjects_", "StaticCarcass_")


def body_label(path: str, collider: str = "") -> str:
    """'/World/envs/env_0/<Key>/<...>/<link>/...' -> '<name>/<link>': the scene key without its kind prefix (the name the other
    facts use) and the first component under it that names a part (the collider's path is used when it is longer than the body's)."""
    best = max((str(path or ""), str(collider or "")), key=len)
    parts = [p for p in best.split("/") if p]
    i = next((k for k, p in enumerate(parts) if p.startswith("env_")), -1)
    tail = parts[i + 1:] if i >= 0 else parts[-2:]
    if not tail:
        return str(path or "?")
    key = tail[0]
    for pre in KEY_PREFIXES:
        if key.startswith(pre):
            key = key[len(pre):]
            break
    sub = next((c for c in tail[1:] if c.lower() not in GENERIC), None)
    return key if sub is None else f"{key}/{sub}"


def first_other(hits, skip_prefixes) -> tuple | None:
    """The nearest hit (distance, body label) whose rigid body is not under any of skip_prefixes; hits = [(distance, body, collider)]."""
    for d, body, coll in sorted(hits):
        path = body or coll
        if any(path.startswith(p) or str(coll).startswith(p) for p in skip_prefixes if p):
            continue
        return float(d), body_label(path, coll)
    return None


def ring(center, radius, z=None):
    """8 points on a level circle about center (world), in the order of DIRS for a frame whose x axis has world yaw 0."""
    c = np.asarray(center, dtype=float)
    out = []
    for _, deg in DIRS:
        a = math.radians(deg)
        out.append(np.array([c[0] + radius * math.cos(a), c[1] + radius * math.sin(a), c[2] if z is None else z]))
    return out


def summarize(what: str, up_c, up_ring, side, grasp_h_mm: float, ring_mm: float, own: str | None = None) -> list:
    """Text of one measurement.  up_c: (mm, body) | None (free); up_ring / side: [(dir name, (mm, body) | None)]."""
    def one(r, reach):
        return f"free for {reach * 1e3:.0f} mm" if r is None else f"{r[0]:.0f} mm to {r[1]}"

    L = [f"Free space around {what} now, measured by rays against the scene's colliders (the robot and {own or what + ' itself'} are not counted; "
         "directions are the action frame's):",
         f"- straight up from its top centre: {one(up_c, UP_REACH_M)}."]
    blocked = [(n, r) for n, r in up_ring if r is not None]
    if not blocked:
        L.append(f"- straight up from 8 points {ring_mm:.0f} mm around its axis (at its top's height): free for {UP_REACH_M * 1e3:.0f} mm at all 8.")
    else:
        L.append(f"- straight up from 8 points {ring_mm:.0f} mm around its axis (at its top's height): "
                 + "; ".join(f"{n} {one(r, UP_REACH_M)}" for n, r in up_ring) + ".")
    L.append(f"- level, outward from its wall at {grasp_h_mm:.0f} mm above its base: "
             + "; ".join(f"{n} {one(r, SIDE_REACH_M)}" for n, r in side) + ".")
    return L


def _rays(origin, direction, length):
    import carb
    from omni.physx import get_physx_scene_query_interface

    hits = []

    def rep(hit):
        hits.append((float(hit.distance), str(hit.rigid_body), str(hit.collision)))
        return True

    get_physx_scene_query_interface().raycast_all(carb.Float3(*[float(x) for x in origin]), carb.Float3(*[float(x) for x in direction]),
                                                  float(length), rep)
    return sorted(hits)


def _prim_path(inner, name) -> str | None:
    try:
        o = inner.env.scene[name]
    except Exception:  # noqa: BLE001
        return None
    try:
        return str(o.root_physx_view.prim_paths[int(getattr(inner, "env_index", 0))])
    except Exception:  # noqa: BLE001
        pass
    try:
        return str(o.cfg.prim_path).replace("env_.*", f"env_{int(getattr(inner, 'env_index', 0))}")
    except Exception:  # noqa: BLE001
        return None


def _skip(inner, names) -> list:
    from matterix_tasks.chemlab_embodied.scene_builder import ROBOT

    out = [_prim_path(inner, ROBOT)]
    for n in names:
        out.append(_prim_path(inner, n))
    return [p for p in out if p]


def measure(inner, T_world_base, top_w, axis_w, radius_m: float, grasp_w, skip_names=()) -> dict:
    """Rays about an upright-ish item or place: top_w its top centre (world, env-local), grasp_w a point on its axis at the height of
    the level rays, radius_m its body radius.  Directions are named in the action frame (T_world_base's x, y)."""
    from . import observe as OB

    o = np.asarray(OB.env_origin(inner), dtype=float)
    skip = _skip(inner, skip_names)
    Rb = np.asarray(T_world_base, dtype=float)[:3, :3]
    up = np.array([0.0, 0.0, 1.0])
    top = np.asarray(top_w, dtype=float)
    gr = np.asarray(grasp_w, dtype=float)
    rr = max(RING_M, float(radius_m) + 0.010)

    def cast(p, d, reach):
        h = first_other(_rays(p + o, d, reach), skip)
        return None if h is None else (round(h[0] * 1e3, 0), h[1])

    up_c = cast(top + up * START_GAP_M, up, UP_REACH_M)
    up_ring, side = [], []
    for name, deg in DIRS:
        a = math.radians(deg)
        d = Rb @ np.array([math.cos(a), math.sin(a), 0.0])
        d[2] = 0.0
        d = d / (np.linalg.norm(d) or 1.0)
        up_ring.append((name, cast(top + d * rr, up, UP_REACH_M)))
        side.append((name, cast(gr + d * (float(radius_m) + START_GAP_M), d, SIDE_REACH_M)))
    return {"up_c": up_c, "up_ring": up_ring, "side": side, "ring_mm": rr * 1e3}


def outer_radius(spec: dict, default: float = 0.03) -> float:
    """The radius the free-space rays are cast around: the item's farthest part from its axis.  Lab-physics repair 12-14 (part lwsize):
    with the part on, radius_m is the body's wall radius and max_extent_m the spout / side arm / flange; without it (field absent)
    radius_m as before."""
    r = float(spec.get("radius_m") or default)
    return max(r, float(spec.get("max_extent_m") or 0.0))


def item_lines(sess, n: str, cid: str) -> list:
    """The free space around the scene item n (called cid in the text): its top from its pose and catalogue size."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    from . import observe as OB

    inner = sess.inner
    p, q = inner.pose(n)
    p = np.array([float(c) for c in p])
    R = OB.qmat([float(c) for c in q])
    spec = X.asset_spec(inner.scene.assets[n]) if n in inner.scene.assets else {}
    rad = outer_radius(spec)
    h = float(spec.get("height_m") or 0.0)
    b = float(spec.get("base_offset_m") or 0.0)
    top = p + R[:, 2] * max(h - b, 0.0)
    try:                                                   # a cap on the item: its top is the top
        cp, _ = inner.pose(f"{n}_cap")
        cp = np.array([float(c) for c in cp])
        cs = X.asset_spec(spec["cap"])
        if inner.cap_on(n):
            top = cp + R[:, 2] * max(float(cs.get("height_m") or 0.0) - float(cs.get("base_offset_m") or 0.0), 0.0)
    except Exception:  # noqa: BLE001
        pass
    gh = 0.5 * h if h > 0 else 0.02
    try:
        ga = inner.P(f"{n}/GraspAttach")
        gh = float(ga.cfg.grasp_pos[2]) + b
    except Exception:  # noqa: BLE001
        pass
    grasp = p + R[:, 2] * (gh - b)
    m = measure(inner, OB.T_world_base(inner), top, R[:, 2], rad, grasp, skip_names=(n, f"{n}_cap"))
    return summarize(cid, m["up_c"], m["up_ring"], m["side"], gh * 1e3, m["ring_mm"])


def point_lines(sess, what: str, rest_w, radius_m: float, height_m: float, skip_names=(), own: str | None = None) -> list:
    """The free space around a place's rest point (world, env-local) for an item of that radius and height standing there."""
    from . import observe as OB

    inner = sess.inner
    rest = np.array([float(c) for c in rest_w])
    top = rest + np.array([0.0, 0.0, max(float(height_m), 0.0)])
    gh = 0.5 * float(height_m) if height_m > 0 else 0.02
    m = measure(inner, OB.T_world_base(inner), top, np.array([0.0, 0.0, 1.0]), float(radius_m), rest + np.array([0.0, 0.0, gh]),
                skip_names=tuple(skip_names))
    return summarize(what, m["up_c"], m["up_ring"], m["side"], gh * 1e3, m["ring_mm"], own=own)


def safe(fn, *a, **k) -> list:
    """Facts are an aid: a measurement that cannot be made says so in one line."""
    try:
        return fn(*a, **k)
    except Exception as exc:  # noqa: BLE001
        return [f"(free-space measurement not available: {type(exc).__name__}: {str(exc)[:120]})"]
