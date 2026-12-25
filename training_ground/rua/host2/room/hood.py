"""12-22: what a lab task uses inside a fume hood, on that hood's own work floor (inventory field 'uses', called by room/spots.py).

The build gives a hood a bench row of its own: pads, an ice pan and stands lie where its empty hood has space.  A room's hood already holds
instruments (lab 1: the reaction station and a hot plate), so the build's spots lie inside them or in front of the sash.  Here every thing the
task uses in the hood gets a spot

  on the work floor (the build's own numbers of the hood asset, stations_more.hood_geometry), clear of the instruments in the hood, clear of the
  other things, and in the body's reach from one standing point of the hood's pads station (which may step along its line).

Tried in this order, the first that holds everything wins: the reach table that also counts the distance to the side, then the body's largest
measured reach (what lab 1's first task was fitted with); the build's own spacing (0.15 m squares, 2 cm apart), then closer (SIZES).  Large
things first (the pan to the front, a stand with tools to the back), then the pads in the order 'uses' first names them, each to the front-most
free spot.  Things of the hood the task does not use and that would stand in an instrument or in a fitted thing are parked.  Pure geometry on (lo, hi) rectangles; no lab, task or robot is named.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

SIZES = [(0.0, 0.02), (0.0, 0.01), (0.005, 0.01), (0.01, 0.01), (0.015, 0.01)]     # (taken off each side of a 0.15 m pad square, gap between two things)
MARGIN_M = 0.01            # to an instrument's box, as spots.py
SKIP = ("bench_", "solid_", "pad_", "cap_pad", "tool_", "needle_", "sheath_", "robot")


def floors(built, A) -> dict:
    """{room unit of the hood: (lo xy, hi xy)} of its work floor in the room."""
    from matterix_tasks.chemlab_embodied import stations_more as SM

    from . import place as P

    k = getattr(SM, "HOOD_IID", None)
    pe = built.poses.get(k) or {}
    if k not in A["units"] or pe.get("pos") is None:
        return {}
    g, Tu = SM.hood_geometry(), A["units"][k][2]
    R = P.q2R(pe.get("rot") or (0.0, 0.0, 0.0, 1.0))
    cs = [np.asarray(Tu.p(np.asarray(pe["pos"], float) + R @ np.array([x, y, 0.0])))[:2]
          for x in (-g["worktop_half_u"], g["worktop_half_u"]) for y in (g["worktop_front_y"], g["worktop_back_y"])]
    return {A["units"][k][0]: (np.min(cs, axis=0), np.max(cs, axis=0))}


def body_at(built, scene, place, rest, corners) -> list:
    """[entry of the build's own body a place that is no pad lies on (an ice pan, an open tray, a stand: the entry of the place's name, else
    the one whose footprint holds the place), then the entries that stand in it].  Containers and instruments are none; [] = no body."""
    conts, insts = set((getattr(scene, "containers", {}) or {}).values()), set(getattr(scene, "instruments", None) or {})

    def box(k):
        cs = corners(built, k)
        return np.min(cs, axis=0), np.max(cs, axis=0)

    def holds(b, p):
        return bool(b[0][0] <= p[0] <= b[1][0] and b[0][1] <= p[1] <= b[1][1])
    near = [k for k, pe in built.poses.items() if pe.get("pos") is not None and not k.startswith(SKIP) and k not in insts
            and (k[:-4] if k.endswith("_cap") else k) not in conts and math.hypot(pe["pos"][0] - rest[0], pe["pos"][1] - rest[1]) < 0.35]
    main = [place] if place in near else [k for k in near if holds(box(k), rest)][:1]
    if not main:
        return []
    b = box(main[0])
    return main + [k for k in near if k != main[0] and holds(b, built.poses[k]["pos"])]


def places_on(scene, world, place, body_box) -> list:
    """Every position of this place that lies on the body (the pan's other seats, the tray's other positions): their targets move with it."""
    out = []
    for pos in ((getattr(world, "places", None) or {}).get(place) or {}).get("positions") or []:
        try:
            t = scene.target({"place": place, "position": pos})
        except Exception:  # noqa: BLE001
            continue
        r = getattr(t, "rest_w", None) if t is not None and not isinstance(t, (list, tuple)) else None
        if r is not None and body_box[0][0] <= r[0] <= body_box[1][0] and body_box[0][1] <= r[1] <= body_box[1][1]:
            out.append(f"{place}:{pos}")
    return out


def _hit(a, b, g):
    return a[0][0] < b[1][0] + g - 1e-6 and a[1][0] > b[0][0] - g + 1e-6 and a[0][1] < b[1][1] + g - 1e-6 and a[1][1] > b[0][1] - g + 1e-6


def pack(things, floor, solids, taken, frame_at, reaches, steps, sizes=SIZES, branch=3):
    """things: [{name, rect (lo, hi) at its base, seats [xyz], pad bool, back bool}]; solids / taken: [(lo, hi)] of instruments / things already
    there.  frame_at(du) -> a standing frame or None; reaches: [(name, fn(frame, xyz) -> bool)].  A thing marked 'back' (tools on a stand: taken
    from above the others) goes to the deepest spot in reach, any other to the front-most.
    -> ({du, reach, cut, gap, at {name: (dx, dy)}}, None) or (None, why the last try failed)."""
    floor = (np.asarray(floor[0], float)[:2], np.asarray(floor[1], float)[:2])
    solids = [(np.asarray(a, float)[:2], np.asarray(b, float)[:2]) for a, b in solids]
    big = sorted((t for t in things if not t["pad"]), key=lambda t: -float(np.prod(np.asarray(t["rect"][1]) - np.asarray(t["rect"][0]))))
    pads = [t for t in things if t["pad"]]                          # in the order given
    fr, last = {}, None

    def spots(t, f, reach, cut, gap, done, middle):
        """Its free spots in reach, best first: (shift, (lo, hi))."""
        c = cut if t["pad"] else 0.0
        lo, hi = np.asarray(t["rect"][0], float)[:2] + c, np.asarray(t["rect"][1], float)[:2] - c
        cen, half, boxes, ax = (lo + hi) / 2, (hi - lo) / 2, [(s, MARGIN_M) for s in solids] + [(s, gap) for s in done], []
        for i in (0, 1):
            v = [floor[0][i] + half[i], floor[1][i] - half[i]]      # against the floor's edge, against every box already there
            for (a, b), g in boxes:
                v += [b[i] + g + half[i], a[i] - g - half[i]]
            if middle:                                              # an open floor: also side by side from the body's own middle line
                v += [f[0][i] + j * (half[i] + gap / 2) for j in range(-6, 7)]
            ax.append(np.unique(np.round(np.asarray(v, float), 5)))
        P = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 2)
        ok = ((P - half >= floor[0] - 2e-5) & (P + half <= floor[1] + 2e-5)).all(1)
        for (a, b), g in boxes:
            ok &= ~((P - half < b + g - 2e-5) & (P + half > a - g + 2e-5)).all(1)
        P = P[ok]
        d = P - np.asarray(f[0][:2], float)
        ahead, side = d[:, 0] * math.cos(f[1]) + d[:, 1] * math.sin(f[1]), np.abs(-d[:, 0] * math.sin(f[1]) + d[:, 1] * math.cos(f[1]))
        for j in np.lexsort((np.round(side, 3), np.round(ahead, 3) * (-1.0 if t.get("back") else 1.0))):
            m = P[j] - cen
            if all(reach(f, (s[0] + m[0], s[1] + m[1], s[2])) for s in t["seats"]):
                yield m, (lo + m, hi + m)

    def put(k, done, at, how):
        if k == len(big):
            for t in pads:
                x = next(spots(t, *how[:4], done, how[4]), None)
                if x is None:
                    return None, t["name"]
                at, done = {**at, t["name"]: x[0]}, done + [x[1]]
            return at, None
        tried, bad = [], big[k]["name"]
        for m, r in spots(big[k], *how[:4], done, how[4]):          # the large things: a few different spots each
            if any(np.hypot(*(m - o)) < 0.05 for o in tried):
                continue
            tried.append(m)
            got, bad = put(k + 1, done + [r], {**at, big[k]["name"]: m}, how)
            if got is not None:
                return got, None
            if len(tried) >= branch:
                break
        return None, bad

    for rname, reach in reaches:
        for cut, gap in sizes:
            for du, middle in itertools.product(sorted(steps, key=lambda x: (abs(x), x)), (False, True)):
                if du not in fr:
                    fr[du] = frame_at(du)
                if fr[du] is None:
                    continue
                at, bad = put(0, list(taken), {}, (fr[du], reach, cut, gap, middle))
                if at is not None:
                    return {"du": du, "reach": rname, "cut": cut, "gap": gap, "at": at}, None
                last = f"no spot for {bad} ({rname}, pad squares {0.15 - 2 * cut:.2f} m, gap {gap} m, station step {du:+.2f} m)"
    return None, last


def unused(built, scene, A, fitted, host_T, floor, solids, boxes, corners, exact=()) -> set:
    """Entries that ride the hood, are not fitted (no container, not the hood) and would stand off its floor, in an instrument or in a fitted thing."""
    conts = set((getattr(scene, "containers", {}) or {}).values())
    out = set()
    for k, pe in built.poses.items():
        if k in fitted or k in A["units"] or k in exact or pe.get("pos") is None or (k[:-4] if k.endswith("_cap") else k) in conts:
            continue
        if not k.startswith(("pad_", "ring_", "clamp_", "cap_pad", "holder_", "ice_bath", "filter_paper")):
            continue
        p = np.asarray(host_T.p(pe["pos"]))[:2]
        if not (floor[0][0] - 0.3 <= p[0] <= floor[1][0] + 0.3 and floor[0][1] - 0.1 <= p[1] <= floor[1][1] + 0.1):
            continue                                                     # not a thing of this hood
        cs = [np.asarray(host_T.p(c))[:2] for c in corners(built, k)]
        r = (np.min(cs, axis=0), np.max(cs, axis=0))
        off = (r[0] < np.asarray(floor[0]) - 0.02).any() or (r[1] > np.asarray(floor[1]) + 0.02).any()
        if off or any(_hit(r, s, 0.0) for s in solids) or any(_hit(r, b, 0.0) for b in boxes):
            out.add(k)
    return out
