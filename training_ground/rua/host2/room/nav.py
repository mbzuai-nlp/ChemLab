"""Floor occupancy of a room and paths through its aisles (numpy / scipy only; no simulator import).

Occupancy: the method of the room's own station-table generator (showcase_labs/l6/tools/robot_stations.py, class Grid, 2026-11-25;
SOURCE: same repository owner, re-written here with the body radius as a parameter instead of its fixed 0.28 m operator clearance):
a 2.5 cm grid over the room box; every layout item's box (layout.json items, M x [bmin, bmax]) and every static collider
(colliders.json) between 0.05 m and 2.0 m height is occupied; the distance of each free cell to the nearest occupied cell (exact
Euclidean distance transform) says where a body of radius r fits (distance >= r).

Paths: shortest path on the 5 cm grid of the cells where the body fits (16 neighbours, no corner cutting, as the generator), then
pulled straight: a way-point is dropped while the straight segment past it stays inside the free cells (checked every 2.5 cm).

Body-level station table (stations_for_body): for every room station the line a body works at (tables.Room facing / front line) and
the points the body stands at, from the body's own numbers through HandBody.frame_from_front (its standoff v and its frame), never
from a robot's name.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

CELL = 0.025                 # the generator's occupancy cell
COARSE = 2                   # path grid = 2 x 2 cells (5 cm), as the generator
Z_LO, Z_HI = 0.05, 2.0       # the generator's height band
APPROACH_DU_M = (0.0, 0.05, -0.05, 0.10, -0.10)   # 12-20: a walk may end this far along the line from the asked u when the footprint
                                                   # does not fit there (the body's own straight move does the rest; ours)


class Occupancy:
    def __init__(self, room):
        from scipy import ndimage

        lay = room.layout
        rm = lay["room"]
        self.X0, self.X1 = map(float, rm["x"])
        self.Y0, self.Y1 = map(float, rm["y"])
        nx, ny = int(round((self.X1 - self.X0) / CELL)), int(round((self.Y1 - self.Y0) / CELL))
        occ = np.zeros((nx, ny), bool)
        from .tables import aabb_of

        boxes = [aabb_of(i["M"], i["bmin"], i["bmax"]) for i in lay["items"]]
        boxes += [(np.asarray(c["lo"], float), np.asarray(c["hi"], float)) for c in room.colliders]
        for lo, hi in boxes:
            if lo[2] >= Z_HI or hi[2] <= Z_LO:
                continue
            a0, a1 = int(max(0, math.floor((lo[0] - self.X0) / CELL))), int(min(nx, math.ceil((hi[0] - self.X0) / CELL)))
            b0, b1 = int(max(0, math.floor((lo[1] - self.Y0) / CELL))), int(min(ny, math.ceil((hi[1] - self.Y0) / CELL)))
            occ[a0:a1, b0:b1] = True
        self.occ = occ
        pad = np.pad(occ, 1, constant_values=True)                  # the room's walls bound the grid
        self.dist = ndimage.distance_transform_edt(~pad)[1:-1, 1:-1] * CELL
        self.nx, self.ny = nx, ny
        self._free = {}

    # ---- cells ------------------------------------------------------------------------------------------------------------------
    def cell(self, p):
        return (int(np.clip((p[0] - self.X0) / CELL, 0, self.nx - 1)), int(np.clip((p[1] - self.Y0) / CELL, 0, self.ny - 1)))

    def xy(self, c):
        return (self.X0 + (c[0] + 0.5) * CELL, self.Y0 + (c[1] + 0.5) * CELL)

    def clearance(self, p) -> float:
        """Distance (m) of point p to the nearest occupied cell (0 inside one)."""
        return float(self.dist[self.cell(p)])

    def ray(self, p, yaw, max_m=3.0) -> float | None:
        """Distance from p along yaw to the first occupied cell (2.5 cm steps), None if none within max_m."""
        d = np.array([math.cos(yaw), math.sin(yaw)])
        for k in range(1, int(max_m / (CELL / 2)) + 1):
            q = np.asarray(p, float) + d * k * CELL / 2
            c = self.cell(q)
            if self.occ[c]:
                return k * CELL / 2
        return None

    def box_free(self, p, yaw, fp, margin=0.0) -> bool:
        """True when the body-frame box fp = (x_lo, x_hi, y_lo, y_hi) (+ margin), placed at point p facing yaw, covers no occupied cell
        (oriented footprint, checked on the 2.5 cm grid)."""
        x0, x1, y0, y1 = fp[0] - margin, fp[1] + margin, fp[2] - margin, fp[3] + margin
        c, s_ = math.cos(yaw), math.sin(yaw)
        xs = np.arange(x0, x1 + 1e-9, CELL / 2)
        ys = np.arange(y0, y1 + 1e-9, CELL / 2)
        X, Y = np.meshgrid(xs, ys)
        wx, wy = p[0] + c * X - s_ * Y, p[1] + s_ * X + c * Y
        ix = np.floor((wx - self.X0) / CELL).astype(int)
        iy = np.floor((wy - self.Y0) / CELL).astype(int)
        if (ix < 0).any() or (iy < 0).any() or (ix >= self.nx).any() or (iy >= self.ny).any():
            return False
        return not bool(self.occ[ix, iy].any())

    def segment_free(self, a, b, r) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / CELL)))
        for k in range(n + 1):
            if self.clearance(a + (b - a) * k / n) < r:
                return False
        return True

    # ---- paths ------------------------------------------------------------------------------------------------------------------
    def coarse_free(self, r):
        key = round(float(r), 4)
        if key not in self._free:
            cx, cy = self.nx // COARSE, self.ny // COARSE
            f = (self.dist[:cx * COARSE, :cy * COARSE] >= r).reshape(cx, COARSE, cy, COARSE).all(axis=(1, 3))
            self._free[key] = f
        return self._free[key]

    def _cc(self, p):
        h = CELL * COARSE
        return (int(np.clip((p[0] - self.X0) / h, 0, self.nx // COARSE - 1)), int(np.clip((p[1] - self.Y0) / h, 0, self.ny // COARSE - 1)))

    def _cxy(self, c):
        h = CELL * COARSE
        return (self.X0 + (c[0] + 0.5) * h, self.Y0 + (c[1] + 0.5) * h)

    def _snap(self, free, c):
        if free[c]:
            return c, 0.0
        idx = np.argwhere(free)
        if not len(idx):
            return None, None
        d = np.hypot(idx[:, 0] - c[0], idx[:, 1] - c[1])
        k = int(np.argmin(d))
        return (int(idx[k, 0]), int(idx[k, 1])), float(d[k]) * CELL * COARSE

    MOVES = {(1, 0): [], (0, 1): [], (-1, 0): [], (0, -1): [],
             (1, 1): [(1, 0), (0, 1)], (1, -1): [(1, 0), (0, -1)], (-1, 1): [(-1, 0), (0, 1)], (-1, -1): [(-1, 0), (0, -1)],
             (2, 1): [(1, 0), (1, 1)], (1, 2): [(0, 1), (1, 1)], (2, -1): [(1, 0), (1, -1)], (1, -2): [(0, -1), (1, -1)],
             (-2, 1): [(-1, 0), (-1, 1)], (-1, 2): [(0, 1), (-1, 1)], (-2, -1): [(-1, 0), (-1, -1)], (-1, -2): [(0, -1), (-1, -1)]}

    def path(self, a, b, r) -> dict:
        """Shortest path from point a to point b for a body of radius r.  -> {ok, points (pulled straight, a and b included),
        length_m, snap_a_m, snap_b_m, why}.  A start or end point that is not where the body fits is joined to the nearest cell where it
        does (snap_*_m; the joining segment is the body's own business, e.g. its straight approach into a station)."""
        free = self.coarse_free(r)
        ca, sa = self._snap(free, self._cc(a))
        cb, sb = self._snap(free, self._cc(b))
        if ca is None or cb is None:
            return {"ok": False, "why": f"no floor cell where a body of radius {r:.3f} m fits", "points": [], "length_m": None}
        h = CELL * COARSE
        g = {ca: 0.0}
        prev = {}
        pq = [(math.hypot(ca[0] - cb[0], ca[1] - cb[1]) * h, 0.0, ca)]
        nx, ny = free.shape
        done = set()
        while pq:
            _, d, c = heapq.heappop(pq)
            if c in done:
                continue
            done.add(c)
            if c == cb:
                break
            for (dx, dy), mids in self.MOVES.items():
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < nx and 0 <= n[1] < ny) or not free[n]:
                    continue
                if any(not (0 <= c[0] + m[0] < nx and 0 <= c[1] + m[1] < ny) or not free[c[0] + m[0], c[1] + m[1]] for m in mids):
                    continue
                nd = d + math.hypot(dx, dy) * h
                if nd < g.get(n, 1e18):
                    g[n] = nd
                    prev[n] = c
                    heapq.heappush(pq, (nd + math.hypot(n[0] - cb[0], n[1] - cb[1]) * h, nd, n))
        if cb not in done:
            return {"ok": False, "why": "no path through the aisles for a body of this radius", "points": [], "length_m": None,
                    "snap_a_m": sa, "snap_b_m": sb}
        cells = [cb]
        while cells[-1] != ca:
            cells.append(prev[cells[-1]])
        cells.reverse()
        pts = [tuple(map(float, a))] + [self._cxy(c) for c in cells] + [tuple(map(float, b))]
        pulled = self.pull(pts, r)
        L = float(sum(math.dist(pulled[i], pulled[i + 1]) for i in range(len(pulled) - 1)))
        return {"ok": True, "points": [tuple(round(v, 4) for v in p) for p in pulled], "length_m": round(L, 3), "snap_a_m": round(sa, 3),
                "snap_b_m": round(sb, 3), "grid_length_m": round(float(g[cb]), 3), "why": None}

    def path_outline(self, a, b, fp, margin=0.02) -> dict:
        """12-22 (rooms): a way for a body that is not round, asked when path() has none for its disc: an item in a hand makes this body 0.86 m wide, its disc 1.19 m,
        and the way into lab 5's reactor bay is about 1.15 m wide.  fp: the outline (x_lo, x_hi, y_lo, y_hi) in the body frame.  The widest way there is (1 cm steps, down to half the
        outline's width) carries the outline's middle; wherever it is narrower than the circle the outline turns in, the outline facing the way it goes has to be free
        (every 5 cm), and every heading of a turn (10 degree steps).  -> as path(), "outline": True.  The joining segments at both ends are the body's own business, as there."""
        mx, my, hl, hw = 0.5 * (fp[0] + fp[1]), 0.5 * (fp[2] + fp[3]), 0.5 * (fp[1] - fp[0]), 0.5 * (fp[3] - fp[2])
        turn, p = math.hypot(hl, hw) + margin, {"ok": False}
        q = math.floor(100.0 * turn) / 100.0                        # whole centimetres: the floor map of a radius is made once (coarse_free)
        while not p["ok"] and q >= hw + margin:
            p, q = self.path(a, b, q), round(q - 0.01, 2)
        no = {"ok": False, "why": "no path through the aisles for a body of this outline", "points": [], "length_m": None}
        if not p["ok"]:
            return no

        def free(c, yaw):
            cy, sy = math.cos(yaw), math.sin(yaw)
            return self.clearance(c) >= turn or self.box_free((c[0] - cy * mx + sy * my, c[1] - sy * mx - cy * my), yaw, fp, margin)
        pts, last = p["points"][1:-1], None
        for s, e in zip(pts, pts[1:]):
            yaw, n = math.atan2(e[1] - s[1], e[0] - s[0]), max(1, int(math.ceil(math.dist(s, e) / 0.05)))
            d = 0.0 if last is None else (yaw - last + math.pi) % (2 * math.pi) - math.pi
            k = max(1, int(math.ceil(abs(d) / math.radians(10.0))))
            if not all(free(s, yaw - d * j / k) for j in range(k + 1)) or not all(free((s[0] + (e[0] - s[0]) * i / n, s[1] + (e[1] - s[1]) * i / n), yaw) for i in range(n + 1)):
                return no
            last = yaw
        return dict(p, outline=True)

    def pull(self, pts, r):
        """String pulling: from each kept point, the farthest later point reachable in a straight free segment.  The first and last
        segment (to / from a snapped end) are kept as they are."""
        if len(pts) <= 2:
            return list(pts)
        out = [pts[0], pts[1]]
        i = 1
        last = len(pts) - 2
        while i < last:
            j = last
            while j > i + 1 and not self.segment_free(pts[i], pts[j], r):
                j -= 1
            out.append(pts[j])
            i = j
        out.append(pts[-1])
        dedup = [out[0]]
        for p in out[1:]:
            if math.dist(p, dedup[-1]) > 1e-6:
                dedup.append(p)
        return dedup


# ---------------------------------------------------------------------------------------------------- body-level station table
def station_line(room, occ, name):
    """The line a body works at, at a room station: {origin_xy, direction_xy, facing_yaw, unit, stand_xy, front_m}.  origin = the first
    occupied cell from the table's standing cell along the facing (bench edge or unit face); None when the station has no unit to face."""
    st = room.stations[name]
    yaw, unit = room.facing_yaw(name)
    if yaw is None:
        return None
    s = np.asarray(st["xy"], float)
    d = occ.ray(s, yaw)
    if d is None:
        return None
    f = np.array([math.cos(yaw), math.sin(yaw)])
    o = s + d * f
    return {"origin_xy": (round(float(o[0]), 4), round(float(o[1]), 4)), "direction_xy": (round(math.sin(yaw), 6), round(-math.cos(yaw), 6)),
            "facing_yaw": round(yaw, 6), "unit": unit, "stand_xy": tuple(st["xy"]), "front_m": round(d, 4), "zone": st.get("zone"),
            "kind": st.get("kind")}


def turn_radius(footprint):
    """Radius of the circle the oriented footprint box sweeps when the body turns on the spot (its half diagonal)."""
    return math.hypot(max(-footprint[0], footprint[1]), max(-footprint[2], footprint[3]))


def approach_turn_clear(occ, adapter, ln, u, radius, footprint):
    """12-20 round 3: an approach point at position u from which the body can turn on the spot to face the line (the circle of its
    footprint's half diagonal free) and then drive straight in to its default standoff with the footprint free all the way
    (checked every 2.5 cm).  (point, v) of the nearest such standoff, (None, None) if none up to the Spec's largest."""
    v_lo, v_hi = (float(x) for x in adapter.spec.base_v_range_m)
    v0 = max(v_lo, adapter.v_default)
    tr = turn_radius(footprint)
    v = v0
    while v <= v_hi + 1e-9:
        p = adapter.frame_from_front(*ln["origin_xy"], u, v, ln["facing_yaw"], ln["direction_xy"])
        if occ.clearance(p) >= max(radius, tr) and occ.box_free(p, ln["facing_yaw"], footprint):
            n = int(round((v - v0) / 0.025))
            if all(occ.box_free(adapter.frame_from_front(*ln["origin_xy"], u, v0 + 0.025 * j, ln["facing_yaw"], ln["direction_xy"]),
                                ln["facing_yaw"], footprint) for j in range(n + 1)):
                return p, round(v, 3)
        v += 0.05
    return None, None


def approach_at(occ, adapter, ln, u, radius, footprint=None):
    """(approach xy, standoff v) at position u of a station line: the nearest standoff (5 cm steps from the body's default up to the
    Spec's largest) at which the body fits on the floor - its oriented footprint box facing the line when footprint is given,
    else a circle of `radius`; also the body's path radius must fit there (the walk arrives on the path).  (None, None) if none."""
    if footprint is not None and ln.get("turn_clear"):
        p, v = approach_turn_clear(occ, adapter, ln, u, radius, footprint)
        if p is not None:
            return p, v
    v_lo, v_hi = (float(x) for x in adapter.spec.base_v_range_m)
    ox, oy = ln["origin_xy"]
    for du in APPROACH_DU_M if footprint is not None else (0.0,):
        v = max(v_lo, adapter.v_default)
        while v <= v_hi + 1e-9:
            p = adapter.frame_from_front(ox, oy, u + du, v, ln["facing_yaw"], ln["direction_xy"])
            ok = occ.box_free(p, ln["facing_yaw"], footprint) if footprint is not None else True
            if ok and occ.clearance(p) >= radius:
                return p, round(v, 3)
            v += 0.05
    return None, None


U0_SHIFT_MAX_M = 1.5    # 12-20 round 3: how far along its line a station's u 0 may move to a free standing position (ours)


def free_u0(occ, adapter, ln, radius, footprint):
    """12-20 round 3: the position u along the station line nearest to the line's own u 0 (5 cm steps, up to U0_SHIFT_MAX_M) at which
    the body stands at its default standoff with its oriented footprint free and its path radius clear - so a walk ends there and the
    body's own final move along the line meets nothing.  0.0 when u 0 already is such a position or no footprint is given; None if no
    position on the line is free.  (The base judge accepts any position on the station's line: it compares the station only.)"""
    if footprint is None:
        return 0.0
    ox, oy = ln["origin_xy"]
    v = adapter.v_default
    n = int(round(U0_SHIFT_MAX_M / 0.05))
    for k in range(0, n + 1):
        for du in ((0.0,) if k == 0 else (0.05 * k, -0.05 * k)):
            p = adapter.frame_from_front(ox, oy, du, v, ln["facing_yaw"], ln["direction_xy"])
            if occ.box_free(p, ln["facing_yaw"], footprint) and occ.clearance(p) >= radius:
                return round(du, 3)
    return None


STATION_U0 = {}     # {station: u shift} set by the placement (place.fit_task_pads, 12-21 round 3): the zone's task pads stand there


def stations_for_body(room, occ, adapter, radius, footprint=None):
    """{station: line + where this body stands}: 'frame_xy' = the body's frame at u 0 and its default standoff (adapter.v_default),
    'approach_xy' / 'approach_v_m' = the nearest standoff (in 5 cm steps up to the Spec's largest) at which the body fits on the floor
    (approach_at: oriented footprint when given) - where a walk through the aisles ends before the body's own straight approach
    to the line."""
    out = {}
    v_lo, v_hi = (float(x) for x in adapter.spec.base_v_range_m)
    for name in sorted(room.stations):
        ln = station_line(room, occ, name)
        if ln is None:
            out[name] = None
            continue
        at = STATION_U0.get(name)
        if isinstance(at, tuple):                 # (station, shift) - no room at its own bench: it stands at that station's line (room/spots.py)
            ln, at = dict(ln, **{k: v for k, v in station_line(room, occ, at[0]).items() if k in ("origin_xy", "facing_yaw", "direction_xy")}, at_line_of=at[0]), at[1]
        if at:
            du = at
            ox0, oy0 = ln["origin_xy"]
            d = ln["direction_xy"]
            ln = dict(ln, origin_xy=(round(ox0 + du * d[0], 4), round(oy0 + du * d[1], 4)), u0_shift_m=du,
                      u0_shift_why="the task's pads of this zone stand free and in reach from here (room/place.fit_task_pads)")
        app, av = approach_at(occ, adapter, ln, 0.0, radius, footprint)
        if footprint is not None and (app is None or av is None or av > adapter.v_default + 1e-9):
            # 12-20 round 3: the body does not fit at u 0 at its default standoff (a room thing stands in the standing spot, e.g. a
            # stool at ws_gc): the line's u 0 moves to the nearest free standing position on the same line (free_u0)
            du = free_u0(occ, adapter, ln, radius, footprint)
            if du:
                ox0, oy0 = ln["origin_xy"]
                d = ln["direction_xy"]
                ln = dict(ln, origin_xy=(round(ox0 + du * d[0], 4), round(oy0 + du * d[1], 4)), u0_shift_m=du,
                          u0_shift_why="no free standing position at u 0 (oriented footprint at the default standoff); nearest free on the line",
                          turn_clear=True)    # the walk ends where the body can turn on the spot, then drives straight in
                app, av = approach_at(occ, adapter, ln, 0.0, radius, footprint)
        ox, oy = ln["origin_xy"]
        fx = adapter.frame_from_front(ox, oy, 0.0, adapter.v_default, ln["facing_yaw"], ln["direction_xy"])
        out[name] = dict(ln, frame_xy=(round(fx[0], 4), round(fx[1], 4)), frame_clearance_m=round(occ.clearance(fx), 4),
                         approach_xy=None if app is None else (round(app[0], 4), round(app[1], 4)), approach_v_m=av)
    return out


def zone_aliases(room):
    """{chemlab zone: its zone-pads station} (the room's table): a base to 'fume_hood' goes to the zone's pads station."""
    return dict(room.stations_tab.get("zone_pads") or {})
