"""12-22 (rooms): where the bench-top things a lab task uses stand in the room (inventory field 'uses', room/carrier.py).

The build stands a task's pads, racks, open tray positions, single-tube holders and the tube stands beside an instrument on its own long
bench rows.  A room has shorter benches with its own instruments on them, and no body for a rack its text world names (quant_rack).
place.fit_task_pads does this for the zone pads of lab 1's task; here it is done for everything a task uses, station by station:

  thing    a pad (with the holder on it) | a rack with its seats | the used stretch of an open tray | an instrument's stand | the hand-tool
           set of the zone (stand + rack), when the task pipettes / scrapes at that station
  base     the transform the build's own rule gives it (the zone's bench top onto the room's pads station; the instrument's onto its unit)
  fitted   that transform shifted on the room's work surface until the whole footprint stands free (room instruments, storage, props, the
           task's own bottles standing there, the other things) and every point the hand goes to lies in the body's reach box from the
           station the task uses it at.  All things of a station are fitted together; the station's standing point moves along its line
           (nav.STATION_U0) only when they do not fit from the present one.

A thing already free and in reach stays where its base transform puts it.  Sizes come from the assets' own geometry, the reach box from the
body's measured envelope (place._reach_model), the surface from the room's bench colliders.  No lab, task or robot is named here.
"""
from __future__ import annotations

import itertools
import copy
import json
import math
import os
from pathlib import Path

import numpy as np

GAP_M = 0.02             # between two things: the build's own gap between its 0.15 m pads (pitch 0.17 m)
STEP_M = 0.025           # ours: grid of tried spots
MARGIN_M = 0.01          # to the room's boxes, as place.fit_task_pads
ELSEWHERE_M = 8.0        # ours: how far from its nominal bench a pads zone may move when its things do not fit there
TRAY_STEP_M = 0.25       # ours: places of one open tray at most this far apart keep their arrangement (the build's grid step is 0.08 m)
WALL_M = 0.12            # ours: an enclosure's side wall and air foil on its room footprint, kept clear on its deck
FRONT_ROW_V_M = 0.46     # the build's front pad row (stations.PAD_ROWS_V[0]): racks, trays and tools do not go in front of it when they need not
STATION_DU_M = [round(0.1 * i * s, 2) for i in range(0, 16) for s in ((1,) if i == 0 else (-1, 1))]         # 0, -0.1, 0.1 ... +-1.5
SHIFT_COST = 0.3         # ours: one metre of station shift weighs as much as things standing 0.3 m (summed) off the build's arrangement
NEARER_M = 0.08          # ours: how far a place named by the inventory may come nearer (each way) for a body that does not reach it
STATE = {"boxes": [], "record": {}}
_SIZE = {}
_PARTS = {}               # usd path: asset_parts


def asset_box(cfg):
    """(lo, hi) of a build entry's asset in its own frame (m), from its USD."""
    from pxr import Usd, UsdGeom

    path = getattr(getattr(cfg, "spawn", None), "usd_path", None) or getattr(cfg, "usd_path", None)
    if not path:
        return None
    sc = getattr(getattr(cfg, "spawn", None), "scale", None) or getattr(cfg, "scale", None) or (1.0, 1.0, 1.0)
    key = (str(path), tuple(float(s) for s in sc))
    if key not in _SIZE:
        st = Usd.Stage.Open(str(path))
        root = st.GetDefaultPrim() or st.GetPseudoRoot()
        r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]).ComputeRelativeBound(root, root.GetParent() if root.GetParent() else root)
        b = r.ComputeAlignedRange()
        mpu = float(UsdGeom.GetStageMetersPerUnit(st) or 1.0)
        _SIZE[key] = None if b.IsEmpty() else (np.array([float(x) for x in b.GetMin()]) * mpu * np.array(key[1]),
                                               np.array([float(x) for x in b.GetMax()]) * mpu * np.array(key[1]))
    return _SIZE[key]


def asset_parts(usd):
    """[(lo, hi)] of an asset's collision shapes in its own frame (m), from its USD; [] when it has none."""
    from pxr import Usd, UsdGeom, UsdPhysics

    if usd not in _PARTS:
        st = Usd.Stage.Open(str(usd))
        root = st.GetDefaultPrim() or st.GetPseudoRoot()
        bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
        mpu, _PARTS[usd] = float(UsdGeom.GetStageMetersPerUnit(st) or 1.0), []
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            b = bc.ComputeRelativeBound(p, root.GetParent() or root).ComputeAlignedRange() if p.HasAPI(UsdPhysics.CollisionAPI) else None
            if b is not None and not b.IsEmpty():
                _PARTS[usd].append(tuple(np.array([float(x) for x in c]) * mpu for c in (b.GetMin(), b.GetMax())))
    return _PARTS[usd]


def _corners(built, k):
    """Build-frame xy corners of an entry's footprint (its asset box at its pose)."""
    from . import place as P

    pe = built.poses[k]
    pos = np.asarray(pe["pos"], float)
    cfg = built.objects.get(k) if k in built.objects else built.articulated_assets.get(k)
    b = asset_box(cfg) if cfg is not None else None
    if b is None:
        h = P.PAD_HALF_M
        return [pos + np.array([sx * h, sy * h, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]
    R = P.q2R(pe.get("rot") or (0.0, 0.0, 0.0, 1.0))
    return [pos + R @ np.array([x, y, 0.0]) for x in (b[0][0], b[1][0]) for y in (b[0][1], b[1][1])]


def side_reach(adapter_name):
    """[(height, [lateral edges], [largest distance beyond the chassis front per lateral cell])] of a body (its model/reach_lateral.json,
    made by the same sampling as its reach envelope), None when it has none."""
    f = Path(__file__).resolve().parents[2] / "bodies" / str(adapter_name) / "model" / "reach_lateral.json"
    if not f.is_file():
        return None
    d = json.loads(f.read_text())
    return {round(float(r["height_m"]), 2): (d["lateral_edges_m"], r["beyond_front_m"]) for r in d["rows"]}


class Thing:
    def __init__(self, name, base, entries, rects, seats, keys, surface=True, host=None, prefer="near", home=None, region=None):
        self.z_ref = None                                                # the height (build frame) that comes onto the surface; None: the build's bench top
        self.region = region            # (lo xy, hi xy) a thing on an enclosure's deck must stay in, None: on the room's benches
        self.home = home                # (u, v) in the build relative to its robot's standing line (pads), None: anywhere
        self.name, self.base, self.entries, self.keys = name, base, entries, keys
        self.at = []                    # an open tray: its places in the build
        self.rects = rects              # [(lo xy, hi xy)] in the room at the base transform
        self.seats = [np.asarray(s, float) for s in seats]        # points the hand goes to, in the room at the base transform
        self.surface, self.host, self.prefer = surface, host, prefer
        self.z0 = float(min(s[2] for s in self.seats)) if self.seats else None

    def turned(self, a, b, why=None):
        """This thing carried from the bench line a to the bench line b (rigidly, about the lines' origins)."""
        import copy

        from . import place as P

        w = float(b["facing_yaw"]) - float(a["facing_yaw"])
        c, s = round(math.cos(w), 9), round(math.sin(w), 9)
        R, oa, ob = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), np.array([*a["origin_xy"], 0.0]), np.array([*b["origin_xy"], 0.0])
        t = copy.copy(self)
        t.base = P.T(R @ self.base.R, R @ (np.asarray(self.base.t, float) - oa) + ob, (self.base.why or "") + (why or "; carried to another bench line"))
        t.seats, t.rects = [R @ (q - oa) + ob for q in self.seats], []
        for lo, hi in self.rects:
            cs = np.array([(R[:2, :2] @ (np.array([x, y]) - oa[:2])) + ob[:2] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
            t.rects.append((cs.min(axis=0), cs.max(axis=0)))
        return t

    @property
    def area(self):
        return sum((hi[0] - lo[0]) * (hi[1] - lo[1]) for lo, hi in self.rects)


def _room_spot(built, scene, room, A, cid, key, station, here, add):
    """A place the lab task uses that only the room has (the build has no place of that name): its target is a copy of the container's start target,
    taken there - a seat of a storage unit of the room (the unit's own slot table), else free bench at the station (found by the fit, as any other
    thing's).  A container that starts there is spawned there.  -> why not, or None."""
    from . import carrier as C
    from . import place as P

    n, t0 = (getattr(scene, "containers", {}) or {}).get(cid), (getattr(scene, "start_targets", {}) or {}).get(cid)
    place, _c, pos = key.partition(":")
    at = (P.STATE.get("l6_location") or {}).get(cid) or {}
    starts = f"{at.get('place')}:{at.get('position')}" == key
    if n is None or t0 is None or isinstance(t0, (list, tuple)) or (starts and cid in A["records"]) or place in (getattr(scene, "instruments", {}) or {}) \
            or place in (getattr(scene, "containers", {}) or {}):        # on / in another container ('rbf_50ml_1:top'): it rides that one
        return None                                                      # not hosted / stands at the room's body of its id (place.py)
    seat = C.seat_in_room(room, place, pos)
    t = copy.copy(t0)
    t.key, t.world_loc, t.kind, t.approach_m = key, {"place": place, "position": pos}, "storage", None
    C.record_target(t, t.world_loc, room)
    rest, ent = np.asarray(t.rest_w, float), []
    if starts:
        ent = [k for k in (n, f"{n}_cap") if k in built.poses]
        scene.start_targets[cid] = t
    if seat is not None:
        T0 = P.T(np.eye(3), np.asarray(seat, float) - rest, f"{key}: a seat of the room's own unit")
        A.setdefault("pad_T", {})[key] = T0
        A.setdefault("seat_T", {}).update({k: T0 for k in ent})
    else:
        ln = here.get(station)
        z = None
        if ln is not None:
            p = np.asarray(ln["origin_xy"], float) + 0.3 * np.array([math.cos(ln["facing_yaw"]), math.sin(ln["facing_yaw"])])
            z = P._room_top_z(room, p)
        if z is None:
            return "a place only the room has, and no bench in front of its station"
        T0 = P.T(np.eye(3), np.array([p[0] + P.ROOM_OFFSET[0], p[1] + P.ROOM_OFFSET[1], z + P.ROOM_OFFSET[2]]) - rest, f"{key}: free bench at {station}")
        h = max([0.03] + [max(abs(c[0] - rest[0]), abs(c[1] - rest[1])) for c in (_corners(built, n) if n in built.poses else [])])
        add(station, f"spot {key}", T0, ent, [rest + np.array([sx * h, sy * h, 0]) for sx in (-1, 1) for sy in (-1, 1)], rest, key).z_ref = float(rest[2])
    scene._target_cache[f"{key}|{cid}"] = t
    A.setdefault("room_spots", {}).setdefault(cid, []).append(t)
    return None


def _tool_sets(tool_stations):
    """[(station, zone, part or "", placed apart)] of the inventory's field tools {station: "zone" | "zone:stand" | "zone:rack" | "zone:stand+rack"}.
    12-22: "zone:stand" = only that foot of the set and what hangs on it.  12-23: "zone:stand+rack" = both, each a thing of its own ("tools zone:stand", "tools zone:rack"
    in arrange): on a bench with an instrument in its middle the pipettes stand at one side of it and the spatulas at the other."""
    out = []
    for station, zone in tool_stations.items():
        zone, _c, part = str(zone).partition(":")
        parts = part.split("+")
        out += [(station, zone, p, len(parts) > 1) for p in parts]
    return out


def _things(built, scene, room, A, anchor_of, uses, tool_stations, here=None):
    """({station: {name: Thing}}, {key: why not})"""
    from matterix_tasks.chemlab_embodied import stations as ST

    from . import place as P

    from . import hood as H

    unit_T = {k: (u, T_) for k, (u, _p, T_) in A["units"].items()}
    units_in = {u for u, _T in unit_T.values()}
    out, why = {}, {}
    known = getattr(scene, "spec", None)
    world = getattr(known, "_lab_world", None)
    from . import carrier as C

    movable = [k for k in built.poses if k.startswith(("pad_", "holder_", "ring_", "clamp_")) and built.poses[k].get("pos") is not None]

    def at_spot(xy, z=None, r=0.02):
        return [k for k in movable if math.hypot(built.poses[k]["pos"][0] - xy[0], built.poses[k]["pos"][1] - xy[1]) < r]

    decks = {}                                                           # {build zone: (base, unit, (lo, hi))} of a zone inside an enclosure
    for zone, iid in P.DEFINING.items():
        ps = [built.poses[k]["pos"] for k in movable if k.startswith(("pad_hood_pad_" if zone == "fume_hood" else f"pad_{zone}_pad_"))]
        if iid not in unit_T or not ps:
            continue
        u, Tu = unit_T[iid]
        dz = min(float(p[2]) for p in ps) - float(ST.BENCH_TOP_M)          # its deck over the build's bench top
        base = P.T(Tu.R, Tu.t + np.array([0.0, 0.0, dz]), f"{Tu.why}; on the deck")
        qs = [np.asarray(Tu.p(p))[:2] for p in ps]
        lo, hi = np.min(qs, axis=0) - P.PAD_HALF_M, np.max(qs, axis=0) + P.PAD_HALF_M
        f = (A.get("foot") or {}).get(id(Tu))                              # along the enclosure the deck goes on to its side walls
        if f is not None:
            side = int(np.argmax(np.abs(Tu.R @ np.array([0.0, 1.0, 0.0]))[:2]))
            lo[side], hi[side] = min(lo[side], f[side] + P.FOOT_MARGIN_M + WALL_M), max(hi[side], f[side + 2] - P.FOOT_MARGIN_M - WALL_M)
        decks[zone] = (base, u, (lo, hi))

    def add(st, name, base, entries, pts, seat, key, surface=True, host=None, prefer="near", home=None, region=None):
        t = out.setdefault(st, {}).get(name)
        if t is None:
            cs = [np.asarray(base.p(p)) for p in pts]
            rect = (np.min([c[:2] for c in cs], axis=0), np.max([c[:2] for c in cs], axis=0))
            t = out[st][name] = Thing(name, base, list(entries), [rect], [], {}, surface, host, prefer, home, region)
        q = np.asarray(base.p(seat))
        if key is not None and key not in t.keys:
            t.keys[key] = base
            t.seats.append(q)
            t.z0 = float(q[2]) if t.z0 is None else min(t.z0, float(q[2]))
        return t

    for cid, key, station in uses:
        loc = C.loc_in(world, key) if world is not None else None
        if loc is None:
            w_ = _room_spot(built, scene, room, A, cid, key, station, here or {}, add)
            if w_:
                why[key] = w_
            continue
        if loc.get("place") and room.unit_of_place(loc["place"]) in units_in:
            continue                                                     # inside a storage unit the build hosts: rides the unit
        try:
            t = scene.target(dict(loc), cid)
        except Exception as exc:  # noqa: BLE001
            why[key] = f"no build target: {type(exc).__name__}: {exc}"[:160]
            continue
        if t is None or isinstance(t, (list, tuple)) or getattr(t, "rest_w", None) is None:
            why[key] = "no build target"
            continue
        rest = np.asarray(t.rest_w, float)
        so = str(getattr(t, "scene_obj", "") or "")
        if "instrument" in loc:
            iid = loc["instrument"]
            if so == iid or iid not in unit_T:
                continue                                                 # a slot on the unit itself (or a unit the room lacks)
            u, Tu = unit_T[iid]
            ent = at_spot(rest)
            from .. import tube_pair as _TP                              # 12-23: a pair of holders at one stand place is one thing (off: ent unchanged)

            ent = _TP.together(ent, built.poses, movable, iid, loc.get("slot"))
            if not ent and P._on_foot(A, Tu, rest):
                continue                                                 # 12-22: a plate / tray of the instrument itself (nothing of the build to move)
            pts = [c for k in ent for c in _corners(built, k)] or [rest + np.array([sx, sy, 0]) * P.PAD_HALF_M for sx in (-1, 1) for sy in (-1, 1)]
            add(station, f"stand {key}", Tu, ent, pts, rest, key, prefer="front")
            continue
        if loc["place"].endswith("_pad"):
            k = f"pad_{loc['place']}_{loc['position']}"
            Tk = anchor_of(k) if built.poses.get(k, {}).get("pos") is not None else None
            if Tk is None or Tk is A["park"]:
                why[key] = "no build pad of this name" if k not in built.poses else "pad has no room anchor"
                continue
            on_unit = next((u for u, Tu in unit_T.values() if Tu is Tk), None)
            own = station in unit_T and ((C.STATE.get("inv") or {}).get("text_world_spots") or {}).get(key) == station
            if own:                                                          # (inventory field text_world_spots): the task's own pad at another instrument of its zone (a pump on a bench), not on the
                Tk, on_unit = unit_T[station][1], None                       # enclosure's deck: on the surface there, as the tool sets below
            ent = [k] + [e for e in at_spot(built.poses[k]["pos"]) if e != k]
            zb = "fume_hood" if loc["place"] == "hood_pad" else loc["place"][:-4]
            o = ST.STATION_ORIGINS.get(zb)
            pb = built.poses[k]["pos"]
            home = None if o is None or on_unit is not None else (float(o[1]) - float(pb[1]), float(pb[0]) - float(o[0]))
            t_ = add(station, f"pad {key}", Tk, ent, _corners(built, k), rest, key, surface=on_unit is None, host=on_unit, home=home, region=H.floors(built, A).get(on_unit))
            if own:
                t_.z_ref = float(pb[2])                                      # its foot on the bench there (in the build it stands on the hood's deck, 40 mm higher)
            if on_unit is None and (C.STATE.get("inv") or {}).get("pads_on_top") and abs(float(pb[2]) - float(ST.BENCH_TOP_M)) > 0.004:
                t_.z_ref = float(pb[2])                                    # 12-23 (inventory field pads_on_top): a hood's pad (on the hood's deck in the build, 40 mm higher) on an open bench: its foot on the bench, as the holders above
            continue
        st_b = getattr(t, "station", None)
        Tz, on = (A.get("zone_pads") or {}).get(st_b), {}
        if st_b in decks:
            Tz, on = decks[st_b][0], {"surface": False, "host": decks[st_b][1], "region": decks[st_b][2]}
        if Tz is None:
            why[key] = f"the room has no bench of the build's zone {st_b}"
            continue
        if loc["place"].endswith("_clamp") and f"clamp_{st_b}" in built.poses:
            add(station, f"clamp_{st_b}", Tz if st_b not in decks else unit_T[P.DEFINING[st_b]][1], [f"clamp_{st_b}"], _corners(built, f"clamp_{st_b}"), rest, key, prefer="back", **on)
        elif so.startswith("holder_") and so in built.poses:
            t_ = add(station, so, Tz, [so], _corners(built, so), rest, key, prefer="back", **on)
            if not on and abs(float(built.poses[so]["pos"][2]) - float(ST.BENCH_TOP_M)) > 0.004:
                t_.z_ref = float(built.poses[so]["pos"][2])                # 12-22: it stands on a shelf in the build that this room lacks: its foot on the bench, not in the air or in the wood
        elif (body := H.body_at(built, scene, loc["place"], rest, _corners)):      # 12-22: the place lies on a body (ice pan, tray): that moves
            cs = _corners(built, body[0])
            if st_b in decks and float(built.poses[body[0]]["pos"][2]) > float(ST.BENCH_TOP_M) + 0.01:
                Tz = unit_T[P.DEFINING[st_b]][1]                         # it stands on the enclosure's deck in the build already
            tb = add(station, f"body {body[0]}", Tz, body, cs, rest, key, **on)
            q = np.asarray(Tz.p(rest))                                   # every seat the task uses on it counts for the reach
            if not any(np.abs(q - s_).max() < 1e-6 for s_ in tb.seats):
                tb.seats.append(q)
            for k2 in H.places_on(scene, world, loc["place"], (np.min(cs, axis=0), np.max(cs, axis=0))):
                tb.keys.setdefault(k2, Tz)
        else:
            h = 0.04                                                     # an open tray position: the build's 0.08 m grid step, half
            n_, name = 1, f"tray {loc['place']}"                         # places of one tray far apart in the build's grid: each group fits on its own
            while name in out.get(station, {}) and min(float(np.hypot(*(rest - q)[:2])) for q in out[station][name].at) > TRAY_STEP_M:
                n_, name = n_ + 1, f"tray {loc['place']} {n_ + 1}"
            t0 = add(station, name, Tz, [], [rest + np.array([sx * h, sy * h, 0]) for sx in (-1, 1) for sy in (-1, 1)], rest, key, prefer="back", **on)
            c = np.asarray(Tz.p(rest))[:2]
            lo, hi = t0.rects[0]
            t0.rects[0] = (np.minimum(lo, c - h), np.maximum(hi, c + h))
            t0.at.append(rest)
    for station, zone, part, many in _tool_sets(tool_stations):
        Tz, on = (A.get("zone_pads") or {}).get(zone), (True, None, None)
        if zone in decks and unit_T.get(station, (decks[zone][1],))[0] != decks[zone][1]:
            Tz = unit_T[station][1]                                      # 12-22: asked for at another instrument (a pump on a bench): on the surface there
        elif zone in decks:
            Tz, on = decks[zone][0], (False, decks[zone][1], decks[zone][2])
        group = [k for k, pe in built.poses.items() if pe.get("pos") is not None and k.startswith("tool_") and k.endswith(f"_{zone}") and P._on_zone_row(zone, pe["pos"])]
        feet = [k for k in group if k.startswith(("tool_stand_", "tool_rack_")) and float(built.poses[k]["pos"][2]) <= float(ST.BENCH_TOP_M) + 0.01]
        if part:
            feet = [k for k in feet if k.startswith(f"tool_{part}_")]
            fb = [(np.min(cs, axis=0), np.max(cs, axis=0)) for cs in (_corners(built, k) for k in feet)]
            group = [k for k in group if k in feet or (not k.startswith(("tool_stand_", "tool_rack_")) and any(
                (np.asarray(built.poses[k]["pos"][:2]) >= lo_[:2] - 0.02).all() and (np.asarray(built.poses[k]["pos"][:2]) <= hi_[:2] + 0.02).all() for lo_, hi_ in fb))]
        if Tz is None and feet:                                          # a set whose own zone has no bench in this room: its bench top at the asked station's
            Tz = _zone_at(scene, room, zone, station)
        if Tz is None or not feet:
            why[f"tools {station}"] = "no hand tools of this zone in the build scene" if not feet else "zone has no room bench"
            continue
        rects = []
        for k in feet:
            cs = [np.asarray(Tz.p(p))[:2] for p in _corners(built, k)]
            rects.append((np.min(cs, axis=0), np.max(cs, axis=0)))
        from . import atr_unit as ATR

        if station == ATR.IID and ATR.on():                              # HOST2_ATR_SAMPLE: the large spoon behind the rack would stand in the gas chromatograph: it stays where it was
            group = [k for k in group if not k.startswith("tool_spoon")]
        name = f"tools {zone}:{part}" if many else f"tools {zone}"
        out.setdefault(station, {})[name] = Thing(name, Tz, group, rects, [np.asarray(Tz.p(built.poses[k]["pos"])) for k in ([g for g in group if g not in feet] if part else feet)], {}, on[0], on[1], "back", None, on[2])
    return out, why


def _zone_at(scene, room, zone, station):
    """The build zone's bench top at another station of the room (place.zone_pad_anchors puts it at the zone's own)."""
    from . import place as P

    r2 = copy.copy(room)
    r2.stations_tab = dict(room.stations_tab, zone_pads={zone: station})
    return P.zone_pad_anchors(scene, r2).get(zone)


def fit(built, scene, room, A, anchor_of, adapter_name, uses, tool_stations=None) -> dict:
    """-> {build entry: T}; A['pad_T'] gets {place / slot key: T}; STATE['record'] the record."""
    from matterix_tasks.chemlab_embodied import stations as ST

    from . import carrier as C
    from . import hood as H
    from . import nav as N
    from . import place as P
    from . import vary as VY
    from .tables import aabb_of

    STATE["boxes"], STATE["decks"], STATE["today"], rec = [], [], [], {}
    STATE["record"] = rec
    model, side = P._reach_model(adapter_name), side_reach(adapter_name)
    occ = N.Occupancy(room)
    ad = model[0] if model else None
    fp = ad.footprint_m(None) if ad is not None and hasattr(ad, "footprint_m") else None
    r = (max(-fp[2], fp[3]) + 0.03) if fp else 0.35
    here = N.stations_for_body(room, occ, ad, r, fp) if ad is not None else {}
    things, why = _things(built, scene, room, A, anchor_of, uses, tool_stations or {}, here)
    if A.get("room_spots") and not getattr(scene, "_room_spots", False) and hasattr(scene, "extra_candidates"):       # where() knows these places
        scene._room_spots, _ec = True, scene.extra_candidates
        scene.extra_candidates = lambda cid, _o=_ec, _s=A["room_spots"]: list(_o(cid)) + list(_s.get(cid) or [])
    rec["not_fitted"] = why
    off = np.asarray(P.ROOM_OFFSET, float)
    dress = set(room.stage_children("Dressing"))
    solid, item_of = [], {}                           # the room's own instruments, storage units and props
    for it in room.layout.get("items") or []:
        if it.get("kind") in ("inst", "sto") or (it.get("kind") == "prop" and it.get("name") not in dress):
            lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
            solid.append((it.get("name"), np.asarray(lo, float) + off, np.asarray(hi, float) + off))
            item_of[it.get("name")] = it

    def in_a_part(name, a, b, zt):
        """12-22 (caps): a place named by hand inside the box round a whole instrument: do the instrument's own collision shapes stand there, up to 0.25 m above the place?
        (The Mya 4's box holds free deck beside its front panel.)  Without shapes: yes, as the box says."""
        it = item_of[name]
        try:
            ps = asset_parts(it["usd"]) if it.get("usd") else []
        except Exception:  # noqa: BLE001
            ps = []
        for lo, hi in ps:
            l, h = (np.asarray(x, float) + off for x in aabb_of(it["M"], lo, hi))
            if all(a[i] < h[i] + MARGIN_M and b[i] > l[i] - MARGIN_M for i in (0, 1)) and l[2] < zt + 0.25 and h[2] > zt - 0.02:
                return True
        return not ps
    tops = []                                         # its work surfaces
    for c in room.colliders:
        if c.get("category") == "bench" and c["hi"][2] < 1.3:
            tops.append((np.asarray(c["lo"], float) + off, np.asarray(c["hi"], float) + off))
    if not tops:
        for it in room.layout.get("items") or []:
            if it.get("kind") in ("bench", "table"):
                lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
                if hi[2] < 1.3:
                    tops.append((np.asarray(lo, float) + off, np.asarray(hi, float) + off))
    own = []                                          # the lab task's own bottles that stand on the room's benches (their record's pose)
    cid_of = dict(getattr(scene, "cid_of", {}) or {})
    l6 = P.STATE.get("l6_location") or {}
    own_pad = {c for c, key, *_ in uses if str(key).split(":")[0].endswith("_pad") and key == f"{(l6.get(c) or {}).get('place')}:{(l6.get(c) or {}).get('position')}"}      # 12-22: a
    #                                                   bottle set out on a pad at the start (record_shift brings it there) is not in that pad's way
    for cid in ({c for c, *_ in uses} | set((getattr(scene, "containers", {}) or {}))) - own_pad:
        b = room.stage_poses([f"/World/L6/Labware/{cid}"]).get(f"/World/L6/Labware/{cid}") if cid in A["records"] else None
        if b is not None:
            k = (getattr(scene, "containers", {}) or {}).get(cid, cid)
            cs = _corners(built, k) if k in built.poses and built.poses[k].get("pos") is not None else []
            h = max([max(abs(c[0] - built.poses[k]["pos"][0]), abs(c[1] - built.poses[k]["pos"][1])) for c in cs] or [0.05])
            p = np.asarray(b[0], float) + off + P.record_shift(cid)
            own.append((p[:2] - h, p[:2] + h, float(p[2])))
    placed = []                                       # [(lo xy, hi xy, z)] of everything fitted so far, all stations
    asked = [None]                                    # 12-22: inventory field arrange {station: {"shift": m, "cut": m, "at": {thing: [x, y] or [x, y, turn deg]}}}: places named by hand (a person
                                                      # tidied the bench); they pass the same checks as found ones, else the search runs and the record says why

    def frame_at(st, du):
        ln = here.get(st)
        if ln is None or model is None:
            return None
        d = ln["direction_xy"]
        ln = {k: v for k, v in ln.items() if k != "turn_clear"}          # the standing pose itself is asked for, not where the walk turns
        l2 = dict(ln, origin_xy=(ln["origin_xy"][0] + du * d[0], ln["origin_xy"][1] + du * d[1]))
        app, av = N.approach_at(occ, ad, l2, 0.0, r, fp)
        if app is None or av is None or av > ad.v_default + 1e-9:
            return None
        return ad.frame_from_front(l2["origin_xy"][0], l2["origin_xy"][1], 0.0, ad.v_default, ln["facing_yaw"], ln["direction_xy"]), ln["facing_yaw"], l2

    level = [0]                                       # 0: the measured limits per lateral cell; 1: also the envelope lab 1's pads are fitted with (largest value,
                                                      # |lateral| < 0.30 m); 2: as 1, the hand-tool set without the reach condition

    def in_reach(fr, q):
        if side is None or (level[0] >= 1 and P._in_reach(model, fr[0], fr[1], q)):
            return P._in_reach(model, fr[0], fr[1], q)
        c, s = math.cos(fr[1]), math.sin(fr[1])
        d = (q[0] - fr[0][0], q[1] - fr[0][1])
        ahead, lat = d[0] * c + d[1] * s - model[3], abs(-d[0] * s + d[1] * c)
        row = side.get(round(math.floor(float(q[2]) / 0.05 + 1e-9) * 0.05, 2))
        if row is None or lat >= row[0][-1]:
            return False
        lim = row[1][next(i for i in range(len(row[0]) - 1) if row[0][i] <= lat < row[0][i + 1])]
        return lim is not None and ahead <= lim

    def top_at(near, xy):
        zs = [hi[2] for lo, hi in near if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]]
        return max(zs) if zs else None

    def ok(t, d, fr, near_top, near_solid, taken):
        """(None, dz) when the thing shifted by d (xy) stands free and in reach, else (why, None)."""
        dz = 0.0
        if t.surface:
            zs = []
            for lo, hi in t.rects:
                for x, y in itertools.product((lo[0], (lo[0] + hi[0]) / 2, hi[0]), (lo[1], (lo[1] + hi[1]) / 2, hi[1])):
                    z = top_at(near_top, (x + d[0], y + d[1]))
                    if z is None:
                        return "off the room surface", None
                    zs.append(z)
            if max(zs) - min(zs) > 0.004:
                return "over a step between two surfaces", None
            dz = min(zs) - (t.base.p((0.0, 0.0, float(ST.BENCH_TOP_M if t.z_ref is None else t.z_ref)))[2])
        elif t.region is not None and any(lo[0] + d[0] < t.region[0][0] or lo[1] + d[1] < t.region[0][1] or hi[0] + d[0] > t.region[1][0]
                                          or hi[1] + d[1] > t.region[1][1] for lo, hi in t.rects):
            return "off the enclosure's deck", None
        for s in t.seats if not (level[0] >= 2 and t.name.startswith("tools ")) else ():
            if fr is not None and not in_reach(fr, (s[0] + d[0], s[1] + d[1], s[2] + dz)):
                return "outside the reach box from the station's standing pose", None
        zt = (t.z0 if t.z0 is not None else 0.9) + dz
        for lo, hi in t.rects:
            a, b = (lo[0] + d[0], lo[1] + d[1]), (hi[0] + d[0], hi[1] + d[1])
            for name, l, h in near_solid:
                if name != t.host and a[0] < h[0] + MARGIN_M and b[0] > l[0] - MARGIN_M and a[1] < h[1] + MARGIN_M and b[1] > l[1] - MARGIN_M and l[2] - 0.02 <= zt + 0.02 <= h[2] \
                        and (asked[0] is None or in_a_part(name, a, b, zt)):
                    return f"in {name}", None
            for l, h, z in taken:
                if abs(z - zt) < 0.25 and a[0] < h[0] + GAP_M - 1e-6 and b[0] > l[0] - GAP_M + 1e-6 and a[1] < h[1] + GAP_M - 1e-6 and b[1] > l[1] - GAP_M + 1e-6:
                    return "on another thing", None
        return None, dz

    def solve(st, ts, fr, order):
        ln = fr[2] if fr is not None else here.get(st)
        ox, oy = ln["origin_xy"]
        dirx, fwd = np.asarray(ln["direction_xy"], float), np.array([math.cos(ln["facing_yaw"]), math.sin(ln["facing_yaw"])])
        c0 = np.array([ox, oy]) + 0.4 * fwd
        near_top = [b for b in tops if b[0][0] - 2 < c0[0] < b[1][0] + 2 and b[0][1] - 2 < c0[1] < b[1][1] + 2]
        near_solid = [b for b in solid if b[1][0] - 2 < c0[0] < b[2][0] + 2 and b[1][1] - 2 < c0[1] < b[2][1] + 2]
        taken = [x for x in placed + own if abs((x[0][0] + x[1][0]) / 2 - c0[0]) < 2 and abs((x[0][1] + x[1][1]) / 2 - c0[1]) < 2]
        got, total = {}, 0.0
        for t in order:
            if asked[0] is not None:
                cen = np.mean([(lo + hi) / 2 for lo, hi in t.rects], axis=0)
                q = np.asarray(asked[0].get(t.name, cen), float)
                if len(q) > 2 and q[2]:                                    # 12-22 (picks): [x, y, turn]: also turned about its middle, degrees counterclockwise from above
                    o_ = {"origin_xy": cen, "facing_yaw": 0.0}             # (a person turns a pipette stand until the pipette in use is in front)
                    t = t.turned(o_, dict(o_, facing_yaw=math.radians(q[2])), why=f"; turned {q[2]:g} deg about its middle")
                d = q[:2] - cen
                w0, dz = ok(t, d, fr, near_top, near_solid, taken)
                by = 0.0
                if w0 is not None and w0.startswith("outside the reach box") and os.environ.get("HOST2_ARRANGE_NEARER", "0") == "1":      # 12-23: the places were named for the
                    side_ = dirx * (np.sign((np.array([ox, oy]) - q[:2]) @ dirx) or 1.0)        # reach of one body: for one that comes short, the nearest free place toward where it stands
                    for by, x, y in sorted((math.hypot(x, y), x, y) for x in np.arange(0.0, NEARER_M + 1e-9, 0.005) for y in np.arange(0.0, NEARER_M + 1e-9, 0.005)):
                        w0, dz = ok(t, d - x * fwd + y * side_, fr, near_top, near_solid, taken)
                        if w0 is None:
                            d = d - x * fwd + y * side_
                            break
                    else:
                        w0 = "outside the reach box from the station's standing pose"
                if w0 is not None:
                    return None, (t.name, w0)
                got[t.name] = (t, np.array([d[0], d[1], dz]), "named by the inventory" + (f", {1e3 * by:.0f} mm nearer for this body's reach" if by else ""))
                taken += [(lo + d, hi + d, (t.z0 if t.z0 is not None else 0.9) + dz) for lo, hi in t.rects]
                continue
            w0, dz = ok(t, (0.0, 0.0), fr, near_top, near_solid, taken)
            cen = np.mean([(lo + hi) / 2 for lo, hi in t.rects], axis=0)
            d = np.zeros(2) if w0 is None and t.home is None and t.prefer == "near" else None
            if d is None:
                best = None
                for u, v in itertools.product(np.arange(-0.60, 0.6001, STEP_M), np.arange(0.05, 0.7001, STEP_M)):
                    p = np.array([ox, oy]) + u * dirx + v * fwd
                    dd = p - cen
                    if t.home is not None:
                        cost = math.hypot(u - t.home[0], v - t.home[1])          # where the build has it, seen from the robot
                    elif t.prefer == "near":
                        cost = float(np.hypot(*dd))
                    elif t.prefer == "front":
                        cost = 0.5 * math.hypot(u, v - 0.35)                     # a stand beside an instrument: in front of the robot
                    else:
                        cost = (0.2 + abs(FRONT_ROW_V_M - v) if v < FRONT_ROW_V_M - 0.15 else 0.0) + 0.3 * abs(u) + 0.2 * max(0.0, v - FRONT_ROW_V_M)
                    if best is not None and cost >= best[0] - 1e-9:
                        continue
                    w, z = ok(t, dd, fr, near_top, near_solid, taken)
                    if w is None:
                        best = (cost, dd, z)
                if best is None:
                    return None, (t.name, w0)
                d, dz = best[1], best[2]
                total += best[0]
            got[t.name] = (t, np.array([d[0], d[1], dz]), w0)
            taken += [(lo + d[:2], hi + d[:2], (t.z0 if t.z0 is not None else 0.9) + dz) for lo, hi in t.rects]
        return got, total

    def varied(st, got, fr):
        """vary.shift with this packer's own checks: -> (got with the new places, {thing: (dx, dy)})."""
        ln, near_ = fr[2] if fr is not None else here.get(st), 2.0
        along = np.asarray(ln["direction_xy"], float)
        fwd = np.array([math.cos(ln["facing_yaw"]), math.sin(ln["facing_yaw"])])
        c0 = np.asarray(ln["origin_xy"], float) + 0.4 * fwd
        nigh = lambda lo, hi: abs((lo[0] + hi[0]) / 2 - c0[0]) < near_ and abs((lo[1] + hi[1]) / 2 - c0[1]) < near_  # noqa: E731
        near_top = [b for b in tops if b[0][0] - 2 < c0[0] < b[1][0] + 2 and b[0][1] - 2 < c0[1] < b[1][1] + 2]
        near_solid = [b for b in solid if b[1][0] - 2 < c0[0] < b[2][0] + 2 and b[1][1] - 2 < c0[1] < b[2][1] + 2]
        names = [n for n in got if n.startswith(VY.MOVES)]
        rects = lambda n, at: [(lo + got[n][1][:2] + at.get(n, (0.0, 0.0)), hi + got[n][1][:2] + at.get(n, (0.0, 0.0))) for lo, hi in got[n][0].rects]  # noqa: E731
        z_of = {n: (t.z0 if t.z0 is not None else 0.9) + float(d[2]) for n, (t, d, _w) in got.items()}
        fixed = [(lo, hi, z) for lo, hi, z in placed + own if nigh(lo, hi)]
        gone = STATE["today"] and [b for _n, b in STATE["today"]] or []
        gone = gone + [([lo[0] - GAP_M, lo[1] - GAP_M, z_of[n] - 0.05], [hi[0] + GAP_M, hi[1] + GAP_M, z_of[n] + 0.35]) for n in got for lo, hi in rects(n, {})]
        loose = [(f"loose {n}", lo, hi) for n, lo, hi in P.loose_things(room, A) if nigh(lo, hi) and not any(all(lo[i] <= b[1][i] and hi[i] >= b[0][i] for i in range(3)) for b in gone)]

        def ok_(n, d, at):
            t, d0, _w = got[n]
            taken = fixed + [(lo, hi, z_of[m]) for m in got if m != n for lo, hi in rects(m, at)] + [(lo[:2], hi[:2], z_of[n]) for _n, lo, hi in loose if lo[2] < z_of[n] + 0.25 and hi[2] > z_of[n] - 0.02]
            w, dz = ok(t, d0[:2] + d, fr, near_top, near_solid, taken)
            return w is None and abs(dz - float(d0[2])) < 0.0005

        def room_(n, d, at):
            z, out_ = z_of[n], {}
            for a in rects(n, dict(at, **{n: d})):
                for m, lo, hi in near_solid + loose:
                    if m != got[n][0].host and lo[2] - 0.02 <= z + 0.25 and hi[2] >= z + 0.02:
                        out_[m] = min(out_.get(m, 9.0), VY.gap(a, (lo, hi)))
                for i, (lo, hi, z2) in enumerate(fixed):
                    if abs(z2 - z) < 0.25:
                        out_[i] = min(out_.get(i, 9.0), VY.gap(a, (lo, hi)))
                for m in got:
                    if m != n and abs(z_of[m] - z) < 0.25:
                        for b in rects(m, at):
                            out_[m] = min(out_.get(m, 9.0), VY.gap(a, b))
            return out_
        at = VY.shift(VY.rng(VY.STATE["seed"], "bench", st), names, ok_, room_, along, fwd)
        for n, d in at.items():
            t = got[n][0]
            VY.STATE["places"].update({k: d for k in t.keys})
            VY.STATE["entries"].update({e: d for e in t.entries})
        VY.STATE["record"][st] = {n: [round(1e3 * float(c), 1) for c in d] for n, d in at.items()}
        return {n: (t, np.array([d[0] + at.get(n, (0, 0))[0], d[1] + at.get(n, (0, 0))[1], d[2]]), w if n not in at or at[n] == (0.0, 0.0) else (w or "varied")) for n, (t, d, w) in got.items()}, at

    def search(st, ts, orders, frames, levels=(0, 1, 2)):
        """((station shift, arrangement, cost), what failed last) of the cheapest arrangement at this station's line."""
        hit = last = None
        for level[0] in levels:
            for du, fr in frames:
                if fr is None and model is not None:
                    continue
                if hit is not None and SHIFT_COST * abs(du) >= hit[2]:
                    break                                         # no further shift can be better
                for o in orders:
                    got, x = solve(st, ts, fr, o)
                    if got is None:
                        last = x
                    elif hit is None or x + SHIFT_COST * abs(du) < hit[2] - 1e-9:
                        hit = (du, got, x + SHIFT_COST * abs(du))
            if hit is not None:
                break
        return hit, last

    def free_area(st):
        """Free work surface (m2) in front of the station's line, within the arms' width, over the shifts tried."""
        ln, n = here[st], 0
        o_, d_ = np.asarray(ln["origin_xy"], float), np.asarray(ln["direction_xy"], float)
        f_ = np.array([math.cos(ln["facing_yaw"]), math.sin(ln["facing_yaw"])])
        for u, v in itertools.product(np.arange(-1.5, 1.501, 0.05), np.arange(0.08, 0.56, 0.05)):
            p = o_ + u * d_ + v * f_
            z = top_at(tops, p)
            n += z is not None and z > 0.8 and not any(l[0] - MARGIN_M < p[0] < h[0] + MARGIN_M and l[1] - MARGIN_M < p[1] < h[1] + MARGIN_M and l[2] - 0.02 <= z + 0.02 <= h[2]
                                                       for _n, l, h in solid) and not any(l[0] < p[0] < h[0] and l[1] < p[1] < h[1] for l, h, _z in placed + own)
        return n * 0.0025

    out = dict(A.get("seat_T") or {})
    for st, ts in sorted(things.items(), key=lambda kv: -sum(t.area for t in kv[1].values())):
        L = list(ts.values())
        orders = [sorted(L, key=lambda t: (t.prefer == "back", abs(t.home[0]) if t.home else 0.0, -t.area)),      # the pads as the build has them,
                  sorted(L, key=lambda t: -t.area),                                                               # then the large things around them;
                  sorted(L, key=lambda t: (t.name.split()[0] != "tools", -t.area))]                               # else the large things first
        if here.get(st) is None and model is not None:
            rec[st] = {"fixed": False, "why_not": "the station has no line in this room"}
            continue
        frames = [(du, frame_at(st, du)) for du in STATION_DU_M]
        want, hit = ((C.STATE.get("inv") or {}).get("arrange") or {}).get(st), None
        packed, line_of, ln0 = None, None, here.get(st)
        if want:
            cut, L2, whole = float(want.get("cut") or 0.0), [], H.floors(built, A)
            if want.get("line_of") in here and all(t.surface for t in L):      # 12-22: "line_of": the station whose bench line it takes (as the search below does when
                line_of, here[st] = want["line_of"], dict(here[want["line_of"]])   # its own bench has no room); the places are given on that bench
            for t in L:
                t = copy.copy(t) if line_of is None else t.turned(ln0, here[st])
                if t.region is not None and t.host in whole:           # the depth of the enclosure's whole work floor (not only of the build's pad rows)
                    t.region = (np.minimum(t.region[0], whole[t.host][0]), np.maximum(t.region[1], whole[t.host][1]))
                t.rects = [(lo + cut, hi - cut) for lo, hi in t.rects] if t.name.startswith("pad ") else t.rects
                L2.append(t)
            asked[0] = want["at"]
            hit, last = search(st, ts, [L2], [(float(want.get("shift") or 0.0), frame_at(st, float(want.get("shift") or 0.0)))])
            asked[0] = None
            if hit is None:
                rec.setdefault("arrange_refused", {})[st] = [str(c)[:160] for c in (last or ("the body cannot stand there", ""))]
                line_of, here[st] = None, ln0
        if hit is None:
            hit, last = search(st, ts, orders, frames)
        if hit is None and model is not None and st.startswith("pads_") and all(t.surface for t in L):        # no room at the zone's own bench: the nearest bench
            ln0, need = here[st], 1.15 * sum(t.area for t in L)                                              # line of the room (another station's) that has it
            near_ = sorted((math.dist(l2["origin_xy"], ln0["origin_xy"]), n2) for n2, l2 in here.items() if l2 and n2 != st)
            for dist, n2 in near_:
                if dist > ELSEWHERE_M:
                    break
                here[st] = dict(here[n2])
                if free_area(st) < need:
                    continue
                moved = {id(t): t.turned(ln0, here[st]) for t in L}
                fr2 = [(du, frame_at(st, du)) for du in STATION_DU_M]
                hit, _last = search(st, ts, [[moved[id(t)] for t in o] for o in orders], fr2, levels=(0, 1))
                if hit is not None:
                    line_of = n2
                    break
            else:
                n2 = None
            if hit is None:
                here[st] = ln0
        fl = H.floors(built, A) if model is not None and len({t.host for t in L}) == 1 and L[0].host else {}
        if L[0].host in fl:                                       # 12-22: all of it in one enclosure
            host, rg = L[0].host, fl[L[0].host]                   # its whole work floor (a region: the depth of the build's own pad rows)
            near = [(lo[:2], hi[:2]) for n_, lo, hi in solid if n_ != host and lo[2] < 1.3 and hi[2] > 0.92 and lo[0] < rg[1][0] and hi[0] > rg[0][0]
                    and lo[1] < rg[1][1] and hi[1] > rg[0][1]]
            STATE.setdefault("decks", []).append((host, rg, near))
            if hit is None:                                       # the build's spacing does not fit between the instruments in it: closer (room/hood.py)
                g, last = H.pack([{"name": t.name, "rect": (np.min([r[0] for r in t.rects], axis=0), np.max([r[1] for r in t.rects], axis=0)), "seats": t.seats, "pad": t.name.startswith("pad "), "back": t.name.startswith("tools ")} for t in L], rg, near, [],
                                 dict(frames).get, [("largest reach", lambda f, q: P._in_reach(model, f[0], f[1], q))], [d_ for d_, f_ in frames if f_ is not None and abs(d_) <= 0.6])
                if g is not None:
                    hit = (g["du"], {t.name: (t, np.append(g["at"][t.name], 0.0), "no arrangement at the build's spacing") for t in L}, 0.0)
                    packed = {"pad_square_m": round(2 * (P.PAD_HALF_M - g["cut"]), 3), "gap_m": g["gap"], "reach": g["reach"]}
        if hit is None:
            rec[st] = {"fixed": False, "why_not": f"no arrangement of {[t.name for t in L]} free on this surface and in reach (last: {last})"}
            continue
        du, got, cost = hit
        moved_, today_ = {}, {n_: np.asarray(d_[:2], float) for n_, (_t, d_, _w) in got.items()}
        if VY.packs():                                            # (HOST2_VARY=2 and a seed): the same things a little elsewhere on this bench
            asked[0] = want["at"] if want and st not in (rec.get("arrange_refused") or {}) else None
            got, moved_ = varied(st, got, dict(frames).get(du) or frame_at(st, du))
            asked[0] = None
        base_du = float((here.get(st) or {}).get("u0_shift_m") or 0.0)
        if line_of is not None:
            N.STATION_U0[st] = (line_of, round(base_du + du, 4))
        elif du:
            N.STATION_U0[st] = round(base_du + du, 4)
        rec[st] = {**({"at_line_of": line_of, "from_its_own_m": round(math.dist(ln0["origin_xy"], here[st]["origin_xy"]), 2)} if line_of else {}), "station_shift_m": du, "cost": round(cost, 3), "reach_level": level[0], "things": {}, **({"packed": packed} if packed else {})}
        for name, (t, d, w0) in got.items():
            T2 = t.base if w0 is None and float(np.abs(np.asarray(d)).max()) < 1e-6 else P.T(t.base.R, t.base.t + d, (t.base.why or "") + f"; {name} fitted at {st}: {d[0]:+.3f} {d[1]:+.3f} {d[2]:+.3f} m ({w0 or 'height'} before)")
            if T2 is t.base:
                T2 = P.T(t.base.R, t.base.t, (t.base.why or "") + f"; {name} as the base transform puts it")
            for e in t.entries:
                out[e] = T2
            for key in t.keys:
                A.setdefault("pad_T", {})[key] = T2
            for lo, hi in t.rects:
                z = (t.z0 if t.z0 is not None else 0.9) + d[2]
                placed.append((lo + d[:2], hi + d[:2], z))
                STATE["boxes"].append(([lo[0] + d[0] - GAP_M, lo[1] + d[1] - GAP_M, z - 0.05], [hi[0] + d[0] + GAP_M, hi[1] + d[1] + GAP_M, z + 0.35]))
                if moved_:                                         # what the room clears away for the things is what it clears for today's places: the same room for every seed
                    e_ = today_[name] - d[:2]
                    STATE["today"].append((STATE["boxes"][-1], [[c_ + (e_[i_] if i_ < 2 else 0.0) for i_, c_ in enumerate(b_)] for b_ in STATE["boxes"][-1]]))
            rec[st]["things"][name] = {"at": [[round(float(c), 3) for c in s + d] for s in t.seats][:6], "was": w0, "keys": sorted(t.keys)}
    return out


def boxes_as_written() -> list:
    """STATE["boxes"], a thing that stands elsewhere by its seed (vary.py) where the room file has it."""
    was = {id(b): w for b, w in STATE.get("today") or []}
    return [was.get(id(b), b) for b in STATE["boxes"]]


def clear_of(k, built, T_, boxes=None) -> bool:
    """A leftover pad (not used by the task) at its base transform overlaps nothing that was fitted."""
    cs = [np.asarray(T_.p(p))[:2] for p in _corners(built, k)]
    lo, hi = np.min(cs, axis=0), np.max(cs, axis=0)
    return not any(lo[0] < h[0] and hi[0] > l[0] and lo[1] < h[1] and hi[1] > l[1] for l, h in (STATE["boxes"] if boxes is None else boxes))


def leftovers(built, A, single, fitted, zone_and_pos) -> set:
    """Zone pads and tool sets the task does not use that would overlap a fitted thing: parked (a whole tool set or none of it)."""
    from . import place as P

    drop = set()
    for k, pe in built.poses.items():
        if k in fitted or pe.get("pos") is None:
            continue
        z, pos = zone_and_pos(k)
        if k.startswith("tool_") and k in single:
            if k.startswith(("tool_stand_", "tool_rack_")) and not clear_of(k, built, single[k]):
                drop |= {e for e in single if e.startswith("tool_") and e.endswith(k[k.rindex("_"):])}
        elif k.startswith("pad_") and (k in single or (z in A["zone_pads"] and P.on_zone_bench(z, pos))):
            if not clear_of(k, built, single.get(k) or A["zone_pads"][z]):
                drop.add(k)
    if STATE.get("decks"):                                # 12-22: unused things of an enclosure that would stand in an instrument / a fitted thing
        from . import hood as H

        boxes = [(np.asarray(l)[:2] + GAP_M, np.asarray(h)[:2] - GAP_M) for l, h in STATE["boxes"]]
        for host, rg, near in STATE["decks"]:
            Tu = next((T_ for n, _p, T_ in A["units"].values() if n == host), None)
            if Tu is not None:
                drop |= H.unused(built, A["scene"], A, fitted, Tu, rg, near, boxes, _corners)
    return drop - set(fitted)
