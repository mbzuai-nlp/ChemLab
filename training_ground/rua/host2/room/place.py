"""The room in the scene (HOST2_SCENE=room:<lab>): called by rua/host2/scene.py's apply_to_built wrapper, after the build's own parts.

What the build makes for a task (its EmbodiedScene: the task's instruments, storage furniture, containers, pads, benches, with every rule
the build attaches to them, and the world places / targets its where() and judges read) stays exactly the build's - same cfgs, same
semantics, same rule code.  Only WHERE it stands changes, by one rigid transform per anchor:

  anchor = a hosted instrument            -> the room unit that is that instrument (station table instruments map)
         = a hosted storage furniture      -> the room unit that holds its place (inventory placement view_hosts)
         = a zone station of the build     -> the anchor of the zone's defining instrument (fume_hood: the hood) or of the instrument the
                                              room's zone pads stand beside, when hosted; else none (parked, see below)
  T(anchor) = room pose of the unit (the composed room stage) x build pose^-1

  every built entry takes its anchor's T: instruments / furniture their own; a container that is an inventory record of the room stands
  exactly where the room's own body of that record stands (stage pose); any other container and its cap ride the anchor of the place it
  starts at; pads / rings / clamps / racks ride their station's anchor; the build's benches (and their solid stand-ins) and anything
  whose anchor has no room unit are parked off the room (PARK_OFF_M beyond its box) - the room's own benches carry the units.
  The targets (the world places where() and the judges read: rest point, holder yaw, item rotation, grip points) and the build's slot
  table get the same T as the place they belong to, so the build's own where() answers in the room.

The room stage is loaded whole into the env as one static asset (its rigid bodies and articulations simulated by PhysX as in the
stage); the room's own copies of the units / records the build hosts are deactivated (no double body).  The room's runtime rules
(l6_runtime.py of the lab, unchanged: rockers, motors, door seals, contact follow) are connected to the simulation at the body swap.
"""
from __future__ import annotations

import importlib.util
import copy
import json
import math
import os
import time

from pathlib import Path

import numpy as np

ROOM_KEY = "l6_room"
ROOM_PRIM = "{ENV_REGEX_NS}/L6Room"
PARK_OFF_M = 12          # parked entries: this far beyond the room box (+y side), keeping their layout among themselves
FOOT_MARGIN_M = 0.05     # a build entry riding a unit's anchor stays only on that unit's room footprint (+ this margin), else parked
ROOM_OFFSET = (0.0, 0.0, 0.0)   # the room in the env at its own frame: its physfix root joints anchor cabinets to WORLD points (a shifted room would be snapped back)
DEFINING = {"fume_hood": "esco_efa5uduvw", "glovebox": "inert_purelab_he_2gb"}     # the room generator's rule (robot_stations.py)
STATE = {"anchors": {}, "report": None, "hook": None, "deactivated": [], "room": None, "lab": None}


# ------------------------------------------------------------------------------------------------ rigid transforms (xyzw quaternions)
def q2R(q):
    x, y, z, w = (float(c) for c in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R2q(R):
    R = np.asarray(R, float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q = q / np.linalg.norm(q)
    return tuple(float(c) for c in (q if q[3] >= 0 else -q))


class T:
    """A rigid transform p -> R p + t."""

    def __init__(self, R=None, t=None, why=""):
        self.R = np.eye(3) if R is None else np.asarray(R, float)
        self.t = np.zeros(3) if t is None else np.asarray(t, float)
        self.why = why

    @staticmethod
    def between(pose_from, pose_to, why=""):
        """The transform that takes a body standing at pose_from to pose_to (poses = (pos, quat xyzw))."""
        Rf, Rt = q2R(pose_from[1]), q2R(pose_to[1])
        R = Rt @ Rf.T
        return T(R, np.asarray(pose_to[0], float) - R @ np.asarray(pose_from[0], float), why)

    def p(self, v):
        return tuple(float(c) for c in (self.R @ np.asarray(v, float)[:3] + self.t))

    def v(self, v):
        v = np.asarray(v, float)
        if len(v) == 2:
            return tuple(float(c) for c in (self.R @ np.array([v[0], v[1], 0.0]))[:2])
        return tuple(float(c) for c in (self.R @ v))

    def q(self, q):
        return R2q(self.R @ q2R(q))

    def yaw(self):
        return math.atan2(self.R[1, 0], self.R[0, 0])

    def info(self):
        return {"dxyz": [round(float(c), 4) for c in self.t], "yaw_deg": round(math.degrees(self.yaw()), 3), "why": self.why}


# ------------------------------------------------------------------------------------------------ anchors
def record_shift(cid) -> np.ndarray:
    """12-22: inventory field record_shift {container: [dx, dy] m}: a bottle of the room's record stands that much off its recorded spot.
 a third number: its height too (a bottle in daily use stands on the bench in front of its shelf, not on the upper board)."""
    from . import carrier as _Cr

    d = ((_Cr.STATE.get("inv") or {}).get("record_shift") or {}).get(cid) or (0.0, 0.0)
    if isinstance(d, dict):                             # 12-23: {"env": "HOST2_X", "by": [dx, dy(dz)]}: only while that setting is on (unset or 0 = where it stood)
        d = (d.get("by") or (0.0, 0.0)) if os.environ.get(str(d.get("env")), "0").strip() not in ("", "0") else (0.0, 0.0)
    return np.array([float(d[0]), float(d[1]), float(d[2]) if len(d) > 2 else 0.0])


def beside_unit(built, scene, A) -> dict:
    """12-22 (lab3): inventory field beside_unit {instrument: [dx, dy] m in the room's axes}: the tongs (and their rest) that the build stands beside that instrument
    stand beside it in the room too, moved by dx, dy (a rest that would hang over the bench's edge).  Without it they go with the zone's tool set, as far from it as in
    the build's row (the muffle furnace's tongs: 14 m, outside the room).  -> {build entry: T}"""
    from . import carrier as _Cr

    out, asked = {}, dict((_Cr.STATE.get("inv") or {}).get("beside_unit") or {})
    for zone, tp in (getattr(scene, "tongs_places", None) or {}).items():
        iid = getattr(getattr(tp, "kit", None), "instrument", None)
        if iid in asked and iid in A["units"]:
            Tu = A["units"][iid][2]
            T_ = T(Tu.R, Tu.t + np.array([*(float(c) for c in asked[iid][:2]), 0.0]), f"tongs beside {iid} (inventory field beside_unit)")
            out.update({k: T_ for k in built.poses if k in (f"tool_tongs_rest_{zone}", f"{tp.kit.tool.scene_obj}_{zone}")})
    return out


def shifted(poses: dict) -> dict:
    """Room-stage poses in the env frame (the room stands at ROOM_OFFSET, unturned)."""
    return {k: None if v is None else (tuple(float(a) + float(b) for a, b in zip(v[0], ROOM_OFFSET)), v[1]) for k, v in poses.items()}


def _pose_of(built, k):
    p = built.poses.get(k) or {}
    if p.get("pos") is None:
        return None
    return (tuple(float(c) for c in p["pos"]), tuple(float(c) for c in (p.get("rot") or (0.0, 0.0, 0.0, 1.0))))


def _bounds(built):
    xs, ys = [], []
    for p in built.poses.values():
        q = p.get("pos")
        if q is not None and len(q) >= 2:
            xs.append(float(q[0]))
            ys.append(float(q[1]))
    return (min(xs or [0.0]), max(xs or [0.0]), min(ys or [0.0]), max(ys or [0.0]))


def open_shelves(built, room) -> list:
    """12-22: the build's furniture without joints (an open wire shelf: a rigid object, not an articulation) that a lab task's 'uses' names
    and the room has a unit of: hosted at the room's unit like the cabinets.  [] for a task without 'uses'."""
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        names = {str(u[1]).partition(":")[0] for u in json.loads(os.environ.get("HOST2_ROOM_USES") or "[]")}
        ids = {X.furniture_id(p) for p in names if p in X.PLACE_FURNITURE and room.unit_of_place(p)}
    except Exception:  # noqa: BLE001
        return []
    return [k for k in built.objects if k in ids and k not in built.articulated_assets and (built.poses.get(k) or {}).get("kind") == "storage"]


def anchors(built, scene, room) -> dict:
    """{'units': {scene name: (room unit, stage path, T)}, 'zones': {station: T or None}, 'park': T, 'records': {cid: stage body}}"""
    out = {"units": {}, "zones": {}, "records": {}, "unmapped": {}}
    want = {}
    for k in list(built.articulated_assets) + open_shelves(built, room):
        if k in ("robot",) or "robot" in k:
            continue
        unit, path = None, None
        if k in getattr(scene, "instruments", {}):
            unit = room.unit_of_instrument(k)
            path = f"/World/L6/{room.unit_kind_dir(unit) or 'Instruments'}/{unit}" if unit else None
        elif (built.poses.get(k) or {}).get("kind") == "storage":
            places = ((getattr(built, "storage", None) or {}).get(k) or {}).get("places") or []
            for pl in places:
                unit = room.unit_of_place(pl)
                if unit:
                    break
            if unit is None:
                from matterix_tasks.chemlab_embodied import crosswalk as X

                for pl, fid in ((p_, X.furniture_id(p_)) for p_ in _all_places(scene)):
                    if fid == k and room.unit_of_place(pl):
                        unit = room.unit_of_place(pl)
                        break
            path = f"/World/L6/Storage/{unit}" if unit else None
        if path:
            want[k] = (unit, path)
        else:
            out["unmapped"][k] = "no room unit for this instrument / furniture"
    poses = shifted(room.stage_poses([p for _u, p in want.values()]))
    for k, (unit, path) in want.items():
        rp, bp = poses.get(path), _pose_of(built, k)
        if rp is None or bp is None:
            out["unmapped"][k] = f"no pose ({'room ' + path if rp is None else 'build'})"
            continue
        out["units"][k] = (unit, path, T.between(bp, rp, f"{k} -> {unit}"))
    for s in getattr(scene, "lays", {}) or {}:
        cand = []
        if s in DEFINING:
            cand.append(DEFINING[s])
        zs = room.zone_station(s)
        if zs:
            _y, bu = room.facing_yaw(zs)
            if bu:
                cand += [iid for iid, u in ((i, room.unit_of_instrument(i)) for i in getattr(scene, "instruments", {})) if u == bu]
        cand += list(getattr(scene, "instruments", {}).keys())
        hit = None
        for c in cand:
            if c in out["units"] and _zone_of_instrument(scene, c) == s:
                hit = c
                break
        out["zones"][s] = (hit, out["units"][hit][2]) if hit else (None, None)
    x0, x1, y0, y1 = (float(v) for v in (room.room_box["x"][0], room.room_box["x"][1], room.room_box["y"][0], room.room_box["y"][1]))
    bx0, _bx1, by0, _by1 = _bounds(built)
    out["park"] = T(t=(0.0, y1 + ROOM_OFFSET[1] + PARK_OFF_M - by0, 0.0), why="parked: no room unit")
    lab_bodies = set(room.stage_children("Labware"))
    for cid in getattr(scene, "containers", {}):
        if room.record(cid) or cid in lab_bodies:
            out["records"][cid] = cid                    # the room's body of an inventory record (or a waste body) is named by the id (/World/L6/Labware/<id>)
    out["zone_pads"] = zone_pad_anchors(scene, room)
    return out


def _room_top_z(room, xy):
    """Top height of the room's work surface at floor point xy (bench colliders / bench-like layout items covering it), None if none."""
    from .tables import aabb_of

    best = None
    for c in room.colliders:
        if c.get("category") == "bench" and c["lo"][0] <= xy[0] <= c["hi"][0] and c["lo"][1] <= xy[1] <= c["hi"][1] and c["hi"][2] < 1.3:
            best = max(best or 0.0, float(c["hi"][2]))
    if best is None:
        for it in room.layout.get("items") or []:
            if it.get("kind") in ("bench", "table"):
                lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
                if lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1] and hi[2] < 1.3:
                    best = max(best or 0.0, float(hi[2]))
    return best


def zone_pad_anchors(scene, room) -> dict:
    """{build zone: T}: the build's zone bench top (its robot line at stations.STATION_ORIGINS, facing +x, top BENCH_TOP_M) onto
    the room's zone-pads station of that zone (robot_stations.json zone_pads: its robot line's front edge, facing, the room's work
    surface height there).  Carries the zone's bench-top things (pads, cap pad, tool stand, racks, trays and what stands on them)."""
    from matterix_tasks.chemlab_embodied import stations as ST

    from . import nav as N

    occ = N.Occupancy(room)
    out = {}
    for z, ps in (room.stations_tab.get("zone_pads") or {}).items():
        if z not in (getattr(scene, "lays", {}) or {}) or z not in ST.STATION_ORIGINS:
            continue
        ln = N.station_line(room, occ, ps)
        if ln is None:
            continue
        yaw = float(ln["facing_yaw"])
        o = ln["origin_xy"]
        zt = _room_top_z(room, (o[0] + 0.3 * math.cos(yaw), o[1] + 0.3 * math.sin(yaw)))
        if zt is None:
            continue
        ox, oy = ST.STATION_ORIGINS[z]
        bp = ((float(ox), float(oy), float(ST.BENCH_TOP_M)), (0.0, 0.0, 0.0, 1.0))
        rp = ((o[0] + ROOM_OFFSET[0], o[1] + ROOM_OFFSET[1], zt + ROOM_OFFSET[2]), (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)))
        out[z] = T.between(bp, rp, f"zone {z} bench top -> room {ps}")
    return out


FIT_DU_M = [round(0.05 * i * sgn, 2) for i in range(0, 41) for sgn in ((1,) if i == 0 else (-1, 1))]   # 0, -0.05, 0.05, ... +-2.0
FIT_DV_M = (0.0, -0.05, -0.10, -0.15, 0.05)    # ours: shifts of a zone's bench top along / into the room's line tried when it overhangs


def _blocking(room, A):
    """Room boxes a placed zone thing must not stand in: every instrument / storage unit of the room's layout (the build's
    replacing units stand there too) and every layout prop outside the dressing; (lo, hi) in the env frame."""
    from .tables import aabb_of

    dress = set(room.stage_children("Dressing"))
    out = []
    for it in room.layout.get("items") or []:
        if it.get("kind") in ("inst", "sto") or (it.get("kind") == "prop" and it.get("name") not in dress):
            lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
            out.append((np.asarray(lo, float) + np.asarray(ROOM_OFFSET), np.asarray(hi, float) + np.asarray(ROOM_OFFSET)))
    return out


def _free_on_surface(room, q, blocking, margin=0.03):
    zt = _room_top_z(room, (q[0] - ROOM_OFFSET[0], q[1] - ROOM_OFFSET[1]))
    if zt is None or abs(zt + ROOM_OFFSET[2] - q[2]) > 0.06:
        return False
    for lo, hi in blocking:
        if lo[0] - margin <= q[0] <= hi[0] + margin and lo[1] - margin <= q[1] <= hi[1] + margin and lo[2] - 0.02 <= q[2] + 0.02 <= hi[2]:
            return False
    return True


def fit_zone_pads(built, room, A, items=()):
    """12-20: the zone's bench top is longer / deeper than the room's work surface at its station and the room has its own
    instruments there: the zone's transform is shifted along the room's line (u, then a little in depth) until the most of the
    zone's carried things (its pads, the lab task's containers on it) stand free on the room's surface at its height (fewest shifts
    first).  What still does not is parked (apply: off_room_surface)."""
    cid_of = dict(getattr(A.get("scene"), "cid_of", {}) or {})
    blocking = A.setdefault("blocking", _blocking(room, A))
    pts = {}
    for k, pe in built.poses.items():
        pos = pe.get("pos")
        if pos is None or k.startswith(("bench_", "solid_")):
            continue
        b = k[:-4] if k.endswith("_cap") else k
        for z in A["zone_pads"]:
            if on_zone_bench(z, pos) and (k.startswith(f"pad_{z}_pad_") or cid_of.get(b, b) in items):
                pts.setdefault(z, []).append(tuple(float(c) for c in pos[:3]))
    fit = {}
    for z, Tz in list(A["zone_pads"].items()):
        P_ = pts.get(z) or []
        if not P_:
            continue
        best = None
        for dv in FIT_DV_M:
            for du in FIT_DU_M:
                d = Tz.R @ np.array([dv, -du, 0.0])            # build frame: u = -y, depth = +x
                n = sum(_free_on_surface(room, np.asarray(Tz.p(p)) + d, blocking) for p in P_)
                if best is None or n > best[0]:
                    best = (n, du, dv, d)
            if best[0] == len(P_):
                break
        n, du, dv, d = best
        A["zone_pads"][z] = T(Tz.R, Tz.t + d, Tz.why + (f", shifted u {du:+.2f} m, depth {dv:+.2f} m to stand free on the room's surface" if (du or dv) else ""))
        fit[z] = {"free_on_surface": n, "of": len(P_), "du_m": du, "dv_m": dv}
    STATE["zone_fit"] = fit
    return fit


PAD_HALF_M = 0.075      # the build's placement pad is 0.15 m square (stations.PAD_PITCH_M note: '0.15 m LabUtopia placement pads')


def _pad_pitch():
    from matterix_tasks.chemlab_embodied import stations as ST

    return float(ST.PAD_PITCH_M)


def _pad_free(room, q, blocking, others, pitch):
    """A pad centred at q stands free: its centre and four corners on the room's surface at its height, clear of the room's blocking
    boxes, and its centre at least one pad pitch (the build's own pad spacing) from every other carried thing."""
    for dx in (0.0, -PAD_HALF_M, PAD_HALF_M):
        for dy in ((0.0,) if dx == 0.0 else (-PAD_HALF_M, PAD_HALF_M)):
            if not _free_on_surface(room, (q[0] + dx, q[1] + dy, q[2]), blocking):
                return False
    return all(math.hypot(q[0] - o[0], q[1] - o[1]) >= pitch - 1e-6 for o in others)


def fit_single_pads(built, room, A, items=()):
    """12-20 round 3: a zone's pad that does not stand free where its zone's bench top put it (fit_zone_pads moves the zone as a
    whole) gets a transform of its own: the zone's transform shifted along the room's line (u, then a little in depth: FIT_DU_M /
    FIT_DV_M, fewest first) to the nearest spot on the same room surface where the whole pad stands free and keeps one pad pitch from
    every other carried thing of the zone.  -> {pad entry: T}; also {target key 'place:pos': T} in A['pad_T']."""
    cid_of = dict(getattr(A.get("scene"), "cid_of", {}) or {})
    blocking = A.setdefault("blocking", _blocking(room, A))
    pitch = _pad_pitch()
    out, keys, why_not = {}, {}, {}
    # 12-21 room round 4: the room records the lab task's own containers take (the build's body stands at the record's pose) are kept
    # clear like a carried thing - the analysis tool stand had been put on ws_gc:P2 and knocked hexane_250ml_gc over at the start
    task_spots = []
    for cid in items or ():
        try:
            rec = room.record(cid)
        except Exception:  # noqa: BLE001
            rec = None
        if rec is not None and rec.get("M") is not None:
            M = np.asarray(rec["M"], float)
            task_spots.append(np.array([M[0, 3] + ROOM_OFFSET[0], M[1, 3] + ROOM_OFFSET[1], M[2, 3] + ROOM_OFFSET[2]]))
    STATE["task_record_spots"] = len(task_spots)
    for z, Tz in A["zone_pads"].items():
        placed, bad = [], []
        for k, pe in built.poses.items():
            pos = pe.get("pos")
            if pos is None or k.startswith(("bench_", "solid_")) or not on_zone_bench(z, pos):
                continue
            b = k[:-4] if k.endswith("_cap") else k
            if not (k.startswith(f"pad_{z}_pad_") or cid_of.get(b, b) in items):
                continue
            q = np.asarray(Tz.p(pos))
            if _free_on_surface(room, q, blocking):
                placed.append(q)
            elif k.startswith(f"pad_{z}_pad_"):
                bad.append((k, q))
        # 12-20 round 3 (placed before the zone's leftover pads): the zone's hand-tool set (the build's tool stand, tool rack and the tools in them: pipettes, spatulas, ...)
        # comes in as one group - the pipette / scrape verbs need it; its stand and rack bases must stand free like a pad
        from matterix_tasks.chemlab_embodied import stations as ST

        group = {k: np.asarray(pe["pos"], float) for k, pe in built.poses.items()
                 if pe.get("pos") is not None and k.startswith("tool_") and k.endswith(f"_{z}") and _on_zone_row(z, pe["pos"])}
        feet = [p_ for k, p_ in group.items() if k.startswith(("tool_stand_", "tool_rack_")) and p_[2] <= float(ST.BENCH_TOP_M) + 0.01]
        if group and feet:
            hit = None
            for dv in FIT_DV_M:
                for du in FIT_DU_M:
                    d = Tz.R @ np.array([dv, -du, 0.0])
                    if all(_pad_free(room, np.asarray(Tz.p(f)) + d, blocking, placed + task_spots, pitch) for f in feet):
                        hit = (du, dv, d)
                        break
                if hit:
                    break
            if hit is None:
                why_not[f"tools_{z}"] = "no free spot for the tool stand and rack on the zone's room surface within the shifts tried"
            else:
                du, dv, d = hit
                Tg = T(Tz.R, Tz.t + d, Tz.why + (f"; tool set shifted u {du:+.2f} m, depth {dv:+.2f} m (free spot on the same surface)"
                                                 if (du or dv) else "; tool set"))
                for k in group:
                    out[k] = Tg
                placed += [np.asarray(Tz.p(f)) + d for f in feet]
                from .. import tool_rack as _TKR                   # (HOST2_TOOL_RACK=1; else nothing): the longer rack and what stands in it slide along the bench until its whole foot is free
                e_ = _TKR.fit(lambda q_: _free_on_surface(room, q_, blocking, margin=_TKR.FOOT_MARGIN_M), placed[:len(placed) - len(feet)], task_spots, group, built.poses, Tz, d) if _TKR.here() else None
                if e_ is not None:
                    for k in e_["keys"]:
                        out[k] = T(Tz.R, Tz.t + d + e_["shift"], Tg.why + e_["why"])
                    placed += e_["feet"]
        for k, q in bad:
            hit = None
            for dv in FIT_DV_M:
                for du in FIT_DU_M:
                    d = Tz.R @ np.array([dv, -du, 0.0])
                    if _pad_free(room, q + d, blocking, placed + task_spots, pitch):
                        hit = (du, dv, d)
                        break
                if hit:
                    break
            if hit is None:
                why_not[k] = "no free spot of a whole pad on the zone's room surface within the shifts tried"
                continue
            du, dv, d = hit
            Tk = T(Tz.R, Tz.t + d, Tz.why + f"; pad {k} alone shifted u {du:+.2f} m, depth {dv:+.2f} m (free spot on the same surface)")
            out[k] = Tk
            placed.append(q + d)
            keys[f"{z}_pad:{k[len(f'pad_{z}_pad_'):]}"] = Tk
    A["pad_T"] = keys
    STATE["pad_fit"] = {"moved": {k: Tk.info() for k, Tk in out.items()}, "not_placed": why_not}
    return out


PADS = "HOST2_ROOM_PADS"        # 'place:pos,...': the zone pads the lab task puts things on / takes them from (its inventory 'pads')
PAD_DU_M = [round(0.05 * i * sgn, 2) for i in range(0, 41) for sgn in ((1,) if i == 0 else (-1, 1))]   # ours: 0, +-0.05 .. +-2.0
PAD_DV_M = tuple(round(0.05 * i * sgn, 2) for i in range(0, 11) for sgn in ((1,) if i == 0 else (-1, 1)))   # ours: 0 .. +-0.5                          # ours: depth shifts tried


def _reach_model(adapter_name):
    """(adapter, reach rows {height: max beyond the chassis front}, lateral half width, chassis front x) of a body from its own measured
    reach envelope (rua/bodies/<body>/model/reach_envelope.json, the body's file); None when the body has none."""
    try:
        from rua.host2 import bodies as B

        ad = B.get(adapter_name)
        f = Path(__file__).resolve().parents[2] / "bodies" / adapter_name / "model" / "reach_envelope.json"
        env = json.loads(f.read_text())
        rows = {round(float(x["height_m"]), 2): float(x["max_beyond_front_m"]) for x in env["rows"]}
        front = float(getattr(ad, "front_x", None) or env["chassis_front_m"])
        return ad, rows, 0.30, front          # 0.30: the envelope's own sampling box (model/reach.py: |y| < 0.30 m)
    except Exception:  # noqa: BLE001
        return None


def _in_reach(model, frame, yaw, q):
    _ad, rows, lat_max, front = model
    f, l = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
    d = (q[0] - frame[0], q[1] - frame[1])
    ahead = d[0] * f[0] + d[1] * f[1] - front
    lat = d[0] * l[0] + d[1] * l[1]
    lim = rows.get(round(math.floor(float(q[2]) / 0.05 + 1e-9) * 0.05, 2))
    return lim is not None and ahead <= lim and abs(lat) < lat_max


def fit_task_pads(built, room, A, anchor_of, adapter_name, pads, placed_xy=()):
    """12-21 round 3 (R4): every zone pad the lab task uses must stand free (its whole 0.15 m square on the room surface, clear of the
    room's instrument / storage / prop boxes other than the unit it rides, one pad pitch from every other carried thing) and inside the
    body's reach box (its own measured reach envelope) from the standing pose of its zone's pads station.  Per zone: the pads station
    stands at u 0 of its line, or - when the zone's pads cannot all be free and in reach there - at the nearest u on the same line
    where the body fits at its default standoff and they can (nav.STATION_U0, read by nav.stations_for_body); each pad that is not
    free and in reach gets its own transform, its anchor shifted (nearest first) to such a spot.  -> {pad entry: T}; A['pad_T'];
    STATE['task_pads'] the record."""
    from . import nav as N
    from .tables import aabb_of

    model = _reach_model(adapter_name)
    pitch = _pad_pitch()
    occ = N.Occupancy(room)
    ad = fp = None
    r = 0.35
    if model is not None:
        ad = model[0]
        fp = ad.footprint_m(None) if hasattr(ad, "footprint_m") else None
        r = (max(-fp[2], fp[3]) + 0.03) if fp else 0.35
    zp = room.stations_tab.get("zone_pads") or {}
    dress = set(room.stage_children("Dressing"))
    boxes = []
    for it in room.layout.get("items") or []:
        if it.get("kind") in ("inst", "sto") or (it.get("kind") == "prop" and it.get("name") not in dress):
            lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
            boxes.append((it.get("name"), np.asarray(lo, float) + np.asarray(ROOM_OFFSET), np.asarray(hi, float) + np.asarray(ROOM_OFFSET)))
    unit_of_T = {id(Tu): u for _k, (u, _p, Tu) in A["units"].items()}
    zone_T = {id(T_) for T_ in A["zone_pads"].values()}
    out, rec, placed = {}, {}, [np.asarray(p, float) for p in placed_xy]
    by_zone = {}
    for key in pads:
        place, _, pos = key.partition(":")
        zone = "fume_hood" if place == "hood_pad" else place[:-4] if place.endswith("_pad") else place
        by_zone.setdefault(zone, []).append(key)

    def free(q, host, surface, near):
        for dx in (0.0, -PAD_HALF_M, PAD_HALF_M):
            for dy in ((0.0,) if dx == 0.0 else (-PAD_HALF_M, PAD_HALF_M)):
                c = (q[0] + dx, q[1] + dy, q[2])
                if surface:
                    zt = _room_top_z(room, (c[0] - ROOM_OFFSET[0], c[1] - ROOM_OFFSET[1]))
                    if zt is None or abs(zt + ROOM_OFFSET[2] - q[2]) > 0.06:
                        return "off the room surface"
                for name, lo, hi in near:
                    if name != host and lo[0] - 0.01 <= c[0] <= hi[0] + 0.01 and lo[1] - 0.01 <= c[1] <= hi[1] + 0.01 \
                            and lo[2] - 0.02 <= q[2] + 0.02 <= hi[2]:
                        return f"in {name}"
        return None

    for zone, keys in by_zone.items():
        sname = zp.get(zone)
        ln = N.station_line(room, occ, sname) if sname else None
        items = []
        for key in keys:
            place, _, pos = key.partition(":")
            k = f"pad_{place}_{pos}"
            pe = built.poses.get(k)
            Tk = anchor_of(k) if pe is not None and pe.get("pos") is not None else None
            if Tk is None or Tk is A["park"]:
                rec[key] = {"why": "no build pad of this name" if pe is None else "pad has no room anchor"}
                continue
            q0 = np.asarray(Tk.p(np.asarray(pe["pos"], float)))
            items.append((key, k, Tk, q0, unit_of_T.get(id(Tk)), id(Tk) in zone_T or k in (STATE.get("pad_fit") or {}).get("moved", {})))
        if not items:
            continue
        c0 = np.mean([it[3] for it in items], axis=0)
        near = [b for b in boxes if b[1][0] - 3.5 < c0[0] < b[2][0] + 3.5 and b[1][1] - 3.5 < c0[1] < b[2][1] + 3.5]

        def frame_at(du):
            if ln is None or model is None:
                return None
            ox, oy = ln["origin_xy"]
            d = ln["direction_xy"]
            l2 = dict(ln, origin_xy=(ox + du * d[0], oy + du * d[1]))
            if du:
                app, av = N.approach_at(occ, ad, l2, 0.0, r, fp)
                if app is None or av is None or av > ad.v_default + 1e-9:
                    return None
            fx = ad.frame_from_front(l2["origin_xy"][0], l2["origin_xy"][1], 0.0, ad.v_default, ln["facing_yaw"], ln["direction_xy"])
            return fx, ln["facing_yaw"]

        def fit_all(fr):
            got, taken = {}, list(placed)
            for key, k, Tk, q0, host, surface in items:
                def ok(q):
                    if fr is not None and not _in_reach(model, fr[0], fr[1], q):
                        return "outside the reach box from the station's standing pose"
                    for o in taken:
                        if math.hypot(q[0] - o[0], q[1] - o[1]) < pitch - 1e-6:
                            return "within a pad pitch of another carried thing"
                    return free(q, host, surface, near)
                why0 = ok(q0)
                if why0 is None:
                    got[key] = (k, Tk, q0, None, None)
                    taken.append(q0)
                    continue
                best = None
                for dv in PAD_DV_M:
                    for du in PAD_DU_M:
                        if best is not None and abs(du) + abs(dv) >= best[0]:
                            break
                        dd = Tk.R @ np.array([dv, -du, 0.0])
                        if ok(q0 + dd) is None:
                            best = (abs(du) + abs(dv), du, dv, dd)
                            break
                if best is None:
                    return None, key, why0
                got[key] = (k, Tk, q0 + best[3], (best[1], best[2]), why0)
                taken.append(q0 + best[3])
            return got, None, None

        st_du, got, last = None, None, None
        for du_s in ([0.0] + [x for x in PAD_DU_M if x] if ln is not None else [0.0]):
            fr = frame_at(du_s)
            if fr is None and model is not None:
                continue
            got, bad, why = fit_all(fr)
            if got is not None:
                st_du = du_s
                break
            last = (bad, why)
        if got is None:
            for key, *_ in items:
                rec[key] = {"fixed": False, "why_not": f"no spot on this surface for all of the zone's pads ({last})"}
            continue
        N.STATION_U0.pop(sname, None)
        if st_du:
            N.STATION_U0[sname] = st_du
            rec[f"station {sname}"] = {"u0_shift_m": st_du, "why": "the zone's pads are not all free and in reach from u 0"}
        for key, (k, Tk, q, sh, why0) in got.items():
            placed.append(q)
            if sh is None:
                rec[key] = {"kept": [round(float(c), 3) for c in q]}
                continue
            T2 = T(Tk.R, Tk.t + (q - Tk.p(np.asarray(built.poses[k]["pos"], float))),
                   (Tk.why or "") + f"; task pad {key} shifted u {sh[0]:+.2f} m, depth {sh[1]:+.2f} m ({why0} before)")
            out[k] = T2
            A.setdefault("pad_T", {})[key] = T2
            rec[key] = {"was": why0, "to": [round(float(c), 3) for c in q]}
    STATE["task_pads"] = rec
    return out


def on_zone_bench(z, pos) -> bool:
    """A build pose on the zone's bench top (its robot line's bench, BENCH_DEPTH_M x BENCH_LENGTH_M, at or above the top)."""
    from matterix_tasks.chemlab_embodied import stations as ST

    if pos is None or z not in ST.STATION_ORIGINS:
        return False
    ox, oy = ST.STATION_ORIGINS[z]
    return (ox - 0.02 <= float(pos[0]) <= ox + ST.BENCH_DEPTH_M and abs(float(pos[1]) - oy) <= ST.BENCH_LENGTH_M / 2
            and float(pos[2]) >= ST.BENCH_TOP_M - 0.05)


def _on_zone_row(z, pos) -> bool:
    """A build pose on the zone's bench row (its robot line's bench depth, at or above the bench top, any position along the row: the
    fume hood's tool set stands on the bench beyond the hood's left side)."""
    from matterix_tasks.chemlab_embodied import stations as ST

    if pos is None or z not in ST.STATION_ORIGINS:
        return False
    ox, _oy = ST.STATION_ORIGINS[z]
    return ox - 0.02 <= float(pos[0]) <= ox + ST.BENCH_DEPTH_M and float(pos[2]) >= ST.BENCH_TOP_M - 0.05


PAD_CLEAR_M = 0.10      # the room's loose things within this (xy) of a placed zone-pad thing are taken out (deactivated); ours
ITEMS = "HOST2_ROOM_ITEMS"      # 'cid,cid,...': the lab task's containers (its inventory): of a zone's bench top only the pads and these come in
BRING = "HOST2_ROOM_BRING"      # 'cid,cid,...': containers the lab task needs whose build home is a storage unit the room has no
                                # counterpart of (e.g. the build's glassware cabinet): they stand on their zone's room bench, front row
BRING_AT = "HOST2_ROOM_BRING_AT"  # '0' = brought containers on the front-row strip (before 12-21 room round 4); default: on the bench spot
                                  # the lab task's inventory names (items[cid].location, a zone pad place), also named so by where()
_BENCH_PLACES = ("storage_pad", "bench_pad", "hood_pad", "analysis_pad", "workup_pad", "prep_pad")
BRING_ROW = (0.12, 0.15, 0.13)  # build bench frame: v in from the front edge, first u, u step (m; ours, a free strip before the pads)


def _all_places(scene):
    out = []
    for lay in (getattr(scene, "lays", {}) or {}).values():
        for k in getattr(lay, "items", {}):
            out.append(k.split(":")[0])
    return out


def _zone_of_instrument(scene, iid):
    r = getattr(scene, "instruments", {}).get(iid)
    try:
        return r[0].station
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------ apply
def _set_cfg_pose(cfg, pos, rot):
    ini = getattr(cfg, "init_state", None)
    if ini is not None:
        ini.pos = tuple(pos)
        ini.rot = tuple(rot)
    if hasattr(cfg, "pos") and getattr(cfg, "pos", None) is not None:
        cfg.pos = tuple(pos)
    if hasattr(cfg, "rot") and getattr(cfg, "rot", None) is not None:
        cfg.rot = tuple(rot)


def _move_pose_entry(d, Tk):
    if d.get("pos") is not None:
        d["pos"] = Tk.p(d["pos"])
    if d.get("rot") is not None:
        d["rot"] = Tk.q(d["rot"])
    if d.get("yaw") is not None:
        try:
            d["yaw"] = float(d["yaw"]) + Tk.yaw()
        except Exception:  # noqa: BLE001
            pass
    if d.get("front_w") is not None:
        try:
            d["front_w"] = Tk.v(d["front_w"])
        except Exception:  # noqa: BLE001
            pass


def move_target(t, Tk):
    """A build Target moved with its place (rest point, holder yaw, item rotation, offsets, grip points)."""
    if t is None or getattr(t, "_room_moved", False):
        return t
    t.rest_w = Tk.p(t.rest_w)
    t.yaw_w = float(t.yaw_w) + Tk.yaw()
    if getattr(t, "item_rot_w", None) is not None:
        t.item_rot_w = Tk.q(t.item_rot_w)
    if getattr(t, "frame_offset_w", None) is not None:
        t.frame_offset_w = Tk.v(t.frame_offset_w)
    g = getattr(t, "grasp", None)
    if isinstance(g, dict):
        g = dict(g)
        if g.get("tcp_w") is not None:
            g["tcp_w"] = Tk.p(g["tcp_w"])
        if g.get("pinch_w") is not None:
            g["pinch_w"] = Tk.v(g["pinch_w"])
        t.grasp = g
    fo = t.__dict__.get("front_place_w")
    if fo is not None:
        t.__dict__["front_place_w"] = Tk.v(fo)
    t._room_moved, t._room_T = True, Tk
    return t


def _on_foot(A, Tk, pos):
    f = (A.get("foot") or {}).get(id(Tk))
    if f is None or pos is None:
        return False
    x, y, _z = Tk.p(pos)
    return f[0] <= x <= f[2] and f[1] <= y <= f[3]


def _carrier_target(A, t):
    """12-22: the start target of the container a seat target ('on' another container) sits on, None for any other target."""
    if getattr(t, "kind", None) != "seat":
        return None
    sc = A.get("scene")
    cid = (getattr(sc, "cid_of", None) or {}).get(getattr(t, "scene_obj", None))
    ct = (getattr(sc, "start_targets", None) or {}).get(cid) if cid is not None else None
    return None if ct is t or isinstance(ct, (list, tuple)) else ct


def target_anchor(A, t):
    """12-20: a zone target on the unit's room footprint rides the unit; else, on the zone's bench top, the zone-pads anchor."""
    if t is None:
        return None
    if getattr(t, "_room_T", None) is not None:
        return t._room_T                            # 12-22: already moved: the transform it was moved by
    pt = (A.get("pad_T") or {}).get(getattr(t, "key", None))
    if pt is not None:
        return pt                                   # 12-20 round 3: a pad with its own transform (fit_single_pads)
    ct = _carrier_target(A, t)
    if ct is not None:
        return target_anchor(A, ct)                 # 12-22: an item on another container (a tube on a flask) goes where that one goes
    if A.get("lab_uses"):                              # a shelf place of a storage unit the build hosts here rides that unit
        from matterix_tasks.chemlab_embodied import crosswalk as X

        pl = (getattr(t, "world_loc", None) or {}).get("place")
        fid = X.furniture_id(pl) if pl in X.PLACE_FURNITURE else None
        if fid in A["units"]:
            return A["units"][fid][2]
    so = getattr(t, "scene_obj", None)
    if so in A["units"]:
        return A["units"][so][2]
    st = getattr(t, "station", None)
    z = A["zones"].get(st)
    zt = z[1] if z and z[1] is not None else None
    rest = getattr(t, "rest_w", None)
    if zt is not None and _on_foot(A, zt, rest):
        return zt
    if st in (A.get("zone_pads") or {}) and on_zone_bench(st, rest):
        return A["zone_pads"][st]
    return zt if zt is not None else A["park"]


def apply(built, scene, lab: dict, adapter_name: str = "") -> dict:
    """Place the build's scene into the room (module doc) and add the room.  -> report (also STATE['report'])."""
    from .tables import aabb_of, load

    t0 = time.time()
    room = load(lab["lab"])
    STATE.update(room=room, lab=lab)
    A = anchors(built, scene, room)
    STATE["anchors"] = A
    cid_of = dict(getattr(scene, "cid_of", {}) or {})
    name_of = {c: n for n, c in cid_of.items()}
    rec_paths = {cid: f"/World/L6/Labware/{b}" for cid, b in A["records"].items()}
    rec_poses = shifted(room.stage_poses(list(rec_paths.values()) + [p + "_cap" for p in rec_paths.values()]))
    for cid, p in rec_paths.items():
        if record_shift(cid).any():
            for q in (p, p + "_cap"):
                if rec_poses.get(q) is not None:
                    rec_poses[q] = (np.asarray(rec_poses[q][0], float) + record_shift(cid), *rec_poses[q][1:])
    moved, parked, exact, entry_T, off_unit = {}, [], {}, {}, []
    foot = {}                                                   # id(anchor T) -> the room footprint (env frame) of its unit, +margin
    for _k, (unit, _p, Tu) in A["units"].items():
        it = room.items.get(unit)
        if it is not None and Tu is not None:
            lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
            foot[id(Tu)] = (lo[0] + ROOM_OFFSET[0] - FOOT_MARGIN_M, lo[1] + ROOM_OFFSET[1] - FOOT_MARGIN_M,
                            hi[0] + ROOM_OFFSET[0] + FOOT_MARGIN_M, hi[1] + ROOM_OFFSET[1] + FOOT_MARGIN_M)

    A["foot"] = foot
    A["scene"], A["built"], A["lab_uses"] = scene, built, bool(json.loads(os.environ.get("HOST2_ROOM_USES") or "[]"))
    from . import nav as _N

    _N.STATION_U0.clear()                            # 12-22: a shift a former task's pads asked for is not this task's
    from . import carrier as _Cr

    # 12-22: inventory field station_shift {station: metres along its line}: where the body stands at a station with no things of its own to fit
    # (in front of an oven the open door's leaf ends where the hands wait at the station's middle)
    _N.STATION_U0.update({k: float(v) for k, v in ((_Cr.STATE.get("inv") or {}).get("station_shift") or {}).items()})
    items = set(c for c in (os.environ.get(ITEMS) or "").split(",") if c)
    fit_zone_pads(built, room, A, items=items)
    single = fit_single_pads(built, room, A, items=items)   # round 3
    # 12-22: inventory field slot_shift {"unit:position": [dx, dy, dz] m}: a named place of a storage unit stands elsewhere in the same unit (the jar on the shelf at
    # hand height instead of the fridge's lowest one); what starts there and what is set down there both go by it
    from matterix_tasks.chemlab_embodied import crosswalk as _Xs

    for key, d in ((_Cr.STATE.get("inv") or {}).get("slot_shift") or {}).items():
        pl = key.partition(":")[0]
        fid = _Xs.furniture_id(pl) if pl in _Xs.PLACE_FURNITURE else None
        if fid in A["units"]:
            Tu = A["units"][fid][2]
            A.setdefault("pad_T", {})[key] = T(Tu.R, np.asarray(Tu.t, float) + np.array([float(c) for c in d]), f"{Tu.why}; {key} moved {list(d)} m by the inventory")
            k_ = ("holder_tube_" + key.replace(":", "_").replace("-", "_")).lower()
            if k_ in built.poses:                        # 12-22: the tube holder that stands there goes with its place (HOST2_TUBE_FRIDGE, room/carrier.py cold_tubes)
                single[k_] = A["pad_T"][key]
    blocking = A["blocking"]
    pad_ids, own_cyl = {id(Tz) for Tz in A["zone_pads"].values()}, {}

    def _on_unit(built, cfg, k, Tk):
        if id(Tk) in pad_ids or any(Tk is Tp for Tp in [*(A.get("pad_T") or {}).values(), *own_cyl.values()]):
            return True                                         # zone-pads anchor: the bench-top rule chose it (target_anchor / below); 12-22: or a pad's own
        f = foot.get(id(Tk))
        pe = built.poses.get(k)
        pos = pe.get("pos") if pe is not None else getattr(getattr(cfg, "init_state", None), "pos", None)
        if f is None or pos is None:
            return f is not None
        x, y, _z = Tk.p(pos)
        return f[0] <= x <= f[2] and f[1] <= y <= f[3]

    def anchor_of_entry(k):
        if k in A["units"]:
            return A["units"][k][2], "unit"
        cyl = cyl_of.get(k)
        if cyl is not None and cyl_T.get(cyl) is not None:
            return cyl_T[cyl], "cylinder"           # 12-20: a hosted cylinder and its valve head ride their furniture's unit
        base = k[:-4] if k.endswith("_cap") else k
        cid = cid_of.get(base)
        if cid is not None:
            st = (getattr(scene, "start_targets", {}) or {}).get(cid)
            return target_anchor(A, st), "container"
        if k.startswith("bench_") or k.startswith("solid_"):
            return A["park"], "bench"
        pe = built.poses.get(k) or {}
        s = pe.get("station")
        if s is None:
            s = _station_by_x(scene, pe.get("pos"))
        z = A["zones"].get(s)
        return (z[1] if z and z[1] is not None else A["park"]), f"station {s}"

    def zone_and_pos(k):
        b = k[:-4] if k.endswith("_cap") else k
        pe = built.poses.get(b) or built.poses.get(k) or {}
        cid = cid_of.get(b)
        st = (getattr(scene, "start_targets", {}) or {}).get(cid) if cid is not None else None
        z = getattr(st, "station", None) if st is not None and not isinstance(st, (list, tuple)) else None
        z = z or pe.get("station") or _station_by_x(scene, pe.get("pos"))
        return z, (built.poses.get(k) or {}).get("pos")

    from matterix_tasks.chemlab_embodied import stations as _ST

    cyl_of, cyl_T = {}, {}                      # 12-20: hosted gas cylinders (scene.cylinders) and their valve heads
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as _X
        from matterix_tasks.chemlab_embodied import cyl_valve_head as _CVH

        for cid in (getattr(scene, "cylinders", None) or {}):
            fid = _X.furniture_id((getattr(scene, "cylinder_place", None) or {}).get(cid, "cylinder_rack"))
            cyl_T[cid] = A["units"][fid][2] if fid in A["units"] else None
            cyl_of[cid] = cid
            cyl_of[_CVH.art_name(cid)] = cid
        from . import carrier as _C

        own_cyl.update(_C.cylinder_T(room, scene))            # the lab's own cylinders at their own places
        cyl_T.update(own_cyl)
    except Exception as exc:  # noqa: BLE001
        print(f"[host2 room] cylinders not mapped: {exc}", flush=True)

    bring = [c for c in (os.environ.get(BRING) or "").split(",") if c]
    bring_T, brought, on_pads, off_surface, not_carried = {}, [], [], [], []

    def carried(k, zk):
        """12-20: of a zone's bench top only the pads and the lab task's own containers (and their caps) come into the room."""
        b = k[:-4] if k.endswith("_cap") else k
        return k not in drop and (k.startswith(f"pad_{zk}_pad_") or cid_of.get(b, b) in items)

    def placed_ok(zk, pk):
        return pk is not None and _free_on_surface(room, A["zone_pads"][zk].p(pk), blocking)

    from . import carrier as _C

    pads_used, drop = [x for x in (os.environ.get(PADS) or "").split(",") if x], set()
    uses = json.loads(os.environ.get(_C.USES) or "[]")
    if pads_used or uses:                                    # 12-21 round 3 (R4): the task's pads free and inside the body's reach box
        def _anchor_of_pad(k):                       # the anchor the loop below would give it
            if k in single:
                return single[k]
            Tk, _w = anchor_of_entry(k)
            if Tk is not None and Tk is not A["park"] and _on_unit(built, None, k, Tk):
                return Tk
            zk, pk = zone_and_pos(k)
            if zk in A["zone_pads"] and on_zone_bench(zk, pk):
                return A["zone_pads"][zk]
            return None
        feet = [np.asarray(single[k].p(built.poses[k]["pos"])) for k in single
                if k.startswith(("tool_stand_", "tool_rack_")) and built.poses.get(k, {}).get("pos") is not None]
        used = {f"pad_{x.partition(':')[0]}_{x.partition(':')[2]}" for x in pads_used}
        for k, pe in built.poses.items():           # the zone's other carried pads (not the task's) keep their spot: kept apart
            if k.startswith("pad_") and k not in used and pe.get("pos") is not None:
                zk, pk = zone_and_pos(k)
                if zk in A["zone_pads"] and on_zone_bench(zk, pk) and placed_ok(zk, pk):
                    feet.append(np.asarray(A["zone_pads"][zk].p(pk)))
        if uses:                                     # everything the task uses, station by station (room/spots.py)
            from . import spots as _SP

            fitted = _SP.fit(built, scene, room, A, _anchor_of_pad, adapter_name, uses, (_C.STATE.get("inv") or {}).get("tools"))
            from . import rack_seats as _Rs

            _Rs.same_move(A)                         # a room variant's further holes of a rack go with the rack; no such variant: nothing
            drop |= _SP.leftovers(built, A, single, fitted, zone_and_pos)
            single = {k: T_ for k, T_ in single.items() if k not in drop}
            single.update(fitted)
            single.update(beside_unit(built, scene, A))
            STATE["task_pads"] = _SP.STATE["record"]
        else:
            single.update(fit_task_pads(built, room, A, _anchor_of_pad, adapter_name, pads_used, placed_xy=feet))
    bring_at = (STATE.get("l6_location") or {}) if os.environ.get(BRING_AT, "1") != "0" else {}
    for i, (cb, n) in enumerate((c, name_of.get(c) or c) for c in bring):
        zk, pk = zone_and_pos(n)
        Tz = A["zone_pads"].get(zk)
        if Tz is None or pk is None or zk not in _ST.STATION_ORIGINS:
            continue
        ox, oy = _ST.STATION_ORIGINS[zk]
        spot = (ox + BRING_ROW[0], oy - (BRING_ROW[1] + i * BRING_ROW[2]), _ST.BENCH_TOP_M)      # container poses are base-anchored
        why = f"{n}: from a unit the room lacks -> zone {zk} bench"
        loc = bring_at.get(cb)
        if loc and loc.get("place") in _BENCH_PLACES and hasattr(scene, "target"):
            # 12-21 room round 4: the lab task's inventory names a bench spot of its text world (e.g. storage_pad:P1) for a brought
            # container: it stands on the build's own target of that spot (the zone bench top, moved with the zone like every pad)
            try:
                tg = scene.target(dict(loc), cb)
            except Exception:  # noqa: BLE001 - the build does not host that spot: the front-row strip as before
                tg = None
            if tg is not None and not isinstance(tg, (list, tuple)) and getattr(tg, "rest_w", None) is not None:
                spec_off = 0.0
                try:
                    from matterix_tasks.chemlab_embodied import crosswalk as _Xb

                    spec_off = float(_Xb.asset_spec(scene.assets[n]).get("base_offset_m", 0.0))
                except Exception:  # noqa: BLE001
                    pass
                rw = tg.rest_w
                spot = (float(rw[0]), float(rw[1]), float(rw[2]) + spec_off)
                why = f"{n}: from a unit the room lacks -> {_loc_text(loc)} (zone {zk} bench)"
        bring_T[n] = T(Tz.R, np.asarray(Tz.p(spot)) - Tz.R @ np.asarray(pk, float), why)
    for group in (built.objects, built.articulated_assets):
        for k, cfg in group.items():
            if k == "robot" or "robot" in k or k == ROOM_KEY:
                continue
            base = k[:-4] if k.endswith("_cap") else k
            cid = cid_of.get(base)
            if cid in rec_paths:
                rp = rec_poses.get(rec_paths[cid] + ("_cap" if k.endswith("_cap") else ""))
                bp = _pose_of(built, k)
                if rp is not None and bp is not None:
                    Tk = T.between(bp, rp, f"{k} -> room record {A['records'][cid]}")
                    exact[k] = A["records"][cid]
                else:
                    Tk, _w = anchor_of_entry(k)
            else:
                Tk, _w = anchor_of_entry(k)
            if Tk is None:
                Tk = A["park"]
            if os.environ.get("HOST2_ROOM_PARK_ALL") == "1":      # diagnostics only: every build entry parked (the room alone + the body)
                Tk = A["park"]
            if k not in exact and k not in A["units"] and Tk is not A["park"] and not _on_unit(built, cfg, k, Tk):
                Tk = A["park"]                      # riding an anchor but off that unit's footprint: it would stand inside room furniture
                off_unit.append(k)
            if k in drop and k not in single and k not in exact and k not in A["units"]:
                Tk = A["park"]                      # 12-22: an unused thing of a hood that would stand in an instrument or in a fitted thing (room/spots.py)
            if k in single:
                Tk = single[k]                      # 12-20 round 3: a pad on its own free spot of the zone's room surface
                on_pads.append(k)
                if k in off_unit:
                    off_unit.remove(k)
            elif k not in exact and k not in A["units"] and Tk is A["park"] and not k.startswith(("bench_", "solid_")):
                zk, pk = zone_and_pos(k)
                if bring_T.get(base) is not None:
                    Tk = bring_T[base]              # 12-20: a task container from a unit the room lacks -> its zone's room bench
                    brought.append(k)
                elif zk in A["zone_pads"] and on_zone_bench(zk, pk) and carried(k, zk):
                    if placed_ok(zk, pk):
                        Tk = A["zone_pads"][zk]     # 12-20: the zone's bench top -> the room's zone-pads station
                        on_pads.append(k)
                        if k in off_unit:
                            off_unit.remove(k)
                    else:
                        off_surface.append(k)       # it would not stand free on the room's work surface there: stays parked
            elif id(Tk) in pad_ids:
                zk, pk = zone_and_pos(k)
                if carried(k, zk) and (placed_ok(zk, pk) or (k.endswith("_cap") and entry_T.get(base) is Tk)):     # 12-22: a cap goes with its container
                    on_pads.append(k)
                else:
                    Tk = A["park"]                  # a zone bench-top thing the lab task does not use (or that would not stand free)
                    (off_surface if carried(k, zk) else not_carried).append(k)
            entry_T[k] = Tk
            pe = built.poses.get(k)
            if pe is not None:
                _move_pose_entry(pe, Tk)
                _set_cfg_pose(cfg, pe["pos"], pe.get("rot") or (0.0, 0.0, 0.0, 1.0))
            else:
                ini = getattr(cfg, "init_state", None)
                if ini is not None and getattr(ini, "pos", None) is not None:
                    _set_cfg_pose(cfg, Tk.p(ini.pos), Tk.q(getattr(ini, "rot", (0.0, 0.0, 0.0, 1.0))))
            if Tk is A["park"]:
                parked.append(k)
            else:
                moved[k] = Tk.why or "anchor"
    # the build's solid stand-ins (benches, floor) are not in built.objects: parked with the benches; the floor box stays (z 0 = the room's)
    sol = getattr(scene, "solids", None) or {}
    for k, cfg in sol.items():
        if "floor" in k:
            continue
        ini = getattr(cfg, "init_state", None)
        if ini is not None and getattr(ini, "pos", None) is not None:
            _set_cfg_pose(cfg, A["park"].p(ini.pos), getattr(ini, "rot", (0.0, 0.0, 0.0, 1.0)))
            parked.append(k)
    # the build's slot table and targets
    for key, v in list((getattr(built, "slots_w", None) or {}).items()):
        try:
            pos, rot = v
        except Exception:  # noqa: BLE001
            continue
        if key.startswith("v:"):
            cid = key[2:]
            n = name_of.get(cid) or cid
            Tk = entry_T.get(n) or anchor_of_entry(n)[0]
        else:
            st = key.split(":")[0]
            z = A["zones"].get(st)
            Tk = z[1] if z and z[1] is not None else A["park"]
            if not (Tk is not A["park"] and _on_foot(A, Tk, pos)) and st in A["zone_pads"] and on_zone_bench(st, pos):
                Tk = A["zone_pads"][st]
        if Tk is not None:
            built.slots_w[key] = (Tk.p(pos), Tk.q(rot))
    nt = 0
    tl = []
    for t in list((getattr(scene, "start_targets", {}) or {}).values()) + list((getattr(scene, "_target_cache", {}) or {}).values()):
        tl += list(t) if isinstance(t, (list, tuple)) else [t]
    for t in tl:
        if t is not None and hasattr(t, "rest_w") and not getattr(t, "_room_moved", False):
            move_target(t, target_anchor(A, t))
            nt += 1
    l6_named = {}
    for cid, t in list((getattr(scene, "start_targets", {}) or {}).items()):     # a record's start place = where the room's body stands
        n = name_of.get(cid)                                                      # (12-20: also a brought container's)
        if (n in exact or n in brought) and t is not None and not isinstance(t, (list, tuple)):
            p = _pose_of(built, n)
            if p is not None:
                spec_off = 0.0
                try:
                    from matterix_tasks.chemlab_embodied import crosswalk as X

                    spec_off = float(X.asset_spec(scene.assets[n]).get("base_offset_m", 0.0))
                except Exception:  # noqa: BLE001
                    pass
                rest = (p[0][0], p[0][1], p[0][2] - spec_off)
                l6 = (STATE.get("l6_location") or {}).get(cid)
                if (n in exact or (n in brought and l6 and l6.get("place") in _BENCH_PLACES)) and l6 and l6.get("place") \
                        and _loc_text(l6) != getattr(t, "key", None):
                    # 12-20 round 3: a container added to the build's spec stands at the room's body of its id, whose place in the
                    # lab task's text world is not the build spawn place: its start target is a copy named by that room place (where()
                    # tells the truth) and the build's spawn slot target keeps its own pose
                    t2 = copy.copy(t)
                    t2.rest_w, t2.key, t2.world_loc, t2._room_moved = rest, _loc_text(l6), dict(l6), True
                    _C.record_target(t2, l6, room)
                    scene.start_targets[cid] = t2
                    cache = getattr(scene, "_target_cache", None)
                    if isinstance(cache, dict):
                        cache[f"{_loc_text(l6)}|{cid}"] = t2      # scene.target(that place, this container) = where it stands
                    l6_named[cid] = _loc_text(l6)
                else:
                    t.rest_w = rest
    STATE["l6_named"] = l6_named
    _wrap_targets(scene, A)
    from . import one_place as _ONE              # 12-23 HOST2_ONE_PLACE (default 0: nothing changes): the start place of a vessel has one name

    STATE["one_place"] = _ONE.apply(scene)
    if cyl_T and not getattr(scene, "_room_cyl_wrapped", False) and hasattr(scene, "cylinder_pose"):
        orig_cp = scene.cylinder_pose

        def cylinder_pose(cid, _o=orig_cp):            # 12-20: the moved pose (the valve pack's facts and the valve gesture read it)
            p, yaw = _o(cid)
            Tk = cyl_T.get(cid)
            return (Tk.p(p), float(yaw) + Tk.yaw()) if Tk is not None else (p, yaw)
        scene.cylinder_pose = cylinder_pose
        scene._room_cyl_wrapped = True
    # the room itself
    # 12-20: where the build's zone-pad things (and brought containers) now stand: one small box around each of them
    from . import vary as _VY                    # for a varied room (HOST2_VARY=2) what is cleared away is what the room as written clears

    STATE["pad_boxes"] = [([p[0] - PAD_CLEAR_M, p[1] - PAD_CLEAR_M, p[2] - 0.05], [p[0] + PAD_CLEAR_M, p[1] + PAD_CLEAR_M, p[2] + 0.35])
                          for p in (_VY.as_written(k, built.poses[k]["pos"]) for k in on_pads + brought if built.poses.get(k, {}).get("pos") is not None)]
    if uses:
        from . import spots as _SP

        STATE["pad_boxes"] += _SP.boxes_as_written()
    deact = deactivate_list(A, room, exact)
    STATE["deactivated"] = deact
    # the room goes in with the build's solid stand-ins (env objects, no observation terms: the build makes those from built.objects)
    if getattr(scene, "solids", None) is None:
        scene.solids = {}
    scene.solids[ROOM_KEY] = room_cfg(lab["stage"], deact)
    rep = {"lab": lab["lab"], "stage": lab["stage"], "units": {k: [u, p, Tk.info()] for k, (u, p, Tk) in A["units"].items()},
           "zones": {s: [h, None if Tk is None else Tk.info()] for s, (h, Tk) in A["zones"].items()}, "unmapped": A["unmapped"],
           "records_exact": exact, "zone_pads": {z: Tz.info() for z, Tz in A["zone_pads"].items()}, "on_zone_pads": sorted(on_pads),
           "brought": sorted(brought), "off_room_surface": sorted(off_surface), "zone_things_not_carried": len(not_carried), "zone_fit": STATE.get("zone_fit"), "pad_fit": STATE.get("pad_fit"), "task_pads": STATE.get("task_pads"), "cylinders": {c: (None if t is None else t.why) for c, t in cyl_T.items()}, "moved": len(moved), "parked": sorted(parked), "parked_off_unit": off_unit, "targets_moved": nt, "deactivated": deact, "inside_replaced_units": STATE.get("inside_replaced_units"),
           "under_zone_pads": STATE.get("under_zone_pads"),
           "park": A["park"].info(), "wall_s": round(time.time() - t0, 2)}
    STATE["entry_T"] = entry_T
    _wrap_tool_docks(scene, entry_T)
    STATE["report"] = rep
    dump = os.environ.get("HOST2_ROOM_DUMP")
    if dump:
        try:
            full = dict(rep, moved_entries=moved, poses={k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()
                                                             if kk in ("pos", "rot", "kind", "asset", "station")} for k, v in built.poses.items()},
                        instruments=list(getattr(scene, "instruments", {})), containers=dict(getattr(scene, "containers", {}) or {}),
                        start_targets={c: [getattr(t, "key", None), getattr(t, "kind", None), getattr(t, "station", None), getattr(t, "scene_obj", None),
                                           list(getattr(t, "rest_w", ()) or ())] for c, t in (getattr(scene, "start_targets", {}) or {}).items()
                                       if hasattr(t, "rest_w")},
                        storage={k: v.get("places") for k, v in (getattr(built, "storage", None) or {}).items() if isinstance(v, dict)})
            with open(dump, "w") as fh:
                json.dump(full, fh, indent=1, default=str)
        except Exception as exc:  # noqa: BLE001
            print(f"[host2 room] dump failed: {exc}", flush=True)
    return rep


SAME_UNIT = "HOST2_ROOM_SAME_UNIT"   # 12-22: JSON {place of the lab: place of the build whose furniture is the same model}
ADD = "HOST2_ROOM_ADD"          # JSON {cid: {type, location {place, position}, cap, family}}: containers of the lab task that the
                                # carrier's world lacks; they are added to the build's spec (spawned and ruled by the build like its own)


def _loc_text(loc):
    """'place:position' of a world location dict (the build's loc_key form for a place)."""
    return f"{loc.get('place')}:{loc.get('position')}"


def same_unit(table) -> dict:
    """12-22: {place of the lab: place of the build} whose furniture is the same model (lab 1's reagent_cabinet is the Dutscher cabinet the
    build calls glassware_cabinet).  Entered in the build's own place -> furniture tables under the lab's name, so the build's targets,
    slot table, furniture list and where() know the lab's place by its own name and slot names; what an earlier open entered is taken
    out first (a task that names none gets the build's tables as they are)."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    for p in STATE.pop("same_unit_added", None) or []:
        X.PLACE_FURNITURE.pop(p, None)
        X.SHARED_FURNITURE.pop(p, None)
    done, added = {}, []
    for place, bp in (table or {}).items():
        if place in X.PLACE_FURNITURE or bp not in X.PLACE_FURNITURE:
            print(f"[host2 room] same_unit {place} -> {bp}: not entered ({'the build has its own' if place in X.PLACE_FURNITURE else 'no such build place'})", flush=True)
            continue
        fid = X.furniture_id(bp)
        X.PLACE_FURNITURE[place], X.SHARED_FURNITURE[place] = X.PLACE_FURNITURE[bp], fid
        added.append(place)
        done[place] = {"build_place": bp, "furniture": fid}
    STATE["same_unit_added"], STATE["same_unit"] = added, done
    return done


def lab_world(spec, world) -> dict:
    """12-22: SAME_UNIT: the lab's place takes over the build place's unit: its slots in the world's place list, the build's own contents of
    that unit left out (the lab's cabinet does not hold them).  Nothing named: nothing changes."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    units = same_unit(json.loads(os.environ.get(SAME_UNIT) or "{}"))
    out = {"left_out": [], "same_unit": units}
    pl = getattr(world, "places", None) or {}
    for place, u in units.items():
        bp = u["build_place"]
        if place not in pl and bp in pl:
            rows = [s["name"] for s in X.storage_index()[X.PLACE_FURNITURE[place][0]].get("slots", [])]
            pl[place], pl[bp] = dict(pl[bp], positions=rows), dict(pl[bp], positions=[])
    gone, keep = {u["build_place"] for u in units.values()}, set((os.environ.get(ITEMS) or "").split(","))
    for cid in [c for c, e in spec.containers.items() if c not in keep and (e.get("location") or {}).get("place") in gone]:
        spec.containers.pop(cid)
        if spec.spawn is not None:
            spec.spawn.discard(cid)
        out["left_out"].append(cid)
    return out


def wrap_world_spec():
    """WorldSpec.from_world (the build's spec of a live world, agent_backend) also takes the containers in HOST2_ROOM_ADD that the
    carrier's world lacks: the build spawns them as its own containers (assets, caps, contact, where() / held / cap rules);
    room/place.apply then puts each one at the room's body of the same id (records_exact) and takes the room's copy out."""
    from matterix_tasks.chemlab_embodied import scene_builder as SB

    from . import carrier as _C

    if getattr(SB.WorldSpec.from_world, "_room_add", False):
        return
    _C.wrap_add_trace(SB.WorldSpec)
    orig = SB.WorldSpec.from_world.__func__

    def from_world(cls, world, spawn=None, task: str = ""):
        spec = orig(cls, world, spawn=spawn, task=task)
        STATE["lab_world"] = lab_world(spec, world)       # (nothing without the inventory's same_unit)
        STATE["lab_spec"] = _C.lab_spec(spec, world)      # (nothing without the inventory's spawn / uses)
        raw = os.environ.get(ADD)
        if not raw:
            return spec
        try:
            add = json.loads(open(raw).read() if os.path.isfile(raw) else raw)
        except Exception as exc:  # noqa: BLE001
            print(f"[host2 room] {ADD} not read: {exc}", flush=True)
            return spec
        done = []
        for cid, c in add.items():
            if cid in spec.containers:
                continue
            spec.containers[cid] = {"type": c["type"], "location": dict(c["location"]), "cap": c.get("cap"), "family": c.get("family")}
            if c.get("l6_location"):
                STATE.setdefault("l6_location", {})[cid] = dict(c["l6_location"])     # round 3: its place in the lab task's text world
            if spec.spawn is not None:
                spec.spawn.add(cid)
            done.append(cid)
        STATE["added_containers"] = done
        print(f"[host2 room] containers added to the build's spec: {done}", flush=True)
        return spec
    from_world._room_add = True
    SB.WorldSpec.from_world = classmethod(from_world)
    SB.WorldSpec.from_world.__func__._room_add = True


def _station_by_x(scene, pos):
    """The build's station whose row a pose stands in (stations are STATION_ORIGINS apart along x)."""
    if pos is None:
        return None
    try:
        from matterix_tasks.chemlab_embodied import stations as ST

        best = min(((abs(float(pos[0]) - ST.STATION_ORIGINS[s][0]), s) for s in (getattr(scene, "lays", {}) or {}) if s in ST.STATION_ORIGINS),
                   default=(None, None))
        return best[1] if best[0] is not None and best[0] < 3.0 else None
    except Exception:  # noqa: BLE001
        return None


def _wrap_targets(scene, A):
    """New targets the build makes later (where(), judges) come out moved with their place."""
    if getattr(scene, "_room_wrapped", False):
        return
    orig = scene._target

    def _target(loc, cid=None, _o=orig):
        t = _o(loc, cid)
        for x in t if isinstance(t, (list, tuple)) else (t,):
            if x is not None and getattr(x, "world_loc", None) == {}:
                x.world_loc = dict(loc)             # 12-22: the build writes it after this call; the anchor of a shelf place is chosen by it
        return _moved(t)

    def _moved(t):
        if isinstance(t, (list, tuple)):
            return type(t)(_moved(x) for x in t)
        if t is None or not hasattr(t, "rest_w") or getattr(t, "_room_moved", False):
            return t
        if (getattr(t, "world_loc", None) or {}).get("on") or (getattr(t, "kind", None) == "seat" and _carrier_target(A, t) is not None):
            t._room_moved = True                    # 12-22: computed from the carrier's target, which is already the room's
            return t
        return move_target(t, target_anchor(A, t))
    scene._target = _target
    scene._room_wrapped = True


def loose_things(room, A) -> list:
    """[(name, lo, hi)] of the room's own loose things (labware, dressing), the task's own bottles left out: what deactivate_list clears away where the task's things stand, and what a
    thing that stands elsewhere (HOST2_VARY=2) must not come near.  A thing without a layout box: as a bottle of 0.09 m."""
    from .tables import aabb_of

    out, own = [], {f"{b}{c}" for b in A["records"].values() for c in ("", "_cap")}
    for folder in ("Labware", "Dressing"):
        names = [n for n in room.stage_children(folder) if n not in own]
        ps = room.stage_poses([f"/World/L6/{folder}/{n}" for n in names])
        for n in names:
            pp, it = ps.get(f"/World/L6/{folder}/{n}"), room.items.get(n)
            if pp is None:
                continue
            if it is not None:
                lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
            else:
                lo, hi = [pp[0][0] - 0.045, pp[0][1] - 0.045, pp[0][2]], [pp[0][0] + 0.045, pp[0][1] + 0.045, pp[0][2] + 0.15]
            out.append((n, np.asarray(lo, float) + np.asarray(ROOM_OFFSET, float), np.asarray(hi, float) + np.asarray(ROOM_OFFSET, float)))
    return out


def deactivate_list(A, room, exact) -> list:
    from .tables import aabb_of

    """Stage paths (in the room stage) of the room's own copies of what the build hosts in the room."""
    out = []
    for _k, (unit, path, _T) in A["units"].items():
        out.append(path)
        if "/Storage/" in path:
            out.append(path.rsplit("/", 1)[0] + "/StaticCarcass_" + unit)
    for k, body in exact.items():
        out.append(f"/World/L6/Labware/{body}" + ("_cap" if k.endswith("_cap") else ""))
    # the room's own labware standing inside a unit the build's copy replaces (a cabinet's bottles, a hood's glassware): the build's
    # unit comes with the build's contents; left in, they would stand inside the build's shelves and items
    names = room.stage_children("Labware")
    poses = room.stage_poses([f"/World/L6/Labware/{n}" for n in names])
    inside = []
    for _k, (unit, _path, _T) in A["units"].items():
        it = room.items.get(unit)
        if it is None:
            continue
        lo, hi = aabb_of(it["M"], it["bmin"], it["bmax"])
        for n in names:
            pp = poses.get(f"/World/L6/Labware/{n}")
            if pp is not None and all(lo[i] - FOOT_MARGIN_M <= pp[0][i] <= hi[i] + FOOT_MARGIN_M for i in range(3)):
                inside.append(f"/World/L6/Labware/{n}")
    from . import carrier as _C

    inside = _C.keep_stock(A, room, exact, inside, poses)       # (all of them, unless the inventory says spawn = 'task')
    inside += _C.fixtures_out(A, room, FOOT_MARGIN_M) + _C.cylinders_out(room)
    STATE["inside_replaced_units"] = sorted(set(inside) - set(out))
    out += inside
    # 12-20: the room's own loose things (labware, dressing) where the build's zone-pad groups now stand: the build's bench top
    # replaces that stretch of the room's bench
    under = []
    for folder in ("Labware", "Dressing"):
        nm = room.stage_children(folder)
        ps = room.stage_poses([f"/World/L6/{folder}/{n}" for n in nm])
        for n in nm:
            pp = ps.get(f"/World/L6/{folder}/{n}")
            if pp is None:
                continue
            it = room.items.get(n)                  # its layout box when it has one (a printer is wider than its origin), else its origin
            if it is not None:
                lo_, hi_ = aabb_of(it["M"], it["bmin"], it["bmax"])
                lo_, hi_ = [lo_[i] + ROOM_OFFSET[i] for i in range(3)], [hi_[i] + ROOM_OFFSET[i] for i in range(3)]
            else:
                lo_ = hi_ = [pp[0][i] + ROOM_OFFSET[i] for i in range(3)]
            if any(all(lo_[i] <= hi[i] and hi_[i] >= lo[i] for i in range(3)) for lo, hi in STATE.get("pad_boxes") or []):
                under.append(f"/World/L6/{folder}/{n}")
                if folder == "Labware" and f"{n}_cap" in nm:
                    under.append(f"/World/L6/Labware/{n}_cap")
    STATE["under_zone_pads"] = sorted(set(under) - set(out))
    out += under
    return sorted(set(out))


def room_cfg(stage_path, deact):
    """The whole room stage as one static asset of the env (its rigid bodies / articulations are simulated as the stage defines them)."""
    import functools

    from matterix_assets.matterix_static_object import MatterixStaticObjectCfg

    cfg = MatterixStaticObjectCfg(prim_path=ROOM_PRIM, usd_path=stage_path, scale=(1.0, 1.0, 1.0), semantic_tags=[("class", "room")])
    cfg.pos, cfg.rot = tuple(ROOM_OFFSET), (0.0, 0.0, 0.0, 1.0)
    cfg.__post_init__()
    inner = cfg.spawn.func
    cfg.spawn.func = functools.partial(_spawn_room, inner=inner, deact=tuple(deact))
    return cfg


FOLLOW_FLAG = "physxRigidBody:enableSpeculativeCCD"


def author_follow_flags(stage, root: str) -> int:
    """12-22 (lab5): the contact flag the room's own runtime switches at the first touch of a free body (l6_runtime Follow), written once into
    the live stage's edit layer with the value it has.  The room's stage brings it from a referenced layer: the first Set() at run time then
    makes a new property spec, USD reports a resync, and PhysX sets every body back to the pose its prim has in USD, the one of the start:
    measured in lab 5: a finger touches a stock bottle at ws_prep and a jar that stood on a pad 6 m away is at its old place in the next step
    but two (its cap still at the new one: both leave at 70 m/s, episode DIVERGED); the same took a placed bottle back into the cabinet
    (KNOCKED).  With the spec there before the physics starts the later Set() is a change of value only: nothing moves.  -> bodies written"""
    from pxr import Usd, UsdPhysics

    n, r = 0, stage.GetPrimAtPath(root)
    for p in Usd.PrimRange(r) if r and r.IsValid() else ():
        a = p.GetAttribute(FOLLOW_FLAG) if p.HasAPI(UsdPhysics.RigidBodyAPI) else None
        if a and a.HasAuthoredValue():
            a.Set(a.Get())
            n += 1
    return n


def _spawn_room(prim_path, cfg, translation=None, orientation=None, inner=None, deact=(), **kw):
    import isaaclab.sim as sim_utils

    prim = inner(prim_path, cfg, translation, orientation, **kw)
    stage = sim_utils.get_current_stage()
    done, missing = [], []
    for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
        STATE["root"] = root
        for p in (() if os.environ.get("HOST2_ROOM_NO_DEACT") == "1" else deact):   # NO_DEACT: diagnostics only
            q = stage.GetPrimAtPath(root + p[len("/World"):])
            if q and q.IsValid():
                q.SetActive(False)
                done.append(p)
            else:
                missing.append(p)
    STATE["deactivated_done"], STATE["deactivated_missing"] = done, missing
    STATE["follow_flags"] = author_follow_flags(stage, STATE["root"])
    from .. import lid_repairs as _LR                     # the desiccators' lids are free bodies with their real knob (HOST2_LID_REPAIR=1; else nothing)

    STATE["lid_repairs"] = _LR.room(stage, STATE["root"]) if _LR.on() else []
    STATE["world_joints"] = reanchor_world_joints(stage, STATE.get("entry_T") or {})
    from .. import gas_cage as _GC                    # the cage gate of a gas store as two hinged leaves (HOST2_GAS_CAGE=1; else nothing)

    STATE["gas_cage"] = _GC.build(stage, STATE["root"])
    from .. import furnace_hook as _FHK               # the tube furnace's hook and its rest, written before the physics starts at a waiting place (HOST2_FURNACE_HOOK=1; else nothing)

    STATE["furnace_hook"] = _FHK.build(stage, STATE["root"])
    from .. import autosorb_cell as _ACL              # the gas sorption cells' bulb shoulder in the collision body (HOST2_AUTOSORB_SHOULDER=1; else nothing)

    STATE["autosorb_shoulder"] = _ACL.shoulder_build(stage, STATE["root"])
    from . import hood_fitting as _HF                 # the hood's bulkhead fitting for an exhaust line (HOST2_HOOD_FITTING=1; else nothing)

    STATE["hood_fitting"] = _HF.build(stage, STATE["root"])
    from .. import stools as _STO                     # a stool in front of a work place pushed aside (HOST2_STOOLS; else nothing)

    STATE["stools"] = _STO.build(stage, STATE["root"])
    from . import room_shift as _RSH                  # a loose thing of the room that is no task item stands elsewhere for this task (inventory field room_shift; else nothing)

    STATE["room_shift"] = _RSH.build(stage, STATE["root"])
    STATE.pop("hook", None)                   # a new stage: the runtime is connected again, the room put to sleep at the first step
    STATE["sleep_pending"] = True
    _sleep_at_first_step()
    if os.environ.get("HOST2_ROOM_STACK_DIR"):           # measurement aid: C-level stack dumps every 30 s until the runtime connects
        import faulthandler

        STATE["stack_fh"] = open(os.path.join(os.environ["HOST2_ROOM_STACK_DIR"], f"later_{os.getpid()}.txt"), "a")
        faulthandler.dump_traceback_later(30, repeat=True, file=STATE["stack_fh"])
        STATE["fatal_fh"] = open(os.path.join(os.environ["HOST2_ROOM_STACK_DIR"], f"fatal_{os.getpid()}.txt"), "a")
        faulthandler.enable(file=STATE["fatal_fh"], all_threads=True)
    print(f"[host2 room] room spawned at {STATE.get('root')}: {len(done)} room bodies replaced by the build's, missing {missing}, build joints to the world re-anchored {STATE.get('world_joints')}", flush=True)
    return prim


FLAT_TOOLS = ("spatula", "microspatula", "longspatula")      # tools with a flat blade that stand in a round hole


def _flat_to_front(kind, R):
    """a flat blade stands in its round hole with the flat towards the robot.  The hole does not say how a spatula is turned in it (the build's own
    dock rule says so too); the build turned the flats sideways, for a gripper that pinches sideways.  A hand that comes from the front closes thumb against finger
    from front to back: it met the blade's 0.6 mm edges, and the spatula turned out of the fingertips.  HOST2_SPATULA_FRONT=0: as the build has it."""
    if kind not in FLAT_TOOLS or os.environ.get("HOST2_SPATULA_FRONT", "1") == "0":
        return R
    return (np.asarray(R, float) @ np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])).tolist()


def _wrap_tool_docks(scene, entry_T):
    """A tool's dock (where the build's dock rule holds a resting tool) follows its tool's entry transform (the build computes it from
    the station layout, which the room does not move)."""
    orig = getattr(scene, "tool_dock", None)
    if orig is None or getattr(orig, "_room", False):
        return

    def tool_dock(name, _o=orig):
        o, R = _o(name)
        R = _flat_to_front((getattr(scene, "tool_objs", None) or {}).get(name, (None, None))[1], R)
        Tk = entry_T.get(name)
        if Tk is None:
            return o, R
        R2 = (Tk.R @ np.asarray(R, float)).tolist()
        return tuple(float(c) for c in Tk.p(o)), tuple(tuple(r) for r in R2)
    tool_dock._room = True
    scene.tool_dock = tool_dock


# ------------------------------------------------------------------------------------------------ the build's joints to the world
def reanchor_world_joints(stage, entry_T: dict) -> dict:
    """A build joint that ties a body to the WORLD (one side has no body: a tool's dock, a pinned part) keeps its world-side frame in the
    build's own layout; the body was moved by its entry's transform, so the world-side frame is moved by the same transform (else PhysX
    snaps the body back to the build's row).  The joint's own numbers (limits, drives, the body side) are unchanged."""
    from pxr import Gf, UsdPhysics

    env = stage.GetPrimAtPath("/World/envs/env_0")
    if not env or not env.IsValid() or not entry_T:
        return {"moved": 0}
    keys = sorted(entry_T, key=len, reverse=True)
    n, skipped = 0, []
    for top in env.GetChildren():
        name = top.GetName()
        if name.startswith("L6Room") or "robot" in name:
            continue
        key = next((k for k in keys if name == k or name.endswith("_" + k)), None)
        if key is None:
            continue
        Tk = entry_T[key]
        from pxr import Usd

        for prim in Usd.PrimRange(top):
            if not prim.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(prim)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            side = 0 if not b0 else (1 if not b1 else None)
            if side is None:
                continue
            pa = (j.GetLocalPos0Attr(), j.GetLocalRot0Attr()) if side == 0 else (j.GetLocalPos1Attr(), j.GetLocalRot1Attr())
            pos, rot = pa[0].Get(), pa[1].Get()
            if pos is None:
                pos = Gf.Vec3f(0, 0, 0)
            if rot is None:
                rot = Gf.Quatf(1, 0, 0, 0)
            im = rot.GetImaginary()
            p2 = Tk.p((float(pos[0]), float(pos[1]), float(pos[2])))
            q2 = Tk.q((float(im[0]), float(im[1]), float(im[2]), float(rot.GetReal())))
            pa[0].Set(Gf.Vec3f(*[float(c) for c in p2]))
            pa[1].Set(Gf.Quatf(float(q2[3]), float(q2[0]), float(q2[1]), float(q2[2])))
            n += 1
    return {"moved": n}


# ------------------------------------------------------------------------------------------------ the room starts asleep
def sleep_room() -> dict:
    """Every free body and articulation of the room put to sleep (PhysX's own put_to_sleep), as the lab's own tools do after loading
    (the physics check's sleep_all; COST.txt: lab 1 at rest ~1 ms, all awake ~480 ms per 1/60 s step).  A body touched by an
    awake one wakes by PhysX's own rule; nothing is pinned."""
    import omni.physx
    from pxr import PhysicsSchemaTools, Usd, UsdPhysics, UsdUtils

    import isaaclab.sim as sim_utils

    stage = sim_utils.get_current_stage()
    root = stage.GetPrimAtPath((STATE.get("root") or "") + "/L6")
    if not root or not root.IsValid():
        return {"slept": 0, "why": "no room prim"}
    sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    simi = omni.physx.get_physx_simulation_interface()
    n = bad = 0
    t0 = time.time()
    paths = []                      # as the physics check's sleep_all: free dynamic bodies + the first link of each articulation
    it = iter(Usd.PrimRange(root))
    for prim in it:
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            for q in Usd.PrimRange(prim):
                if q.HasAPI(UsdPhysics.RigidBodyAPI):
                    paths.append(q.GetPath())
                    break
            it.PruneChildren()
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            ke = prim.GetAttribute("physics:kinematicEnabled")
            if not (ke and ke.Get()):
                paths.append(prim.GetPath())
    for pth in paths:
        try:
            simi.put_to_sleep(sid, PhysicsSchemaTools.sdfPathToInt(pth))
            n += 1
        except Exception:  # noqa: BLE001
            bad += 1
    out = {"slept": n, "refused": bad, "wall_s": round(time.time() - t0, 2)}
    STATE["sleep"] = out
    return out


def _sleep_at_first_step():
    """Once per process: the physics manager's step wrapped so that the first physics step after a room spawn puts the room to sleep
    first (the warm-up step inside sim.reset() is PhysX's own and runs before; every later step goes through here)."""
    from isaaclab_physx.physics.physx_manager import PhysxManager

    if getattr(PhysxManager, "_room_sleep_wrapped", False):
        return
    orig = PhysxManager.step                                  # bound classmethod

    def step(cls):
        if STATE.get("sleep_pending"):
            STATE["sleep_pending"] = False
            try:
                r = sleep_room()
            except Exception as exc:  # noqa: BLE001
                r = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"[host2 room] room put to sleep: {r}", flush=True)
        return orig()
    PhysxManager.step = classmethod(step)
    PhysxManager._room_sleep_wrapped = True


# ------------------------------------------------------------------------------------------------ the room's runtime rules
def connect_runtime(sim, lab) -> dict:
    """The lab's l6_runtime (rockers, motors, door seals, contact follow) on the room's prims in the env, wrapping sim.step."""
    if STATE.get("stack_fh") is not None:
        import faulthandler

        faulthandler.cancel_dump_traceback_later()
    if STATE.get("hook") is not None:
        return {"connected": True, "again": True}
    from pxr import Usd  # noqa: F401

    spec = importlib.util.spec_from_file_location("l6_runtime_room", lab["runtime"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root_path = (STATE.get("root") or "") + "/L6"
    root = sim.stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return {"connected": False, "why": f"no room prim at {root_path}"}
    rules = tuple(x for x in os.environ.get("L6_RUNTIME_RULES", "rockers,follow").split(",") if x)
    t0 = time.time()
    h = mod.Hook(sim, root, rules)
    from .. import fastpaths, idle
    mode = fastpaths.setting("idle_batch")
    if mode != "0" and os.environ.get("HOST2_FAST_SHADOW") == "1":
        mode = "shadow"
    idle.install_follow(mod, h, mode)
    orig = sim.step

    def step(*a, **k):
        h.before_step()
        out = orig(*a, **k)
        h.after_step()
        return out
    sim.step = step
    STATE["hook"] = h
    st = h.stats()
    st.pop("flag_on_now", None)
    out = {"connected": True, "rules": list(rules), "root": root_path, "wall_s": round(time.time() - t0, 2), "stats": st}
    print(f"[host2 room] l6_runtime connected: {json.dumps(out)}", flush=True)
    return out


def _stack_watch():
    """Measurement aid (unset in normal runs): HOST2_ROOM_STACK_DIR=<dir>; touch <dir>/dump_<pid> -> all thread stacks to stack_<pid>.txt."""
    d = os.environ.get("HOST2_ROOM_STACK_DIR")
    if not d:
        return
    import faulthandler
    import threading
    import time as _t

    def run(pid=os.getpid()):
        while True:
            _t.sleep(0.5)
            req = os.path.join(d, f"dump_{pid}")
            if os.path.exists(req):
                try:
                    os.remove(req)
                    with open(os.path.join(d, f"stack_{pid}.txt"), "a") as f:
                        f.write(f"==== {_t.strftime('%H:%M:%S')}\n")
                        f.flush()
                        faulthandler.dump_traceback(file=f, all_threads=True)
                except OSError:
                    pass
    threading.Thread(target=run, daemon=True, name="room_stack_watch").start()


_stack_watch()
