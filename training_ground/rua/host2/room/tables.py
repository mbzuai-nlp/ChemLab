"""The room's own tables, read-only (showcase_labs/l6/<lab>): station table (robot_stations.json), layout (layout.json: every unit's
pose and box, the benches), static colliders (colliders.json), inventory placement (inventory_placement.json: each inventory record's
place, position and stage body).  No simulator import; the stage's prim poses (pxr) only on request (stage_poses).

Station frames (one per station of the room's table), in the room's frame (= the env frame of the room scene):
  stand_xy     the table's standing cell (on the room's aisle network; robot_stations.json 'xy')
  facing_yaw   the direction a body faces to work there: into the unit the station belongs to (layout M: the unit's front is -M[:, 1];
               a unit standing in a hood is worked from the hood; zone pads / working stock: the unit they stand beside)
  origin_xy    the station's front line at the stand cell: the first occupied cell from the stand cell along facing (the bench edge or the
               unit's face), measured on the occupancy grid (nav.Occupancy)
  direction_xy the line's u axis: the body's right when facing (as the zone lab's stations: facing +x, u along -y)
"""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np


def _j(p):
    return json.loads(Path(p).read_text())


def aabb_of(M, bmin, bmax):
    """World AABB of a box (bmin, bmax) under 4x4 M.  Same as showcase_labs/l6/l6lib.aabb_of."""
    c = np.array([[x, y, z, 1.0] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])])
    w = c @ np.asarray(M, float).T
    return w[:, :3].min(0), w[:, :3].max(0)


class Room:
    def __init__(self, lab: dict):
        self.lab = lab
        t = Path(lab["tables"])
        g = Path(lab.get("layout") or t)                 # 12-22: the layout the station table was made from, when it stands elsewhere
        self.stations_tab = _j(t / "robot_stations.json")
        self.layout = _j(g / "layout.json")
        self.colliders = _j(g / "colliders.json")
        self.placement = _j(g / "inventory_placement.json")
        for i in self.layout["items"]:                   # 12-25 release: a table of the public package names a thing's model file from its own folder
            if i.get("usd") and not str(i["usd"]).startswith("/"):
                i["usd"] = os.path.normpath(os.path.join(os.path.abspath(g), i["usd"]))
        self.items = {i["name"]: i for i in self.layout["items"]}
        self.stations = self.stations_tab["stations"]
        stand = dict(lab.get("stand") or {})
        for sw, d in (lab.get("stand_if") or {}).items():                 # a stand that belongs to a repair behind a switch (off: the lab as it was)
            if os.environ.get(sw, "0") == "1":
                stand.update(d)
        for n, e in stand.items():                       # 12-22: a body stands elsewhere than the lab's own table says (LABS says why)
            self.stations[n] = dict(self.stations[n], xy=list(e["xy"]), yaw=float(e["yaw"]), how="room/__init__.py LABS: stand")
        self.room_box = self.layout["room"]
        self._poses = None
        from .. import gas_cage as _GC                   # a cage gate that stands open as two hinged leaves (HOST2_GAS_CAGE=1; else nothing)

        self.gas_cage = _GC.room_tables(self)
        from .. import stools as _STO                    # a stool in front of a work place pushed aside (HOST2_STOOLS; else nothing)

        self.stools = _STO.room_tables(self)

    # ---- names -------------------------------------------------------------------------------------------------------------------
    def unit_of_instrument(self, iid: str) -> str | None:
        """chemlab instrument id -> the room unit that is that instrument (the table's instruments map -> its station's unit)."""
        s = (self.stations_tab.get("instruments") or {}).get(iid)
        return (self.stations.get(s) or {}).get("unit") if s else None

    def station_of_instrument(self, iid: str) -> str | None:
        return (self.stations_tab.get("instruments") or {}).get(iid)

    def unit_of_place(self, place: str) -> str | None:
        """chemlab storage place -> the room unit that holds it (inventory_placement view_hosts, else its station's unit)."""
        u = (self.placement.get("view_hosts") or {}).get(place)
        if u:
            return u
        s = (self.stations_tab.get("places") or {}).get(place)
        return (self.stations.get(s) or {}).get("unit") if s else None

    def station_of_place(self, place: str) -> str | None:
        return (self.stations_tab.get("places") or {}).get(place)

    def zone_station(self, zone: str) -> str | None:
        return (self.stations_tab.get("zone_pads") or {}).get(zone)

    def record(self, rid: str) -> dict | None:
        """An inventory record's placement: {place, position, unit, M}; its body in the stage is /World/L6/Labware/<record id> (+ '_cap')."""
        return (self.placement.get("placed") or {}).get(rid)

    def unit_kind_dir(self, unit: str) -> str | None:
        """Stage folder of a unit: Instruments / Storage (by the station table), else None."""
        for s in self.stations.values():
            if s.get("unit") == unit:
                return "Instruments" if s["kind"] == "instrument" else ("Storage" if s["kind"] == "storage" else None)
        it = self.items.get(unit) or {}
        return {"inst": "Instruments"}.get(it.get("kind"))

    # ---- facing ------------------------------------------------------------------------------------------------------------------
    def _beside_unit(self, name: str, st: dict) -> str | None:
        if st.get("unit"):
            u = st["unit"]
            hood = (self.items.get(u) or {}).get("in_hood")
            return hood or u
        if st.get("beside"):
            return st["beside"]
        m = re.match(r"beside (\S+)", st.get("how") or "")
        if m:
            key = m.group(1)
            if key in self.items:
                return key
            s2 = self.stations.get(key)
            if s2 and s2.get("unit"):
                return s2["unit"]
            if s2 and s2.get("beside"):                  # 12-22: beside a station that itself stands beside a unit
                return s2["beside"]
            for n in self.items:
                if n.startswith(key + "_"):
                    return n
        return None

    def facing_yaw(self, name: str) -> tuple[float | None, str | None]:
        """(yaw a body faces at this station, the unit it faces) - into the unit's front (layout M: front = -M[:, 1])."""
        st = self.stations[name]
        u = self._beside_unit(name, st)
        it = self.items.get(u) if u else None
        if it is None:
            return self._records_yaw(name, st), u
        if st.get("yaw") is not None:                    # 12-22: LABS' own standing place
            return float(st["yaw"]), u
        M = np.asarray(it["M"], float)
        f = -M[:3, 1]
        return math.atan2(-f[1], -f[0]), u

    def _records_yaw(self, name, st) -> float | None:
        """12-22: a station that stands beside no unit (its records stand on a plain bench; or pads beside such a station): the body faces
        the bench its records stand on, square to the bench edge (the rooms' benches run along x and y): the axis direction nearest to
        the line from the standing cell to the middle of the records.  None when the station names no records either."""
        m = re.match(r"beside (\S+)", st.get("how") or "")
        for s in (name, m.group(1) if m else None):
            P = [r["M"] for r in (self.placement.get("placed") or {}).values() if s and r.get("place") == s and r.get("M") is not None]
            if P:
                c = np.mean([[float(M[0][3]), float(M[1][3])] for M in P], axis=0)
                d = c - np.asarray(self.stations[s if s in self.stations else name]["xy"], float)
                if float(np.hypot(*d)) < 1e-6:
                    return None
                return (0.0 if d[0] > 0 else math.pi) if abs(d[0]) >= abs(d[1]) else math.copysign(math.pi / 2, d[1])
        return None

    # ---- stage poses -------------------------------------------------------------------------------------------------------------
    def stage_poses(self, paths) -> dict:
        """{prim path (in the room stage): (pos xyz, quat xyzw)} of the composed stage (pxr; opens the stage once)."""
        if self._poses is None:
            from pxr import Usd, UsdGeom

            self._stage = Usd.Stage.Open(self.lab["stage"])
            self._xc = UsdGeom.XformCache(Usd.TimeCode.Default())
            self._poses = {}
        out = {}
        for p in paths:
            if p in self._poses:
                out[p] = self._poses[p]
                continue
            prim = self._stage.GetPrimAtPath(p)
            if not prim or not prim.IsValid():
                out[p] = None
                continue
            M = self._xc.GetLocalToWorldTransform(prim)
            t = M.ExtractTranslation()
            q = M.ExtractRotationQuat()
            im = q.GetImaginary()
            v = ((float(t[0]), float(t[1]), float(t[2])), (float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())))
            self._poses[p] = v
            out[p] = v
        return out

    def stage_children(self, folder: str) -> list:
        """Names of the prims under /World/L6/<folder> of the stage."""
        self.stage_poses([])
        p = self._stage.GetPrimAtPath(f"/World/L6/{folder}")
        return [c.GetName() for c in p.GetChildren()] if p and p.IsValid() else []


@lru_cache(maxsize=4)
def load(lab_name: str) -> Room:
    from . import LABS

    return Room(LABS[lab_name])
