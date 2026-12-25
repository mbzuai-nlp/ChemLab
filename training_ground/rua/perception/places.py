"""B4: object IDENTITY for the 'detector' provider by PLACE: "the lab record says tube 3 is in rack slot 3, so look in slot 3".

Look-alike containers (four white 15 mL tubes, two clear GL45 bottles) cannot be told apart by any text query (measured 12-05:
0/6 .. 0/12), and the instruction names them by chemlab id, which is not visible.  A person finds 'qtube15_3' by its place.  This
module gives policy code exactly that, as tools of the `vision` object (X-Harness ToolBox, category 'identity'):

  vision.place_xyz(place, T_world_base)            nominal point of a place (the lab MAP, not a measurement)
  vision.where_is(obj_id)                          the text world's place of a container (+ what this program moved)
  vision.bind_object(obj_id, camera, T_world_base, tcp_xyz=None, gate_m=None)
                                                   the detection of obj_id at its place -> refined pose, or the map point with
                                                   detected: False
  vision.note_picked(obj_id) / vision.note_released(obj_id, tcp_xyz, T_world_base)
                                                   carry identity through the episode for what the program itself moved

Inputs, and ONLY these (a reviewer can check this file: it imports json, pathlib, numpy and, in make_binder, the harness-side
rua.perception.text_world; nothing of rua.isaac, no host client, no truth provider):
  * the static place map rua/perception/data/places_<scene>.json (built by place_map_build.py from the exported stage's fixed
    props + the frozen catalog / layout rules; no live object pose),
  * the text world's ledger (rua.perception.text_world, given in by the harness: id -> place, type, family),
  * frames and detections (the provider's own get_scene_graph on the camera dict the program passes),
  * proprioception the program passes (T_world_base from obs['base'], the TCP point from obs['tcp']).
Never: simulator object poses, held flags, joint values, checker fields.

Binding rule (bind_object): query the container's family word ('tube', 'bottle') in the given camera; keep detections whose size
fits the catalog size of its type (footprint <= 2 r + 40 mm, visible height <= h + 50 mm) and whose top is within 60 mm of the
nominal top; a detection belongs to the place of the MAP nearest to it in x-y (every place of the map, occupied or not, so a
look-alike in the next slot snaps to its own slot); it is bound to obj_id when that nearest place is obj_id's place and it lies
within the gate (default min(GATE_M, 0.45 x the distance to the nearest other place)).  GATE_M = 40 mm: the measured centre x-y
error is p90 26 mm (bottles, scene camera 424 px) / 7-10 mm (wrist), report_v2.json.  Returned xyz: x, y of the detection's centre
estimate, z = support + half the catalog height (the detector's z is the visible top when it looks down); the raw detection is in
`detection`.  No fitting detection -> xyz = the map point (support + half height) with detected: False, so code can still act and
verify by touch / gripper width.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
GATE_M = 0.040
NEIGHBOUR_FRAC = 0.45
SIZE_SLACK_M, HEIGHT_SLACK_M, TOP_TOL_M = 0.040, 0.050, 0.060
CATEGORY = "identity"


def load_place_map(scene=None, task=None, path=None):
    """The place map of a scene (by name) or of a task (the map whose `tasks` lists it); None when there is none."""
    if path:
        return json.loads(Path(path).read_text())
    for p in sorted(DATA.glob("places_*.json")):
        pm = json.loads(p.read_text())
        if (scene and pm.get("scene") == scene) or (task and task in (pm.get("tasks") or ())):
            return pm
    return None


def _T(T_world_base):
    T = np.asarray(T_world_base, float).reshape(4, 4)
    return T, np.linalg.inv(T)


def _apply(T, p):
    return (T @ np.r_[np.asarray(p, float)[:3], 1.0])[:3]


def _r(v, n=4):
    return [round(float(x), n) for x in v]


class PlaceBinder:
    """Per-episode identity by place.  `vision`: the detector Perception (its get_scene_graph is used and budgeted as usual)."""

    def __init__(self, place_map, ledger, vision=None):
        self.map = place_map or {"places": {}, "labware": {}}
        self.places = self.map.get("places") or {}
        self.labware = self.map.get("labware") or {}
        self.objects = {k: dict(v) for k, v in ((ledger or {}).get("objects") or {}).items()}
        self.ledger_source = (ledger or {}).get("source")
        self.vision = vision
        self.moved = {}                        # id -> {"place", "xyz_world"?}: what this program moved (note_picked / note_released)
        self._xy = {k: np.asarray(v["xyz"][:2], float) for k, v in self.places.items()}
        from rua.perception.holders import HolderLocator  # 12-06: things in holders (rack slots, tube holders)
        self.holders = HolderLocator(self.map, vision) if self.map.get("holders") else None
        from rua.perception.parts import PartLocator      # 12-06 (door / press): fixed instrument parts and panel keys
        self.parts = PartLocator(self.map, vision) if self.map.get("instruments") else None
        if self.parts is not None and not self.parts.inst:
            self.parts = None
        from rua.perception.obstacles import ObstacleLocator   # 12-07: obstacle boxes for move plan "joint" (map + depth)
        self.obstacles = ObstacleLocator(self.map, self.parts) if (self.map.get("obstacles") or {}).get("items") else None

    # ---- the map ------------------------------------------------------------------------------------------------------
    def place_xyz(self, place, T_world_base):
        """Nominal point of a place in the action frame (x, y of the spot, z = the support its base rests on): from the lab MAP
        (static layout), NOT a measurement of anything standing there.  -> {place, xyz, support_z, kind, nominal: True} or None."""
        row = self.places.get(str(place))
        if row is None:
            return None
        _, Tinv = _T(T_world_base)
        p = _apply(Tinv, row["xyz"])
        return {"place": str(place), "xyz": _r(p), "support_z": None if row.get("support_z") is None else round(float(p[2]), 4),
                "kind": row["kind"], "nominal": True, "approx": bool(row.get("approx"))}

    def nearest_place(self, xyz_world, exclude=None):
        best, d = None, float("inf")
        q = np.asarray(xyz_world[:2], float)
        for k, xy in self._xy.items():
            if k == exclude:
                continue
            e = float(np.hypot(*(xy - q)))
            if e < d:
                best, d = k, e
        return best, d

    # ---- the ledger + what the program moved --------------------------------------------------------------------------
    def where_is(self, obj_id):
        """Where the text world says obj_id is (its place at the start of this step), overridden by what this program reported
        with note_picked / note_released.  -> {id, place, type, family, word, source} or None (id unknown to the text world)."""
        o = self.objects.get(str(obj_id))
        if o is None:
            return None
        out = {"id": str(obj_id), "place": o.get("place"), "type": o.get("type"), "family": o.get("family"), "word": o.get("word"),
               "source": "text world at the start of this step"}
        m = self.moved.get(str(obj_id))
        if m is not None:
            out["place"] = m["place"]
            out["source"] = "this program: " + m["how"]
        return out

    def note_picked(self, obj_id):
        """Tell the binder the program picked obj_id (it is in the gripper from now on).  Bookkeeping only: nothing is checked."""
        self.moved[str(obj_id)] = {"place": "gripper", "how": "note_picked"}
        return self.where_is(obj_id)

    def note_released(self, obj_id, tcp_xyz, T_world_base):
        """Tell the binder the program released obj_id with the TCP at tcp_xyz (action frame).  Its place becomes the map place
        nearest to that point when it lies within 0.45 x that place's neighbour distance, else a free point 'released@x,y'."""
        Tw, _ = _T(T_world_base)
        w = _apply(Tw, tcp_xyz)
        k, d = self.nearest_place(w)
        row = self.places.get(k) if k else None
        if row is not None and d <= NEIGHBOUR_FRAC * float(row.get("nearest_place_m") or 2 * GATE_M):
            self.moved[str(obj_id)] = {"place": k, "how": "note_released at map place"}
        else:
            name = "released@%.3f,%.3f" % (w[0], w[1])
            self.moved[str(obj_id)] = {"place": name, "how": "note_released (free point)", "xyz_world": _r(w)}
        return self.where_is(obj_id)

    # ---- binding ------------------------------------------------------------------------------------------------------
    def _size(self, obj):
        lw = self.labware.get(obj.get("type") or "") or {}
        return lw.get("height_m"), lw.get("radius_m")

    def nominal_world(self, obj_id, tcp_world=None):
        """(world xyz of the object's nominal centre, nominal top z, place, approx) or None."""
        w = self.where_is(obj_id)
        if w is None or w["place"] is None:
            return None
        h, _ = self._size(self.objects[str(obj_id)])
        place = w["place"]
        if place == "gripper":
            if tcp_world is None:
                return None
            return np.asarray(tcp_world, float), None, place, True
        m = self.moved.get(str(obj_id)) or {}
        if "xyz_world" in m:
            p = np.asarray(m["xyz_world"], float)
            return p, None, place, True
        row = self.places.get(place)
        if row is None:
            return None
        p = np.asarray(row["xyz"], float).copy()
        top = None
        if row.get("support_z") is not None and h:
            top = float(row["support_z"]) + float(h)
            p[2] = float(row["support_z"]) + 0.5 * float(h)
        return p, top, place, bool(row.get("approx")) or not h

    def bind_detections(self, obj_id, objects, T_world_base, tcp_xyz=None, gate_m=None):
        """The binding rule on a scene graph's objects (action frame) - pure function of its inputs (tests use recorded
        detections).  -> the bind_object result."""
        Tw, Tinv = _T(T_world_base)
        tcp_w = None if tcp_xyz is None else _apply(Tw, tcp_xyz)
        nom = self.nominal_world(obj_id, tcp_w)
        w = self.where_is(obj_id)
        if nom is None:
            return {"id": str(obj_id), "detected": False, "xyz": None, "place": None if w is None else w["place"],
                    "reason": "unknown id" if w is None else "place not in the map", "nominal": True}
        p_nom, top_nom, place, approx = nom
        out = {"id": str(obj_id), "place": place, "nominal_xyz": _r(_apply(Tinv, p_nom)), "approx": approx,
               "where_source": w["source"]}
        if place == "gripper":
            out.update({"detected": False, "xyz": out["nominal_xyz"], "nominal": True,
                        "reason": "in the gripper (note_picked): the TCP point, not the object's centre"})
            return out
        h, r = self._size(self.objects[str(obj_id)])
        row = self.places.get(place) or {}
        nb = row.get("nearest_place_m")
        gate = float(gate_m) if gate_m is not None else GATE_M
        if nb and place in self.places:
            gate = min(gate, NEIGHBOUR_FRAC * float(nb))
        cands = []
        for o in objects or []:
            pw = _apply(Tw, o["xyz"])
            d = float(np.hypot(*(pw[:2] - p_nom[:2])))
            fit = []
            if r and float(o.get("major_m") or 0.0) > 2 * r + SIZE_SLACK_M:
                fit.append("too wide")
            if h and float((o.get("extent") or [0, 0, 0])[2]) > h + HEIGHT_SLACK_M:
                fit.append("too tall")
            if top_nom is not None and o.get("z_top") is not None and abs(float(o["z_top"]) + Tw[2, 3] - top_nom) > TOP_TOL_M:
                fit.append("top height")
            if place in self.places:
                k, _ = self.nearest_place(pw)
                if k != place:
                    fit.append("nearer to " + str(k))
            if d > gate:
                fit.append("outside gate")
            cands.append((d, -float(o.get("score") or 0.0), o, pw, fit))
        good = sorted([c for c in cands if not c[4]], key=lambda c: (c[0], c[1]))
        out["gate_m"] = round(gate, 4)
        out["n_detections"] = len(cands)
        if not good:
            near = sorted(cands, key=lambda c: c[0])[:3]
            out.update({"detected": False, "xyz": out["nominal_xyz"], "nominal": True,
                        "reason": "no fitting detection at the place (map point returned: verify by touch / gripper width)",
                        "rejected": [{"dist_m": round(c[0], 4), "why": c[4], "score": c[2].get("score")} for c in near]})
            return out
        d, _, o, pw, _ = good[0]
        p_ref = np.array([pw[0], pw[1], p_nom[2]])
        out.update({"detected": True, "nominal": False, "xyz": _r(_apply(Tinv, p_ref)), "dist_m": round(d, 4),
                    "score": o.get("score"), "z_top": o.get("z_top"), "extent": o.get("extent"), "label": o.get("label"),
                    "n_fitting": len(good), "detection": {k: o.get(k) for k in ("id", "xyz", "xyz_surface", "z_top", "extent",
                                                                                 "major_m", "minor_m", "score")}})
        return out

    def bind_in_holder(self, obj_id, camera, T_world_base, dets=None):
        """obj_id's place is a seat of a holder (rack slot, tube holder): holder fit -> slot point -> depth blob
        (rua.perception.holders).  -> the bind_object result (action frame), or None when the place is not a holder seat or the
        camera has no depth.  detected True with source 'holder_depth' only when the slot reads occupied in depth."""
        w = self.where_is(obj_id)
        if self.holders is None or w is None or camera.get("depth") is None:
            return None
        hs = self.holders.slot_of_place(w["place"])
        if hs is None:
            return None
        holder, seat = hs
        h, r = self._size(self.objects[str(obj_id)])
        res = self.holders.observe(holder, camera, T_world_base, dets=dets, items={w["place"]: (r, h)}, only={w["place"]})
        Tw, Tinv = _T(T_world_base)
        s = (res.get("slots") or {}).get(w["place"])
        nom = self.nominal_world(obj_id)
        out = {"id": str(obj_id), "place": w["place"], "where_source": w["source"],
               "nominal_xyz": None if nom is None else _r(_apply(Tinv, nom[0])),
               "holder": {"name": holder, "seat": seat, "asset": res.get("asset"), "pose_source": (res.get("pose") or {}).get("pose_source"),
                          "xyz": None if not res.get("pose") else _r(_apply(Tinv, res["pose"]["xyz"])),
                          "yaw_deg_world": (res.get("pose") or {}).get("yaw_deg"),
                          "fit": {k: ((res.get("pose") or {}).get("fit") or {}).get(k) for k in
                                  ("ok", "why", "outside_frac", "partial_axes", "ambiguity_m", "shift_from_prior_m", "yaw_from_prior_deg", "score")}},
               "ms": res.get("ms")}
        if s is None:
            out.update({"detected": False, "xyz": out["nominal_xyz"], "nominal": True, "occupied": None, "reason": res.get("why")})
            return out
        top = None if s.get("top_z") is None else round(float(_apply(Tinv, [s["xyz"][0], s["xyz"][1], s["top_z"]])[2]), 4)
        out.update({"xyz": _r(_apply(Tinv, s["xyz"])), "slot_xyz": _r(_apply(Tinv, s["slot_xyz"])), "xy_source": s["xy_source"],
                    "slot_source": s["slot_source"], "occupied": s["occupied"], "confidence": s["confidence"], "top_z": top,
                    "top_source": s["top_source"], "evidence": s["evidence"]})
        if s["occupied"] and s["xy_source"] == "depth_blob":
            out.update({"detected": True, "nominal": False, "source": "holder_depth"})
        else:
            out.update({"detected": False, "nominal": s["slot_source"] == "static_map",
                        "source": "holder_fit" if s["slot_source"] == "holder_fit" else "static_map",
                        "reason": ("the slot reads EMPTY in depth" if s["occupied"] is False else
                                   (s.get("why") or "occupied but no blob")) + "; xyz = the %s slot point" % s["slot_source"].replace("_", " ")})
        return out

    def bind_object(self, obj_id, camera, T_world_base, tcp_xyz=None, gate_m=None):
        """Find obj_id by its PLACE: the text world's place of obj_id (where_is), the detection of its family word nearest that
        place in this camera (size, top-height and nearest-place gates), refined pose -> {id, place, detected, xyz (action
        frame; x, y measured, z = support + half the catalog height), nominal_xyz (the map point), dist_m, score, ...}.  When
        nothing fitting is detected there (e.g. a white tube in a white rack): xyz = the map point, detected: False - act on
        it and verify by touch / gripper width.  camera = obs['cameras'][name]; T_world_base = obs['base']['T_world_base'];
        tcp_xyz = obs['tcp']['xyz'] (needed only for an object in the gripper).  Uses one vision call.
        12-06: when the place is a seat of a holder (rack slot, tube holder; place map `holders`), first bind_in_holder: the
        holder is found and fitted, the slot point follows the holder, and depth says whether something stands in the slot
        (detected True, source 'holder_depth', xyz from the depth blob, top_z); if the slot reads empty / unseen, the
        family-word detection is tried and, failing that, the holder-fit slot point is returned (detected False, occupied
        False | None).  Up to two vision calls."""
        w = self.where_is(obj_id)
        if w is None or self.vision is None or w["place"] == "gripper":
            return self.bind_detections(obj_id, [], T_world_base, tcp_xyz, gate_m)
        hb = self.bind_in_holder(obj_id, camera, T_world_base)          # a holder seat: rack -> slot -> depth blob (1 vision call)
        if hb is not None and hb.get("detected"):
            return hb
        sg = self.vision.get_scene_graph(camera["rgb"], camera.get("depth"), camera["K"], camera["T_w2c"], [w["word"]])
        out = self.bind_detections(obj_id, sg.get("objects") or [], T_world_base, tcp_xyz, gate_m)
        if hb is not None and not out.get("detected"):
            out = dict(hb, rejected=out.get("rejected"))                 # the holder's reading (fit slot point / empty) beats the map
        return out

    def tools(self):
        """{name: bound method} for the X-Harness ToolBox (category 'identity')."""
        out = {"place_xyz": self.place_xyz, "where_is": self.where_is, "bind_object": self.bind_object,
               "note_picked": self.note_picked, "note_released": self.note_released}
        if self.parts is not None:                        # 12-06: part_xyz / part_state / key_xyz (rua.perception.parts)
            out.update(self.parts.tools())
        if self.obstacles is not None:                    # 12-07: obstacles (rua.perception.obstacles)
            out.update(self.obstacles.tools())
        return out


def make_binder(vision, row_meta=None, ledger=None, place_map=None):
    """Binder for one step episode: ledger from the text world (rua.perception.text_world.ledger_for_step(row_meta)) unless
    given; place map of the row's task.  None when the task has no place map."""
    if ledger is None and row_meta is not None:
        from rua.perception.text_world import ledger_for_step
        ledger = ledger_for_step(row_meta)
    if place_map is None and row_meta is not None:
        place_map = load_place_map(task=row_meta.get("task"))
    if place_map is None:
        return None
    return PlaceBinder(place_map, ledger, vision)

