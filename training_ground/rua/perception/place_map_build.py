"""Build the static PLACE MAP of one exported scene (offline, CPU, matterix python for pxr).

    PY=$RL_SIM_PY
    $PY -m rua.perception.place_map_build --export rua/results/1205_1525/ue5_frames/export --scene rua_icp121 \
        --trace rua/results/1205_1525/hosts/traces_1120_1150/world_trace_l4_icp_wastewater_2.json

Output: rua/perception/data/places_<scene>.json (read by rua.perception.places at run time; no pxr needed there).

What a place is: the chemlab text world's name of a spot where a container stands ("analysis_pad:P2", "quant_rack:Q3",
"analysis_clamp:C1", "shimadzu_icpe9800:sample", ...) -> a nominal WORLD point (x, y of the spot's centre; z = the support height
the container's base rests on) - what a person knows from the lab map.  Sources, per field (each place row names its own):

  * pads `<place>:<Pn|Rn>`: the stage prim `RigidObjects_Prop_pad_<place>_<pos>` of the exported stage (stage_flat.usdc, the
    authored layout pose; pads are fixed props, not in the pose packet) -> x, y; support z = prim z + PAD_TOP_M (0.005, frozen
    scene_builder.py: the pad plate's top).
  * rack slots `<place>:<pos>`: the holder prim `RigidObjects_Labware_holder_<holder>` (fixed, not in the packet) -> origin + yaw;
    the holder asset's seat table in the frozen catalog (matterix_assets/data/chemsim_labware/labware_index.json, `seats[*].pos`,
    holder frame) -> the slot offset; which position sits in which seat = the frozen layout code's rule, copied here as data:
      quant_r15 (labware.nalgene_unwire_rack_20mm_5970_0020): Q1..Q10 -> the seats with robot_use true, in catalog order
        (layout2_places.py HOLDER_PLACES['quant_r15'], doc of QUANT_RACKS);
      quant_r50 (labware.belart_nowire_rack_30mm): Q13 A1, Q14 A3, Q15 A5, Q16 A7 (layout2_places.QUANT_R50_SEATS);
      station racks tr_<place> (labware.belart_nowire_rack_30mm): position name = seat name (ASSUMED from layout2_places
        rack_holder / _holder_plan, not checked against a placed object in this scene).
    support z = holder z + seat z.
  * clamps `<station>_clamp:C1`: the midpoint of the clamp's two jaw prims (`Articulations_Clamp_clamp_<station>/jaw_left|right`)
    in the exported layout (the jaws close symmetrically, so the midpoint does not move); support z = None (the clamp holds the
    container by its body; the point is the jaw height).
  * instrument slots `<iid>:<slot>`: the pad prim `RigidObjects_Prop_pad_<iid>_<slot>` (+ PAD_TOP_M) or, when a tube holder stands
    on it (`RigidObjects_Labware_holder_tube_<iid>_<slot>`), the holder origin; flagged `approx: true` (seat inside the holder not
    resolved).
  * the gripper is not a place of the map (it moves): rua.perception.places uses the TCP (proprioception) for it.

  * holders (for rua.perception.holders): one row per fixed holder prim `RigidObjects_Labware_holder_<name>`: its PRODUCT
    (asset) identified by GEOMETRY - the prim's own mesh names and its bounding box in the holder frame compared with every holder
    asset of the frozen catalog that has a seat table (+ the two Bel-Art 18796-0000 configurations, whose rows the frozen
    tube_holder.py adds at run time: TUBE_HOLDER_18796 below) -, the asset's footprint / top height (bbox of the asset file, holder
    frame), its seat table, the layout pose (origin + yaw: the PRIOR the perception tool refines from the image), and which place
    sits in which seat.  The name rule of holder_place() is kept only as a cross-check (`asset_by_name`).
Never used: the export's pose_packet / bodies (live poses), any container or cap prim (RigidObjects_Labware_<container id>), joint
values.  `labware` = catalog height / radius of the container types the text world names in the trace (containers_touched[*].type).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
import sys

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

SNAP = WH.SNAPSHOT
CATALOG = SNAP / "matterix_root/source/matterix_assets/data/chemsim_labware/labware_index.json"
STORAGE_INDEX = SNAP / "matterix_root/source/matterix_assets/data/chemsim_storage/storage_index.json"   # 12-06: storage props
# 12-06: place names of station fixtures, copied as data from the frozen layout: stations_more.py CLAMP_PLACES_FALLBACK (station -> clamp
# place; the icp scene only had analysis / bench, whose names equal the station) and chemlab layout.SYRINGE_STANDS (place -> station)
CLAMP_PLACE = {"fume_hood": "hood_clamp", "workup": "workup_clamp", "analysis": "analysis_clamp", "bench": "bench_clamp"}
STAND_PLACE = {"analysis": "analysis_syringe_stand", "fume_hood": "hood_syringe_stand", "prep": "prep_syringe_stand",
               "bench": "bench_syringe_stand"}
SLOT_KINDS = ("surface", "hole", "plate_slot", "clamp", "storage", "slot")    # where a container is set down (not ports / mounts)
SLOTS_INDEX = SNAP / "matterix_root/source/matterix_assets/data/chemsim_articulated/slots_index.json"   # 12-06: instrument slots
PAD_TOP_M = 0.005                                      # frozen scene_builder.py PAD_TOP_M
ENV = "/World/envs/env_0/"
RACK20 = "labware.nalgene_unwire_rack_20mm_5970_0020"
RACK30 = "labware.belart_nowire_rack_30mm"
QUANT_R50_SEATS = {"Q13": "A1", "Q14": "A3", "Q15": "A5", "Q16": "A7"}
OUT_DIR = Path(__file__).resolve().parent / "data"
ASSET_ROOT = CATALOG.parent.parent                     # catalog usd paths are relative to matterix_assets/data
TUBE_HOLDER_18796 = {                                  # frozen chemlab_embodied/tube_holder.py (TYPES, USD, SEATS, HEIGHT_M, row())
    "labware.belart_18796_tube_holder_15ml": {"usd": "chemsim_labware/belart_18796_tube_holder/body_15.usda",
                                               "seats": {"t15": {"pos": [0.0, 0.0, 0.00415]}}, "holds": ["labware.falcon_tube_15ml"],
                                               "maker": "SP Bel-Art", "model": "15 & 50 ml Tube Holder (15 ml configuration)",
                                               "catalogue_no": "18796-0000", "height_m": 0.0673, "radius_m": 0.0381},
    "labware.belart_18796_tube_holder_50ml": {"usd": "chemsim_labware/belart_18796_tube_holder/body_50.usda",
                                               "seats": {"t50": {"pos": [0.0, 0.0, 0.01566]}}, "holds": ["labware.falcon_tube_50ml"],
                                               "maker": "SP Bel-Art", "model": "15 & 50 ml Tube Holder (50 ml configuration)",
                                               "catalogue_no": "18796-0000", "height_m": 0.0673, "radius_m": 0.0381}}
GEOM_TOL_M = 0.004


def _yaw(m):
    r = m.ExtractRotationMatrix()
    return math.atan2(r[0][1], r[0][0])                  # USD row vectors: row 0 = the image of the local x axis


def _local_to_world(o, yaw, p):
    c, s = math.cos(yaw), math.sin(yaw)
    return [o[0] + c * p[0] - s * p[1], o[1] + s * p[0] + c * p[1], o[2] + p[2]]


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def holder_slots(holder, asset, seats):
    """[(position, seat)] of one holder instance (rules: module doc)."""
    if holder == "quant_r15":
        robot = [k for k, v in seats.items() if v.get("robot_use")]
        return [(f"Q{i + 1}", s) for i, s in enumerate(robot[:10])]
    if holder == "quant_r50":
        return list(QUANT_R50_SEATS.items())
    if holder.startswith("tr_"):
        return [(k, k) for k in seats]
    return []


def holder_place(holder):
    if holder.startswith("quant_r"):
        return "quant_rack", RACK20 if holder == "quant_r15" else RACK30
    if holder.startswith("tr_"):
        return holder[3:], RACK30
    return None, None


def _local_bbox(prim):
    """Axis-aligned box of the prim's rendered geometry in the prim's OWN frame (mesh points / gprim box corners mapped by
    world -> prim; BBoxCache.ComputeUntransformedBound gave world-aligned ranges for rotated prims)."""
    from pxr import Gf, Usd, UsdGeom
    xc = UsdGeom.XformCache()
    inv = xc.GetLocalToWorldTransform(prim).GetInverse()
    bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    pts = []
    for g in Usd.PrimRange(prim):
        if not g.IsA(UsdGeom.Gprim) or g.GetName() == "collisions" or "/collisions" in str(g.GetPath()):
            continue
        im = UsdGeom.Imageable(g)
        if im.ComputeVisibility() == UsdGeom.Tokens.invisible or im.ComputePurpose() not in ("default", "render"):
            continue
        M = xc.GetLocalToWorldTransform(g) * inv
        if g.IsA(UsdGeom.Mesh):
            P = UsdGeom.Mesh(g).GetPointsAttr().Get() or []
            pts += [M.Transform(Gf.Vec3d(*q)) for q in P]
        else:
            r = bc.ComputeLocalBound(g).GetRange()
            lo, hi = r.GetMin(), r.GetMax()
            pts += [M.Transform(Gf.Vec3d(x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    if not pts:
        return [0.0] * 3, [0.0] * 3
    return [min(q[i] for q in pts) for i in range(3)], [max(q[i] for q in pts) for i in range(3)]


def _mesh_names(prim):
    return sorted(c.GetName() for c in prim.GetChildren() if c.GetName() not in ("Looks", "collisions"))


def holder_assets(cat):
    """{type_id: {row, bbox (min, max, holder frame), names}} of every holder asset with a seat table (catalog + 18796)."""
    from pxr import Usd
    rows = {k: v for k, v in cat.items() if isinstance(v, dict) and v.get("seats") and v.get("usd")}
    rows.update(TUBE_HOLDER_18796)
    out = {}
    for t, r in rows.items():
        f = ASSET_ROOT / r["usd"]
        if not f.exists():
            continue
        st = Usd.Stage.Open(str(f))
        dp = st.GetDefaultPrim() or next(iter(st.GetPseudoRoot().GetChildren()), None)
        if dp is None:
            continue
        lo, hi = _local_bbox(dp)
        out[t] = {"row": r, "bbox": (lo, hi), "names": _mesh_names(dp)}
    return out


def identify_holder(prim, assets):
    """The asset whose bbox (holder frame) matches the prim's within GEOM_TOL_M on every side, mesh names breaking ties.
    -> (type_id | None, bbox, candidates)."""
    lo, hi = _local_bbox(prim)
    names = _mesh_names(prim)
    cands = []
    for t, a in assets.items():
        e = max(abs(x - y) for x, y in zip(lo + hi, list(a["bbox"][0]) + list(a["bbox"][1])))
        if e <= GEOM_TOL_M:
            cands.append((0 if a["names"] == names else 1, e, t))
    cands.sort()
    return (cands[0][2] if cands else None), (lo, hi), [c[2] for c in cands]


def holders_section(st, kids, places, cat, moving):
    """Rows of every fixed holder prim (module doc, 'holders')."""
    from pxr import UsdGeom
    xc = UsdGeom.XformCache()
    assets = holder_assets(cat)
    out = {}
    for n, p in sorted(kids.items()):
        mh = re.fullmatch(r"RigidObjects_Labware_holder_(.+)", n)
        if not mh or mh.group(1) in moving:
            continue
        holder = mh.group(1)
        t, (lo, hi), cands = identify_holder(p, assets)
        m = xc.GetLocalToWorldTransform(p)
        o = list(m.ExtractTranslation())
        yaw = _yaw(m)
        _, by_name = holder_place(holder)
        row = {"prim": ENV + n, "asset": t, "asset_candidates": cands, "asset_by_name": by_name,
               "origin_xyz": _r(o), "yaw_deg": round(math.degrees(yaw), 3),
               "bbox_local_min": _r(lo), "bbox_local_max": _r(hi), "slots": {}, "source": {
                   "pose": "stage prim %s%s (layout pose of a fixed prop: the PRIOR)" % (ENV, n),
                   "asset": "geometry match (bbox in the holder frame within %.0f mm + mesh names) against the frozen catalog's "
                            "holder assets" % (GEOM_TOL_M * 1e3)}}
        if t is not None:
            a = assets[t]["row"]
            row.update({"class": a.get("class") or ("tube_holder" if t in TUBE_HOLDER_18796 else None), "kind": a.get("kind"),
                        "product": " ".join(str(a.get(k) or "") for k in ("maker", "model", "catalogue_no")).strip(),
                        "height_m": round(hi[2], 4), "seats": {k: _r(v["pos"]) for k, v in a["seats"].items()},
                        "holds": {h: {"height_m": (cat.get(h) or {}).get("height_m"), "radius_m": (cat.get(h) or {}).get("radius_m")}
                                  for h in (a.get("holds") or [])}})
            if not row["holds"]:                      # no 'holds' list: the catalog items whose fits tags meet the seats' tags
                tags = {f for v in a["seats"].values() for f in (v.get("fits") or [])}
                row["holds"] = {k: {"height_m": e.get("height_m"), "radius_m": e.get("radius_m")} for k, e in cat.items()
                                if isinstance(e, dict) and not e.get("seats") and tags & set(e.get("fits") or [])}
                row["source"]["holds"] = "catalog items whose fits tags meet the seats' fits tags (%s)" % ", ".join(sorted(tags))
            for k, v in places.items():
                if v.get("holder") == holder and v.get("seat") in row["seats"]:
                    row["slots"][k] = v["seat"]
            if not row["slots"] and len(row["seats"]) == 1:
                for k, v in places.items():           # a single-seat holder standing on an instrument slot pad
                    if v.get("kind") == "instrument_slot" and math.hypot(v["xyz"][0] - o[0], v["xyz"][1] - o[1]) < 0.005:
                        row["slots"][k] = next(iter(row["seats"]))
        out[holder] = row
    return out


# ---- 12-06 (door / press, round 1206_2200): fixed instrument PARTS of every instrument of the scene ---------------------------------
# What a person knows of an instrument standing at a known place: its PRODUCT geometry.  Source: the frozen snapshot's articulated
# model of the product (its URDF: links, collision boxes, joint type / axis / travel) and its panel input map, read through the
# frozen gestures module's pure-Python helpers (no Isaac, no scene state): handle_box (the part a hand takes), link_frames at the
# all-zero joint state (the catalogue's rest geometry), _press_targets (key face point, press axis, footprint, travel).  Placed in
# the world by the instrument prim's LAYOUT pose (stage_flat.usdc, the authored pose of a fixed instrument = the PRIOR; the run-time
# tool may refine its position from depth).  Never read: the export's pose packet / joint values / link poses.
PART_WORDS = ("door", "drawer", "lid", "sash", "cover", "hatch")        # moving parts a hand opens / closes (name rule, any product)
PART_NOT = ("screw", "foot", "actuator", "handle", "latch", "knob", "lever", "button", "key")
PART_MIN_TRAVEL = {"prismatic": 0.01, "revolute": 0.1}   # shorter travels are buttons / catches, not doors
MAX_BODY_BOXES = 60


def _offline_geometry():
    """(gestures, st_geom) of the FROZEN snapshot, imported without Isaac (the same environment rua.isaac.index sets up)."""
    import contextlib
    import io
    import os
    import sys
    import types
    os.environ.setdefault("CHEMLAB_GESTURE_CLASS_TABLE", str(SNAP / "gestures" / "class_table.json"))
    os.environ.setdefault("MATTERIX_PATH", str(SNAP / "matterix_root"))
    os.environ.setdefault("CHEMISTRY_SIM_PATH", str(WH.CHEMSIM))
    if "matterix_tasks" not in sys.modules:
        pkg = types.ModuleType("matterix_tasks")
        pkg.__path__ = [str(SNAP / "matterix_root" / "source" / "matterix_tasks" / "matterix_tasks")]
        sys.modules["matterix_tasks"] = pkg
    p = str(SNAP / "chemsim" / "chemlab")
    if p not in sys.path:
        sys.path.insert(0, p)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from matterix_tasks.chemlab_embodied import gestures as G
        from matterix_tasks.chemlab_embodied import st_geom as SG
    return G, SG


def _box_rows(G, SG, iid, lf, link, links):
    out = []
    for xyz, rpy, size in links.get(link) or []:
        lp, lR = lf[link]
        R = SG.mm(lR, SG.rpy_mat(*rpy))
        out.append({"link": link, "c": _r(SG.add(lp, SG.mv(lR, xyz)), 5), "R": [_r(row, 6) for row in R],
                    "h": _r([s / 2 for s in size], 5)})
    return out


def instrument_geometry(G, SG, iid):
    """Asset-frame product geometry of one instrument: body boxes (links that never move), parts (door / drawer / lid / sash /
    cover / hatch joints: type, axis, travel, the moving part's boxes at the rest state, the handle box) and panel keys."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        joints, links = G._urdf(iid)
        if joints is None:
            return None
        lf = G.link_frames(iid, {})
        moving = set()
        for c, j in joints.items():
            if j["type"] != "fixed":
                moving |= set((G.joint_info(iid, j["name"]) or {}).get("subtree") or [c])
        body = [b for ln in links if ln not in moving for b in _box_rows(G, SG, iid, lf, ln, links)]
        body.sort(key=lambda b: -b["h"][0] * b["h"][1] * b["h"][2])
        parts = {}
        for c, j in joints.items():
            name = j["name"][:-6] if j["name"].endswith("_joint") else j["name"]
            if j["type"] not in ("prismatic", "revolute") or not any(w in name for w in PART_WORDS) or any(w in name for w in PART_NOT):
                continue
            if j["parent"] in moving:                 # a part riding on another moving part: its pose depends on that one
                continue
            if float(j.get("upper") or 0.0) - float(j.get("lower") or 0.0) < PART_MIN_TRAVEL[j["type"]]:
                continue
            pp, pR = lf[j["parent"]]
            xyz, rpy = j["origin"]
            R0 = SG.mm(pR, SG.rpy_mat(*rpy))
            hb = G.handle_box(iid, j["name"])
            leaf = [b for ln in G.fixed_subtree(iid, j["name"]) for b in _box_rows(G, SG, iid, lf, ln, links)]
            if not leaf:
                continue
            row = {"joint": j["name"], "child": c, "type": j["type"], "axis": _r(SG.mv(R0, j["axis"]), 6),
                   "axis_point": _r(SG.add(pp, SG.mv(pR, xyz)), 5), "lower": j.get("lower"), "upper": j.get("upper"),
                   "leaf_boxes": leaf}
            if hb is not None and hb["link"] in lf:
                hl = _box_rows(G, SG, iid, lf, hb["link"], {hb["link"]: [(hb["xyz"], hb["rpy"], hb["size"])]})[0]
                row["handle"] = dict(hl, how=hb["how"])
            parts[name] = row
        keys = {}
        T = G._press_targets(iid)
        for k, t in (T or {}).items():
            if k.startswith("_") or not isinstance(t, dict):
                continue
            keys[k] = {"kind": t.get("kind"), "gesture": t.get("gesture"), "point": _r(t["point"], 5), "axis": _r(t["axis"], 6),
                       "lo": None if t.get("lo") is None else _r(t["lo"], 5), "hi": None if t.get("hi") is None else _r(t["hi"], 5),
                       "travel_m": None if t.get("travel") is None else round(float(t["travel"]), 5)}
    lo_ = [min(b["c"][i] - max(b["h"]) for b in body) for i in range(3)] if body else [0.0] * 3
    hi_ = [max(b["c"][i] + max(b["h"]) for b in body) for i in range(3)] if body else [0.0] * 3
    return {"body_boxes": body[:MAX_BODY_BOXES], "parts": parts, "keys": keys,
            "centre_asset": _r([(a + c) / 2 for a, c in zip(lo_, hi_)], 4)}


def instruments_section(st, kids, instruments):
    from pxr import UsdGeom
    xc = UsdGeom.XformCache()
    try:
        G, SG = _offline_geometry()
    except Exception as exc:  # noqa: BLE001 - no product geometry: the map simply has no instruments section
        return {"_error": "product geometry not importable: %s" % exc}
    out = {}
    for iid in instruments:
        p = kids.get("Articulations_Equipment_" + iid)
        if p is None:
            continue
        try:
            geo = instrument_geometry(G, SG, iid)
        except Exception as exc:  # noqa: BLE001 - one product the helpers cannot read
            out[iid] = {"error": str(exc)[:200]}
            continue
        if geo is None or (not geo["parts"] and not geo["keys"]):
            continue
        m = xc.GetLocalToWorldTransform(p)
        r = m.ExtractRotationMatrix()
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, r[2][2]))))
        out[iid] = dict(geo, origin_xyz=_r(m.ExtractTranslation()), yaw_deg=round(math.degrees(_yaw(m)), 4), tilt_deg=round(tilt, 3),
                        source={"pose": "stage prim %sArticulations_Equipment_%s (layout pose of a fixed instrument: the PRIOR)" % (ENV, iid),
                                "geometry": "frozen articulated model of the product (URDF collision boxes, joint axis / travel at the "
                                            "all-zero rest state) + panel input map, via the frozen gestures helpers handle_box / "
                                            "link_frames / _press_targets (asset frame)"})
    return out


def build(export_dir, scene, trace_path=None):
    from pxr import Usd, UsdGeom
    export_dir = Path(export_dir)
    meta = json.loads((export_dir / "export.json").read_text())
    moving = {b["name"] for b in meta["pose_packet"]["bodies"]}      # names only: to REFUSE any prim that moves
    st = Usd.Stage.Open(str(export_dir / "stage_flat.usdc"))
    xc = UsdGeom.XformCache()
    cat = json.loads(CATALOG.read_text())
    kids = {p.GetName(): p for p in st.GetPrimAtPath(ENV.rstrip("/")).GetChildren()}
    instruments = sorted(n[len("Articulations_Equipment_"):] for n in kids if n.startswith("Articulations_Equipment_"))
    holder_assets_cache = holder_assets(cat)
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    storage = json.loads(STORAGE_INDEX.read_text()) if STORAGE_INDEX.exists() else {}
    places = {}

    def put(name, row):
        if name in places:
            raise ValueError("place %s twice" % name)
        places[name] = row

    for n, p in sorted(kids.items()):
        m = xc.GetLocalToWorldTransform(p)
        o = list(m.ExtractTranslation())
        src = "stage prim " + ENV + n
        mm = re.fullmatch(r"RigidObjects_Prop_pad_(.+)_([A-Za-z]+\d+)", n)
        if mm and not any(n.startswith(f"RigidObjects_Prop_pad_{iid}_") for iid in instruments):
            place, pos = mm.group(1), mm.group(2)
            if place in moving:
                continue
            put(f"{place}:{pos}", {"kind": "pad", "xyz": _r([o[0], o[1], o[2] + PAD_TOP_M]), "support_z": round(o[2] + PAD_TOP_M, 4),
                                   "source": src + " (x, y) + PAD_TOP_M 0.005 (frozen scene_builder.py)"})
            continue
        for iid in instruments:
            pre = f"RigidObjects_Prop_pad_{iid}_"
            if n.startswith(pre):
                slot = n[len(pre):]
                hn = f"RigidObjects_Labware_holder_tube_{iid}_{slot}"
                if hn in kids:
                    ho = list(xc.GetLocalToWorldTransform(kids[hn]).ExtractTranslation())
                    put(f"{iid}:{slot}", {"kind": "instrument_slot", "xyz": _r(ho), "support_z": round(ho[2], 4), "approx": True,
                                          "source": "stage prim " + ENV + hn + " origin (tube holder on the slot pad; seat inside the "
                                                    "holder not resolved)"})
                else:
                    put(f"{iid}:{slot}", {"kind": "instrument_slot", "xyz": _r([o[0], o[1], o[2] + PAD_TOP_M]),
                                          "support_z": round(o[2] + PAD_TOP_M, 4), "approx": True,
                                          "source": src + " (x, y) + PAD_TOP_M 0.005"})
        mh = re.fullmatch(r"RigidObjects_Labware_holder_(.+)", n)
        if mh:
            holder = mh.group(1)
            place, asset = holder_place(holder)
            if place is None or holder in moving:
                continue
            geo, _, _ = identify_holder(p, holder_assets_cache)
            if geo is not None and geo != asset:      # 12-06: the product by geometry wins over the name rule
                asset = geo
            seats = (cat.get(asset) or {}).get("seats") or {}
            yaw = _yaw(m)
            for pos, seat in holder_slots(holder, asset, seats):
                if seat not in seats:
                    continue
                w = _local_to_world(o, yaw, seats[seat]["pos"])
                put(f"{place}:{pos}", {"kind": "rack_slot", "xyz": _r(w), "support_z": round(w[2], 4), "holder": holder,
                                       "seat": seat, "assumed_mapping": holder.startswith("tr_"),
                                       "source": "%s origin + yaw %.1f deg; seat %s of %s (frozen labware_index.json); position->seat: "
                                                 "%s" % (src, math.degrees(yaw), seat, asset,
                                                         "assumed same name" if holder.startswith("tr_") else "layout2_places.py")
                                       + ("" if asset == holder_place(holder)[1] else "; asset identified by geometry (the name rule "
                                          "said %s)" % holder_place(holder)[1])})
        ms = re.fullmatch(r"Articulations_Stand_syringe_stand_(.+)_(\d+)", n)        # 12-06: syringe stand base plates
        if ms and ms.group(1) in STAND_PLACE:
            bp = st.GetPrimAtPath(ENV + n + "/stand/base")
            if bp:
                rg = bbc.ComputeWorldBound(bp).ComputeAlignedRange()
                lo, hi = rg.GetMin(), rg.GetMax()
                k = int(ms.group(2))
                put(f"{STAND_PLACE[ms.group(1)]}:{'base' if k == 1 else f'base_{k}'}",
                    {"kind": "stand_base", "xyz": _r([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]]), "support_z": round(hi[2], 4),
                     "approx": True, "source": src + "/stand/base: centre of the base plate's top (where on the plate a container stands "
                                                     "is not resolved); stand k -> position 'base' / 'base_k' (frozen usage); place name "
                                                     "from chemlab layout.SYRINGE_STANDS"})
        mt = re.fullmatch(r"RigidObjects_Storage_(.+)", n)                           # 12-06: storage props (trays) with slots
        if mt and mt.group(1) not in moving:
            for asset, e in storage.items():
                rows_ = [x for x in ((e.get("slots") or []) if isinstance(e, dict) else []) if x.get("place_id") == mt.group(1)
                         and not x.get("link")]
                if not rows_:
                    continue
                yaw = _yaw(m)
                for x in rows_:
                    w = _local_to_world(o, yaw, x.get("pos_link") or x["pos"])
                    put(f"{mt.group(1)}:{x['name']}", {"kind": "storage_slot", "xyz": _r(w), "support_z": round(w[2], 4),
                                                        "source": "%s origin + yaw %.1f deg; slot %s of %s (frozen storage_index.json)"
                                                                  % (src, math.degrees(yaw), x["name"], asset)})
                break
        mc = re.fullmatch(r"Articulations_Clamp_clamp_(.+)", n)
        if mc:
            jl, jr = st.GetPrimAtPath(ENV + n + "/jaw_left"), st.GetPrimAtPath(ENV + n + "/jaw_right")
            if jl and jr:
                a = list(xc.GetLocalToWorldTransform(jl).ExtractTranslation())
                b = list(xc.GetLocalToWorldTransform(jr).ExtractTranslation())
                put(f"{CLAMP_PLACE.get(mc.group(1), mc.group(1) + '_clamp')}:C1", {"kind": "clamp", "xyz": _r([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]),
                                                "support_z": None, "source": src + "/jaw_left + /jaw_right midpoint (layout pose)"})
    # 12-06 (real eyes): instrument slots with no pad prim (e.g. a balance pan): the frozen slots index (chemsim_slots.slots of
    # 'instrument.<iid>', asset frame, base at z = 0) on the instrument's FIXED base link, through the instrument prim's layout pose.
    # Slots on moving links (lifts, rotors, doors) are left out: their pose depends on joint values.
    slots_index = json.loads(SLOTS_INDEX.read_text()) if SLOTS_INDEX.exists() else {}
    for iid in instruments:
        ip = kids.get("Articulations_Equipment_" + iid)
        rows = (slots_index.get("instrument." + iid) or {}).get("slots") or []
        if ip is None or not rows:
            continue
        mi = xc.GetLocalToWorldTransform(ip)
        oi, yi = list(mi.ExtractTranslation()), _yaw(mi)
        for sl in rows:
            name = f"{iid}:{sl['name']}"
            if name in places or (sl.get("link") or "base_link") != "base_link" or sl.get("kind") not in SLOT_KINDS:
                continue
            w = _local_to_world(oi, yi, sl.get("pos_link") or sl["pos"])
            put(name, {"kind": "instrument_slot", "xyz": _r(w), "support_z": round(w[2], 4) if sl.get("anchor") == "base" else None,
                       "slot_kind": sl.get("kind"), "radius_m": sl.get("radius_m"),
                       "source": "stage prim %sArticulations_Equipment_%s origin + yaw %.1f deg; slot '%s' (link base_link, anchor %s) of "
                                 "instrument.%s in the frozen slots_index.json" % (ENV, iid, math.degrees(yi), sl["name"], sl.get("anchor"), iid)})
    # nearest other place in xy: the binding gate must stay below half of it
    keys = sorted(places)
    for k in keys:
        x, y = places[k]["xyz"][:2]
        d = [math.hypot(x - places[j]["xyz"][0], y - places[j]["xyz"][1]) for j in keys if j != k]
        places[k]["nearest_place_m"] = round(min(d), 4) if d else None
    labware = {}
    if trace_path:
        tr = json.loads(Path(trace_path).read_text())
        for c in (tr.get("containers_touched") or {}).values():
            t = c.get("type")
            e = cat.get(t)
            if e and t not in labware:
                labware[t] = {"height_m": e.get("height_m"), "radius_m": e.get("radius_m"), "base_offset_m": e.get("base_offset_m"),
                              "source": "frozen labware_index.json"}
    holders = holders_section(st, kids, places, cat, moving)
    instr = instruments_section(st, kids, instruments)          # 12-06 (door / press): product parts + keys of every instrument
    obst = obstacles_section(st, kids, moving=moving, instruments=instr)   # 12-07: fixed collision geometry for the obstacles tool
    return {"scene": scene, "holders": holders, "instruments": instr, "obstacles": obst, "tasks": [str(meta.get("step_task") or "").split("/")[0]], "frame": "world (Isaac env frame, Z up, metres)", "n_places": len(places), "places": places,
            "labware": labware,
            "sources": {"stage": str(export_dir / "stage_flat.usdc"), "catalog": str(CATALOG),
                        "layout_rules": "frozen matterix_tasks/chemlab_embodied/layout2_places.py (quant racks), scene_builder.py (PAD_TOP_M)",
                        "never_used": "export pose_packet / bodies, container and cap prims, joint values"},
            "builder": "rua/perception/place_map_build.py"}


# ---- 12-07 (obstacles tool, rua.perception.obstacles): the FIXED geometry a planned arm move must keep clear of ---------------------
# What a person knows of a lab from its plan: where the benches, cabinets, shelves, the fume hood and the instruments stand, and their
# shapes.  Source: the exported stage's fixed prims (stage_flat.usdc, the authored layout) and their COLLISION geometry (the boxes
# the physics uses: URDF collision proxies of instruments, the carcass panels / shelf boards of storage furniture, the benches' own
# blocks).  Openings stay open because each panel is its own box (a hood = walls + top + work surface; a cabinet = carcass panels +
# boards).  Left out: every link that a non-fixed joint moves (doors, sash, lids, keys, knobs: found from the stage's physics joints),
# the robot, containers and their caps, holders' contents, needles / sheaths (movable tools), flat pads.  World frame, each box
# [cx, cy, cz, sx, sy, sz, yaw_deg] (full sizes; tilted boxes are enclosed by a yaw-only box).  Never read: the export's pose
# packet (only its body NAMES, to refuse what moves), joint values.
OBST_SKIP = ("Articulations_robot", "RigidObjects_Prop_pad_", "RigidObjects_Prop_cap_pad_",
             "RigidObjects_Prop_needle_", "RigidObjects_Prop_sheath_", "SolidColliders_solid_bench_")
OBST_MIN_SIZE_M = 0.004            # a box thinner than this on every axis but one is a decal / plate: dropped
OBST_COVER_MIN = 0.30              # an instrument whose enabled colliders span < 30 % of its rendered bounds: product boxes instead


def _yaw_box(c, R, h):
    """(centre, R columns = box axes, half sizes) -> [cx, cy, cz, sx, sy, sz, yaw_deg]: exact when one axis is vertical, else the
    yaw-only box enclosing it (frame of the most horizontal-reaching axis)."""
    import numpy as np
    c, R, h = np.asarray(c, float), np.asarray(R, float), np.asarray(h, float)
    k = int(np.argmax(np.abs(R[2, :])))
    others = [i for i in range(3) if i != k]
    if abs(R[2, k]) > 0.9995:
        i, j = others
        yaw = math.atan2(R[1, i], R[0, i])
        return _r([*c, 2 * h[i], 2 * h[j], 2 * h[k], math.degrees(yaw)], 5)
    i = max(others, key=lambda a: float(np.hypot(R[0, a], R[1, a])))
    yaw = math.atan2(R[1, i], R[0, i])
    cy, sy = math.cos(yaw), math.sin(yaw)
    F = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    half = np.abs(F.T @ R) @ h
    return _r([*c, *(2 * half), math.degrees(yaw)], 5)


def _gprim_obb(g, xc):
    """World OBB (centre, axes as columns, half sizes) of a Cube / Cylinder / Mesh gprim (with its full transform), or None."""
    import numpy as np
    from pxr import UsdGeom
    M = xc.GetLocalToWorldTransform(g)
    A = np.array([[M[r][c] for c in range(3)] for r in range(3)], float)     # USD row vectors: row r = image of local axis r
    t = np.array([M[3][0], M[3][1], M[3][2]], float)
    if g.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(g).GetSizeAttr().Get() or 2.0)
        lo, hi = np.full(3, -s / 2), np.full(3, s / 2)
    elif g.IsA(UsdGeom.Cylinder):
        cy = UsdGeom.Cylinder(g)
        r, hh = float(cy.GetRadiusAttr().Get() or 1.0), float(cy.GetHeightAttr().Get() or 2.0) / 2
        ax = str(cy.GetAxisAttr().Get() or "Z")
        half = {"X": [hh, r, r], "Y": [r, hh, r]}.get(ax, [r, r, hh])
        lo, hi = -np.asarray(half), np.asarray(half)
    elif g.IsA(UsdGeom.Mesh):
        P = np.asarray(UsdGeom.Mesh(g).GetPointsAttr().Get() or [], float)
        if not len(P):
            return None
        lo, hi = P.min(0), P.max(0)
    else:
        return None
    cl = (lo + hi) / 2
    n = np.linalg.norm(A, axis=1)
    if (n < 1e-9).any():
        return None
    return cl @ A + t, (A / n[:, None]).T, (hi - lo) / 2 * n


def _moving_links(prim):
    """Prim paths of every link a non-fixed physics joint of this prim moves (body1 targets) - their subtrees are left out."""
    from pxr import Usd, UsdPhysics
    out = []
    for q in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if q.IsA(UsdPhysics.Joint) and not q.IsA(UsdPhysics.FixedJoint):
            for t in UsdPhysics.Joint(q).GetBody1Rel().GetTargets():
                out.append(str(t))
    return out


def _vol(lo, hi):
    return max(0.0, hi[0] - lo[0]) * max(0.0, hi[1] - lo[1]) * max(0.0, hi[2] - lo[2])


def _product_boxes(e):
    """World yaw boxes of an instrument's URDF body boxes (place map `instruments[iid]`: asset frame, layout pose)."""
    import numpy as np
    yaw = math.radians(float(e["yaw_deg"]))
    Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    o = np.asarray(e["origin_xyz"], float)
    return [_yaw_box(Rz @ np.asarray(b["c"], float) + o, Rz @ np.asarray(b["R"], float), b["h"]) for b in e.get("body_boxes") or []]


def obstacles_section(st, kids, moving=(), instruments=None):
    """The fixed collision geometry of the scene as yaw boxes (module note above).  moving: body NAMES of the pose packet (a holder
    listed there moves and is left to the depth image); instruments: the map's instruments section (URDF body boxes, used for an
    instrument whose stage colliders do not describe its body)."""
    from pxr import Usd, UsdGeom, UsdPhysics
    xc = UsdGeom.XformCache()
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    items = {}
    for n, p in sorted(kids.items()):
        if any(n.startswith(s) for s in OBST_SKIP):
            continue
        if n.startswith("RigidObjects_Labware_") and (not n.startswith("RigidObjects_Labware_holder_")
                                                      or n[len("RigidObjects_Labware_holder_"):] in moving):
            continue                              # containers, caps and movable holders: seen in depth, not in the map
        kind = ("bench" if n.startswith("RigidObjects_Prop_bench_") else "floor" if n == "SolidColliders_solid_floor" else
                "instrument" if n.startswith("Articulations_Equipment_") else "storage" if "Storage_" in n else
                "stand" if "Stand_" in n or "tool_stand" in n else "clamp" if "Clamp_" in n else "valve" if "ValveHead_" in n else
                "holder" if n.startswith("RigidObjects_Labware_holder_") else "prop")
        if kind == "bench":                       # the bench's own block (its table mesh is dozens of convex pieces): one box
            rg = bbc.ComputeWorldBound(p).ComputeAlignedRange()
            lo, hi = rg.GetMin(), rg.GetMax()
            items[n] = {"kind": kind, "boxes": [_r([(lo[i] + hi[i]) / 2 for i in range(3)] + [hi[i] - lo[i] for i in range(3)] + [0.0], 5)],
                        "source": "aligned bounds of stage prim %s%s (the bench block)" % (ENV, n)}
            continue
        mov = _moving_links(p)
        coll = [g for g in Usd.PrimRange(p, Usd.TraverseInstanceProxies()) if g.IsA(UsdGeom.Gprim) and g.HasAPI(UsdPhysics.CollisionAPI)
                and g.GetAttribute("physics:collisionEnabled").Get() is not False
                and not any(str(g.GetPath()).startswith(m + "/") or str(g.GetPath()) == m for m in mov)]
        prim_shapes = [g for g in coll if g.IsA(UsdGeom.Cube) or g.IsA(UsdGeom.Cylinder)]
        use = prim_shapes or coll                 # collision proxies (boxes / cylinders) when the asset has them, else its meshes
        boxes = []
        for g in use:
            ob = _gprim_obb(g, xc)
            if ob is None:
                continue
            b = _yaw_box(*ob)
            if sorted(b[3:6])[1] < OBST_MIN_SIZE_M:
                continue
            boxes.append(b)
        src = "collision %s of stage prim %s%s (layout pose; links moved by non-fixed joints left out)" % (
            "proxies (Cube / Cylinder)" if prim_shapes else "meshes (own-frame bounds)", ENV, n)
        if kind == "instrument":                  # stage colliders that miss the body (e.g. only the pan and a screen glass)
            rg = bbc.ComputeWorldBound(p).ComputeAlignedRange()
            v_r = _vol(rg.GetMin(), rg.GetMax())
            if boxes:
                lo = [min(b[i] - abs(b[3 + i]) for b in boxes) for i in range(3)]   # (rough: yaw ignored, a coverage test only)
                hi = [max(b[i] + abs(b[3 + i]) for b in boxes) for i in range(3)]
            v_c = _vol(lo, hi) if boxes else 0.0
            iid = n[len("Articulations_Equipment_"):]
            e = (instruments or {}).get(iid)
            if v_r > 0 and v_c < OBST_COVER_MIN * v_r:
                if isinstance(e, dict) and e.get("body_boxes"):
                    boxes = _product_boxes(e)
                    src = ("URDF body boxes of the product (place map instruments[%s], asset frame at the layout pose): the stage's "
                           "enabled colliders span only %.0f %% of its rendered bounds" % (iid, 100 * v_c / v_r))
                else:
                    lo, hi = rg.GetMin(), rg.GetMax()
                    boxes = [_r([(lo[i] + hi[i]) / 2 for i in range(3)] + [hi[i] - lo[i] for i in range(3)] + [0.0], 5)]
                    src = ("APPROX: rendered bounds of stage prim %s%s as one box (no collider and no product boxes describe its "
                           "body; openings in it are NOT kept)" % (ENV, n))
        if not boxes:
            continue
        items[n] = {"kind": kind, "boxes": boxes, "moving_links_left_out": [m.replace(ENV, "") for m in mov][:40], "source": src}
    return {"frame": "world", "box_format": "[cx, cy, cz, sx, sy, sz, yaw_deg] (full sizes, yaw about world z)", "items": items,
            "n_boxes": sum(len(v["boxes"]) for v in items.values()),
            "never_used": "pose packet poses, joint values; moving links (doors, sash, lids, keys, knobs), containers, robot"}


def add_obstacles(export_dir, map_path):
    """Add / replace only the `obstacles` section of an existing place map (other sections unchanged)."""
    from pxr import Usd
    export_dir = Path(export_dir)
    st = Usd.Stage.Open(str(export_dir / "stage_flat.usdc"))
    kids = {p.GetName(): p for p in st.GetPrimAtPath(ENV.rstrip("/")).GetChildren()}
    pm = json.loads(Path(map_path).read_text())
    meta = json.loads((export_dir / "export.json").read_text())
    moving = {b["name"] for b in meta["pose_packet"]["bodies"]}      # names only: a holder that moves is not fixed geometry
    # instruments stand still and are kept (as parts.py: the layout pose is the prior); their moving links are left out by the
    # stage's physics joints
    pm["obstacles"] = obstacles_section(st, kids, moving=moving, instruments=pm.get("instruments"))
    pm["obstacles"]["stage"] = str(export_dir / "stage_flat.usdc")
    Path(map_path).write_text(json.dumps(pm, indent=1))
    return pm["obstacles"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--trace", default="")
    ap.add_argument("--add-obstacles", default="", help="12-07: only add the obstacles section to this existing map json")
    a = ap.parse_args()
    if a.add_obstacles:
        o = add_obstacles(a.export, a.add_obstacles)
        print(a.add_obstacles, len(o["items"]), "items", o["n_boxes"], "boxes")
        return
    pm = build(a.export, a.scene, a.trace or None)
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"places_{a.scene}.json"
    out.write_text(json.dumps(pm, indent=1))
    print(out, pm["n_places"], "places")


if __name__ == "__main__":
    main()
