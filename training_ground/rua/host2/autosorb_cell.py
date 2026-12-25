"""The gas sorption analyser's sample cell as the vessel it is (12-22/23; what a person can do in the real lab the
lab must not forbid).  Setting HOST2_AUTOSORB_CELL=1; default 0 = exactly as before.

What was wrong: the three cells (containers autosorb_tube_1..3, types instrument_part.autosorb_tube_k) are bodies of the build's own (Matterix
chemlab_embodied/bet1_parts.py, rows <data>/chemsim_articulated/_bet1/asorb_labware_rows.json).  The build gives those rows to the planner's labware
index only; the pour's liquid model (chemlab_embodied/pour_check.py) reads the labware index through a table of its own and never saw them: a cell had
no inner shape and no opening there, and every pour out of a cell ended NO_LIQUID_MODEL whatever the hand did (calcination k 303, 332).

Here: the pour model's table gets the build's own three rows, with the inner shape the simulated body has (nothing is drawn or collides differently):
  * the stem: a bore of 10 mm (the body's mouth: wall hulls r 5.1 .. 6.0 mm; the row's inner_radius_m / neck_radius_m 5 mm).  A 12 mm stem with a 10 mm
    bore is one of the maker's three standard cell sizes (stems 6 / 9 / 12 mm outside, 4 / 7 / 10 mm inside: University of Florida NRF, Autosorb iQ
    operating procedure, nrf.aux.eng.ufl.edu/_files/documents/6931.pdf);
  * the bulb: a sphere of 18 mm inside (the row's interior radius 9 mm; the body's bulb is 20 mm outside) under the stem;
  * the mouth: the stem's own end, 308 mm above the foot.
Together 25.8 mL to the brim.  Shown by hand on 12-23 (calcination k 301 pick, 302, 303 pour judged OK, 305 place judged OK: a record of the project).
The row's "brim_ml 2.0" and its name "9 mm cell" do not fit that body (a 10 mm bore 290 mm long alone holds 23 mL; the maker's 9 mm large-bulb long cell
is 9 / 7 mm, 312.5 mm long, bulb 23 mm, 4 cm3: listing of Anton Paar part 193918); they are not used here, see a record of the project.

No judge, tolerance or amount is touched: the pour's judge is the same code and now has a vessel to read.

Second setting, HOST2_AUTOSORB_SHOULDER=1 (default 0 = the body as built): the bulb's shoulder.
What was wrong: the build's collision body of the bulb is the hull of the drawn bulb, a plain cylinder 20 mm across from 10 to 72 mm above the foot with a
flat step to the 12 mm stem at its top.  In its stand (Nalgene Unwire rack, openings 21 x 22 mm, two grids 40 mm apart) that square step stands 5 mm under
the upper grid: a cell drawn up by the stem met a wire of the grid after 5 mm and was pulled out of the fingers (calcination k 76: 6 tries on 12-23 with
9 N on each fingertip, upright within 0.5 deg: 0 out; others 0 of 5 on 12-22).  Blown glass has no such step.
Here: each cell gets a second collision body of its bulb, the same hull with its top 14 mm drawn in from 20 mm to just over the stem (12.4 mm), and the
build's bulb hull stops colliding (it is not removed).  The drawing is not changed.  With it k 76 was done by hand and judged OK.

Third setting, HOST2_AUTOSORB_BULB_STRAIGHT=1 (default 0 = the shoulder's body as it was built; acts only with the second).
What was wrong: the build's bulb hull has points at two heights only, 10 and 72 mm above the foot.  Drawing in the ring at 72 mm therefore made the hull of
the two rings a cone over the bulb's whole length: measured by rays in the running lab 20.0 mm at 10 mm, 16.3 mm at 40 mm, 14.1 mm at 58 mm,
12.0 mm from 72 mm up, where the drawing is a 20 mm cylinder up to the shoulder.  In its stand the cell then has 2.6 mm of play a side at the lower grid in
place of 0.75 mm.
Here: the new hull also gets the drawn-in points once more at the height where the shoulder begins (58 mm), at the width they had: 20 mm up to 58 mm, the
shoulder above it as meant.  Towards the drawing only; the cell's size, its row and its plugs are not touched.
"""
from __future__ import annotations

import json
import os

ENV = "HOST2_AUTOSORB_CELL"
ENV_SHOULDER = "HOST2_AUTOSORB_SHOULDER"
ENV_STRAIGHT = "HOST2_AUTOSORB_BULB_STRAIGHT"
SHOULDER_FROM_M, BULB_TOP_M, SHOULDER_TOP_R_M, BULB_R_OUT_M = 0.058, 0.072, 0.0062, 0.010
BULB_HULL, NEW_HULL = "c001", "rua_bulb"
TYPES = tuple(f"instrument_part.autosorb_tube_{k}" for k in (1, 2, 3))
INDEX = "chemsim_labware/labware_index.json"
BORE_R_M, BULB_R_M, FLOOR_M = 0.005, 0.009, 0.001          # the build's own row: neck_radius_m, interior.radius_m, floor_m


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def data_dir() -> str:
    """the build's folder of the cells' rows (bet1_parts.B1_DATA), found without loading the build"""
    if os.environ.get("B1_DATA"):
        return os.environ["B1_DATA"]
    import importlib.util

    spec = importlib.util.find_spec("matterix_tasks")          # a simulator has the lab's packages on its path; a program beside it need not
    if spec is None:
        from rua import where
        pkg = str(where.SNAPSHOT / "matterix_root/source/matterix_tasks/matterix_tasks")
    else:
        pkg = list(spec.submodule_search_locations)[0]
    return os.path.join(os.path.dirname(os.path.dirname(pkg)), "matterix_assets", "data", "chemsim_articulated", "_bet1")


def build_rows() -> dict:
    """the build's own rows of the three cells (read-only)"""
    with open(os.path.join(data_dir(), "asorb_labware_rows.json")) as f:
        rows = json.load(f)
    return {t: rows[t] for t in TYPES if t in rows}


def shaped(row: dict) -> dict:
    """the row as the pour model reads a vessel with a round bulb under a neck: bulb inner radius, neck = the stem's bore up to the mouth"""
    r = dict(row)
    r.update({"class": "round_bottom_flask", "inner_radius_m": round(float((row.get("interior") or {}).get("radius_m") or BULB_R_M), 6),
              "neck_radius_m": float(row.get("neck_radius_m") or BORE_R_M), "floor_m": float(row.get("floor_m") or FLOOR_M),
              "mouth_height_m": float(row.get("mouth_height_m") or row["height_m"])})
    r.pop("brim_ml", None)
    r.pop("nominal_ml", None)
    return r


def install() -> dict:
    """once per process: the pour model's table gets the cells.  Returns what it did (for the host's log)."""
    if not on():
        return {"on": False}
    from matterix_tasks.chemlab_embodied import pour_check as PC

    idx, out = PC._json(INDEX), {"on": True, "added": [], "had": []}
    for t, row in build_rows().items():
        if t in idx:
            out["had"].append(t)
            continue
        idx[t] = shaped(row)
        PC._PROFILES.pop(t, None)
        out["added"].append(t)
    pr = PC.profile(TYPES[0])
    out["profile"] = None if pr is None else {k: pr[k] for k in ("z_lip", "r_lip", "brim_ml") if k in pr}
    out["opening"] = PC.opening(TYPES[0])
    return out


def shoulder_on() -> bool:
    return os.environ.get(ENV_SHOULDER, "0") == "1"


def shoulder_r(z: float, r: float) -> float:
    """the radius a point of the bulb's hull gets: unchanged below the shoulder, inside the cone from the bulb's width to the stem above it"""
    if z <= SHOULDER_FROM_M or r <= 1e-6:
        return r
    return min(r, BULB_R_OUT_M + (SHOULDER_TOP_R_M - BULB_R_OUT_M) * (z - SHOULDER_FROM_M) / (BULB_TOP_M - SHOULDER_FROM_M))


def straight_on() -> bool:
    return os.environ.get(ENV_STRAIGHT, "0") == "1"


def ring_at_shoulder(points) -> list:
    """HOST2_AUTOSORB_BULB_STRAIGHT: for the hull points the shoulder draws in, the same points at the height where the shoulder begins, at the width they
    had (x, y, z tuples, each place once, in order round the axis); [] when nothing is drawn in.  With them the hull is as wide as built up to there."""
    import math

    seen, out = set(), []
    for q in points:
        r = math.hypot(float(q[0]), float(q[1]))
        if shoulder_r(float(q[2]), r) < r:
            k = (round(float(q[0]), 5), round(float(q[1]), 5))
            if k not in seen:
                seen.add(k)
                out.append((float(q[0]), float(q[1]), SHOULDER_FROM_M))
    return sorted(out, key=lambda q: math.atan2(q[1], q[0]))


def _shoulder(stage, old) -> str:
    """one cell: beside the build's bulb hull `old` its copy with the shoulder drawn in; the build's hull stops colliding"""
    import math

    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt

    path = old.GetParent().GetPath().AppendChild(NEW_HULL)
    if stage.GetPrimAtPath(path).IsValid():
        return "there"
    om, nm, n = UsdGeom.Mesh(old), UsdGeom.Mesh.Define(stage, path), 0
    pts = []
    for q in om.GetPointsAttr().Get():
        r = math.hypot(q[0], q[1])
        r1 = shoulder_r(float(q[2]), r)
        n += r1 < r
        pts.append(Gf.Vec3f(q[0] * r1 / r, q[1] * r1 / r, q[2]) if r1 < r else q)
    counts, idx, ring = list(om.GetFaceVertexCountsAttr().Get()), list(om.GetFaceVertexIndicesAttr().Get()), []
    if straight_on():                                             # the bulb as wide as built up to where the shoulder begins
        ring = ring_at_shoulder(om.GetPointsAttr().Get())
        if len(ring) >= 3:
            n0 = len(pts)
            pts += [Gf.Vec3f(*q) for q in ring]
            for i in range(1, len(ring) - 1):                     # the new points as a flat fan, so that every one of them is in a face of the mesh
                counts.append(3)
                idx += [n0, n0 + i, n0 + i + 1]
        else:
            ring = []
    nm.GetPointsAttr().Set(Vt.Vec3fArray(pts))
    nm.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts) if ring else om.GetFaceVertexCountsAttr().Get())
    nm.GetFaceVertexIndicesAttr().Set(Vt.IntArray(idx) if ring else om.GetFaceVertexIndicesAttr().Get())
    for op in UsdGeom.Xformable(old).GetOrderedXformOps():
        UsdGeom.Xformable(nm.GetPrim()).AddXformOp(op.GetOpType(), op.GetPrecision()).Set(op.Get())
    UsdPhysics.CollisionAPI.Apply(nm.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(nm.GetPrim()).CreateApproximationAttr("convexHull")
    mat = UsdShade.MaterialBindingAPI(old).GetDirectBindingRel("physics").GetTargets()
    if mat:
        UsdShade.MaterialBindingAPI.Apply(nm.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(mat[0])), UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdGeom.Imageable(nm.GetPrim()).MakeInvisible()
    UsdPhysics.CollisionAPI(old).CreateCollisionEnabledAttr().Set(False)
    return f"{n} points of the hull drawn in" + (f", {len(ring)} more at {1e3 * SHOULDER_FROM_M:.0f} mm at the width as built" if ring else "")


def shoulder_build(stage, root) -> dict:
    """In the room's spawn (room/place.py _spawn_room), before the physics starts: every cell on the stage (a top prim of the scene named ..autosorb_tube_N
    with the build's bulb hull).  Never raises.  {}: the setting is off."""
    if not shoulder_on():
        return {}
    import re

    out = {}
    try:
        env = stage.GetPrimAtPath("/World/envs/env_0")
        for top in (env.GetChildren() if env and env.IsValid() else []):
            if not re.search(r"autosorb_tube_\d+$", top.GetName()):
                continue
            old = stage.GetPrimAtPath(f"{top.GetPath()}/collisions/{BULB_HULL}")
            out[top.GetName()] = _shoulder(stage, old) if old.IsValid() else "no bulb hull"
    except Exception as exc:  # noqa: BLE001 - said in the room's log, the room opens
        out["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return out


def shoulder_install(inner) -> dict:
    """At the open of a room's task, on the simulator's thread: the cells that shoulder_build did not see (none, when the cells were on the stage at the
    room's spawn; then every answer is "there" and nothing is written into the running stage).  Nothing is removed."""
    if not shoulder_on():
        return {}
    import omni.usd

    stage, out = omni.usd.get_context().get_stage(), {}
    for name in sorted(n for n, t in inner.scene.assets.items() if t in TYPES):
        obj = inner.env.scene[name] if name in inner.env.scene.keys() else None
        if obj is None:
            continue
        old = stage.GetPrimAtPath(obj.cfg.prim_path.replace("env_.*", "env_0") + "/collisions/" + BULB_HULL)
        out[name] = _shoulder(stage, old) if old.IsValid() else "no bulb hull"
    return out
