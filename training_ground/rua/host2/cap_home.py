"""the necks of eight short-built screw-cap vessels reach the lid of their own closed cap.  Setting HOST2_CAP_HOME; default 0 = the vessels as shipped.

What is wrong as shipped.  A screw cap that is on has its lid on the mouth (a liner or a plug seal between them).  In the library eight kinds have 6 to 10 mm of AIR
there: their total height with the cap is the maker's, but the body under it was built as if the cap added its whole skirt to it.  So 2 to 9 mm of neck stand inside a closed
cap, and at the lab's thread start (cap 5 mm up) 4 mm of it, 2, or none at all: nothing keeps the cap over the mouth but the fingers.  run4 (12-23, 254 recaps by the
policy, those that reached the thread start): GL 45 (17 mm of neck in the cap there) 90 of 138 done, the kinds with 2 mm or less 7 of 34; a cap leaning 20 deg and more against
its vessel at 3 to 7 mm over the seat, which a skirt on a neck cannot do, only on these.

Body or cap?  Total height = height of the mouth + thickness of the lid (+ liner).  The totals are the makers' (`cited` below), the lids are 1.5 to 3 mm (the library's ESTIMATE):
so the BODY is short, by the air.  The build made the same finding for one kind, the Hach sample cell, and lowered its cap ("inner top on the mouth rim", phys1214_cavities_capseat.json);
there the closed lid of an instrument set the total.  Here the makers' totals do, so the mouth goes up and the cap stays where it is: a CLOSED vessel is the same to the last mm
(its height, the cap's place, grips by the cap, racks, chambers, seats), only an OPEN one stands 3 to 10 mm taller, as the real one does.

What the setting does (host process only, no file changes): `index` writes the new mouth height into every loaded copy of the labware index before a scene is planned (height_m,
mouth_height_m, the interior's height, the three frames over the mouth); `RepairPart` moves the mouth's ring of points of the body's drawn mesh and of its collision
pieces up by the same length when the body is spawned.  Seat, thread start, capture zone, angle, grips, mass, judge: untouched.  A row is written only while it still
holds the numbers this table was made from.
LINER_M: the room left between mouth and lid, ESTIMATED (a foam or PE liner is about 1 mm, pressed; and two bodies that just touch push on each other).
Not changed: the brim volume (3 % more neck), the mass (0.3 to 1.5 g more plastic), the shoulder.  Upstream (asset library): the same eight bodies, see a record of the project."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_CAP_HOME"
MARK = "host2_cap_home_dz_m"
LINER_M = 0.0005
RING_M = 0.001                          # points this near the old mouth's height are the mouth's ring
ROWS = {
    # kind: mouth over the base as shipped, the closed cap's seat, inner depth of the cap (its collision lid over its rim), total height with the cap (cited)
    "falcon_tube_15ml": {"mouth": 0.1105, "seat": 0.1075, "depth": 0.0110, "total": 0.120,
                         "cited": "Corning Falcon 352096: 17 mm x 120 mm; the tube alone 118 mm (STEMCELL product sheet DX21678: 17 x 118 mm)"},
    "falcon_tube_50ml": {"mouth": 0.1035, "seat": 0.1015, "depth": 0.0119, "total": 0.115, "cited": "Corning Falcon 352070: 30 mm x 115 mm"},
    "nalgene_wm_hdpe_250ml": {"mouth": 0.118, "seat": 0.114, "depth": 0.0145, "total": 0.131, "cited": "Nalgene 312189-0008: 61 mm x 131 mm, closure 43-415"},
    "nalgene_wm_hdpe_500ml": {"mouth": 0.155, "seat": 0.150, "depth": 0.0152, "total": 0.168, "cited": "Nalgene 312189-0016: 73 mm x 168 mm, closure 53-415"},
    "nalgene_wm_hdpe_1000ml": {"mouth": 0.188, "seat": 0.179, "depth": 0.0170, "total": 0.199, "cited": "Nalgene 312189-0032: 91 mm x 199 mm, closure 63 mm"},
    "nalgene_nm_hdpe_500ml": {"mouth": 0.160, "seat": 0.154, "depth": 0.0135, "total": 0.170, "cited": "Nalgene 2002-0016: 73 mm x 170 mm, 28 mm closure"},
    "nalgene_nm_hdpe_1000ml": {"mouth": 0.205, "seat": 0.198, "depth": 0.0160, "total": 0.217, "cited": "Nalgene 312089-0032: 92 mm x 217 mm, closure 38-430"},
    "scp_digitube_50ml": {"mouth": 0.112, "seat": 0.106, "depth": 0.0124, "total": 0.120, "cited": "SCP SCIENCE 010-500-261: total height as in the library's row"},
}
DONE: dict = {}


def chosen() -> tuple:
    """the kinds the setting names.  1 = all eight, as before; a list of kinds of ROWS ("nalgene_wm_hdpe_250ml" or
    "a,b") = only these, every other vessel as shipped; 0, nothing, or a list with a name that is no kind of the table = none (said once, nothing done)."""
    v = os.environ.get(ENV, "0").strip()
    if v in ("", "0"):
        return ()
    if v == "1":
        return tuple(ROWS)
    ks = tuple(dict.fromkeys(k.strip() for k in v.split(",") if k.strip()))
    bad = [k for k in ks if k not in ROWS]
    if bad or not ks:
        if v not in _SAID:
            _SAID.add(v)
            print(f"[host2] cap home: {ENV}={v}: {bad} is no kind of the table {sorted(ROWS)}: nothing done", flush=True)
        return ()
    return ks


_SAID: set = set()


def on() -> bool:
    return bool(chosen())


def rows() -> dict:
    """The rows in use: those of the kinds named; with the setting off (a test, a tool) all of the table."""
    return {k: ROWS[k] for k in (chosen() or ROWS)}


def rise_m(row) -> float:
    """How far the mouth goes up: to LINER_M under the lid of the closed cap."""
    return round(row["seat"] + row["depth"] - LINER_M - row["mouth"], 5)


def kind_of(usd_path) -> str | None:
    """The kind whose BODY file this is (.../chemsim_labware/<kind>/body.usda)."""
    p = str(usd_path or "").replace("\\", "/")
    k = p.rsplit("/", 2)[-2] if p.endswith("/body.usda") and p.count("/") > 1 else None
    return k if k in rows() else None


# ------------------------------------------------------------------------------------------------ the table
def rows_into(index) -> int:
    """The new mouths in one copy of the labware index; -> rows written now (each once, and only while it still holds the numbers of ROWS)."""
    n = 0
    for k, r in rows().items():
        e = index.get("labware." + k) if isinstance(index, dict) else None
        if not isinstance(e, dict) or MARK in e:
            continue
        was = (e.get("mouth_height_m"), e.get("height_m"), (e.get("cap_seat_m") or (0, 0, None))[2])
        if any(a is None or abs(float(a) - b) > 1e-6 for a, b in zip(was, (r["mouth"], r["mouth"], r["seat"]))):
            print(f"[host2] cap home: {k}: mouth, height, seat are {was}, the table was made from {r['mouth']}, {r['mouth']}, {r['seat']}: left as found", flush=True)
            e[MARK] = 0.0
            continue
        dz = rise_m(r)
        e["mouth_height_m"] = e["height_m"] = round(r["mouth"] + dz, 5)
        if isinstance(e.get("interior"), dict) and e["interior"].get("height_m") is not None:
            e["interior"] = dict(e["interior"], height_m=round(float(e["interior"]["height_m"]) + dz, 5))
        fr = dict(e.get("frames") or {})
        for f in ("place", "pre_place", "post_place"):            # what is set down ON the vessel: the importer counts them from its height
            if f in fr:
                p = list(fr[f]["pos"])
                fr[f] = dict(fr[f], pos=[p[0], p[1], round(float(p[2]) + dz, 5)])
        if fr:
            e["frames"] = fr
        e[MARK] = dz
        n += 1
    return n


def index() -> dict:
    """`rows_into` every loaded copy of the labware index (as rua/host2/paper.py: the same list of copies), once per process, before a scene is planned."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    n, said = 0, []
    for name, get in (("json", lambda: X._json("chemsim_labware/labware_index.json")), ("crosswalk", X.labware_index)):
        try:
            n += rows_into(get())
        except Exception as e:  # noqa: BLE001
            said.append(f"{name}: {type(e).__name__}: {e}")
    try:
        from matterix_tasks.chemlab_embodied import seat_on as SO

        for m in list(getattr(SO, "_MERGED", {}).values()):
            n += rows_into(m)
    except Exception as e:  # noqa: BLE001
        said.append(f"seat_on: {type(e).__name__}: {e}")
    try:
        from matterix_assets.equipment import chemsim_slots as CS
        from matterix_assets.labware import inventory_labware as IL
        from matterix_assets.layout import inventory as INV

        n += rows_into(CS._load(CS.CHEMSIM_LABWARE_INDEX_PATH)) + rows_into(IL._index(os.path.join(IL.CHEMSIM_LABWARE_DIR, "labware_index.json")))
        f0 = INV.chemsim_labware_index
        if not getattr(f0, "_cap_home", False):
            def chemsim_labware_index(_f=f0):
                d = _f()
                rows_into(d)
                return d

            chemsim_labware_index._cap_home = True
            INV.chemsim_labware_index = chemsim_labware_index
        spec = getattr(CS, "labware_spec", None)                  # a spec parsed before the rows changed would keep the short neck
        if hasattr(spec, "cache_clear"):
            spec.cache_clear()
    except Exception as e:  # noqa: BLE001 - no Isaac side in this process (the driver, a test)
        said.append(f"assets: {type(e).__name__}: {e}")
    return {"rows": n, "up_mm": {k: round(1e3 * rise_m(r), 1) for k, r in rows().items()}, **({"not": said} if said else {})}


# ------------------------------------------------------------------------------------------------ the body
def lift(points, mouth_m, dz) -> tuple:
    """Pure.  points (n x 3, the body's frame): those of the mouth's ring dz higher; -> (new points, how many moved)."""
    P = np.array(points, float)
    ring = P[:, 2] >= mouth_m - RING_M
    P[ring, 2] += dz
    return P, int(ring.sum())


def raise_mouth(stage, root, kind) -> dict:
    """The body at `root`: the mouth's ring of the drawn mesh and of the collision pieces goes up; -> what was done.  Nothing is written if the body is not the one of ROWS."""
    from pxr import Gf, Usd, UsdGeom, Vt

    r = ROWS[kind]
    dz = rise_m(r)
    top = stage.GetPrimAtPath(root)
    inv = np.linalg.inv(np.array(UsdGeom.Xformable(top).ComputeLocalToWorldTransform(Usd.TimeCode.Default())))
    todo, highest = [], 0.0
    for p in Usd.PrimRange(top):
        if not p.IsA(UsdGeom.Mesh):
            continue
        pts = UsdGeom.Mesh(p).GetPointsAttr().Get()
        if pts is None or not len(pts):
            continue
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ inv       # the piece in the body's frame (row vectors)
        P = (np.c_[np.array(pts, float), np.ones(len(pts))] @ M)[:, :3]
        highest = max(highest, float(P[:, 2].max()))
        Q, n = lift(P, r["mouth"], dz)
        if n:
            todo.append((p, (np.c_[Q, np.ones(len(Q))] @ np.linalg.inv(M))[:, :3], n, "PhysicsCollisionAPI" in p.GetAppliedSchemas()))
    if abs(highest - r["mouth"]) > 2e-4 or not any(c for *_x, c in todo) or all(c for *_x, c in todo):
        raise RuntimeError(f"cap home: {kind} at {root}: the body's top is at {1e3 * highest:.2f} mm ({1e3 * r['mouth']:.2f} expected), {len(todo)} pieces reach it: left as shipped")
    for p, Q, _n, _c in todo:
        m = UsdGeom.Mesh(p)
        m.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in q]) for q in Q]))
        if m.GetExtentAttr().HasAuthoredValue():
            m.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in Q.min(0)]), Gf.Vec3f(*[float(v) for v in Q.max(0)])]))
    return {"kind": kind, "mouth_mm": [round(1e3 * r["mouth"], 1), round(1e3 * (r["mouth"] + dz), 1)], "up_mm": round(1e3 * dz, 1),
            "collision_pieces": sum(1 for *_x, c in todo if c), "drawn_meshes": sum(1 for *_x, c in todo if not c)}


class RepairPart:
    """host2's entry in the build's part list (as cap_fit.RepairPart): before the parts that write a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        k = kind_of(getattr(cfg, "usd_path", None))
        if k is None:
            return
        import isaaclab.sim as sim_utils
        from pxr import Sdf, UsdPhysics

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            top = stage.GetPrimAtPath(str(root))
            if not top.IsValid() or top.GetAttribute("host2:cap_home").IsValid():
                continue
            if top.IsInstance():                                        # pieces inside an instance cannot be written: a plain prim first
                top.SetInstanceable(False)
            body = top if top.HasAPI(UsdPhysics.RigidBodyAPI) else next((c for c in top.GetChildren() if c.HasAPI(UsdPhysics.RigidBodyAPI)), top)
            DONE[str(root)] = raise_mouth(stage, str(body.GetPath()), k)
            top.CreateAttribute("host2:cap_home", Sdf.ValueTypeNames.String, True).Set(k)        # (asked of the stage: it can be made anew)
            print(f"[host2] cap home: {root}: {DONE[str(root)]}", flush=True)
