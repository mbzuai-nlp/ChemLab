"""the push cap of the 5 mm NMR tube goes onto its glass.  Setting HOST2_CAP_PUSH; default 0 = the cap as shipped.

What is wrong (here a record of the project on the build's two files).  The cap's collision wall is a ring of 12 planks whose inner
faces stand 2.1925 mm from the axis; the tube's top 8 mm are 8 planks with corners at 2.4536 mm and faces at 2.2123 mm.  The cap's faces are inside the glass at every turn
(0.26 mm at a corner, 0.02 mm face to face): by geometry alone the cap's mouth gets 0.00 mm under the tube's top at any lean (capnmr/fit.py shipped).  The room's count of a
cap's turn begins 7 mm over its seat (HOST2_CAP_THREAD), the tube's top is 7.5 mm over it: the cap has to come 0.5 mm down over the glass, and it cannot.
What is DRAWN is no push cap either: a plain sleeve 6.80 mm wide with a bore of 6.03 mm on a 5.00 mm tube, 0.5 mm of air a side.

What the makers give.
  tube   Norell Standard Series 5 mm, 500 MHz class (508-UP-7; the lab's catalogue number S-5-500-7 is not on that page): outer diameter 4.97 +- 0.013 mm, inner 4.20 +- 0.025 mm,
         length 178 mm, glass ASTM Type I Class B (N-51A), "ship with economy caps" (the maker's page "Standard Series NMR tubes", read 12-23).  CITED.
  cap    no maker gives a bore, a lip, an outer diameter or a height (Norell's and Chemglass' cap pages, Sigma-Aldrich, DWK, Wilmad's catalogue: read or searched 12-23).
         Given: "Made from polyethylene, these caps are sized to fit 5mm O.D. NMR sample tubes", "Cap fits tightly to stay in place during increased internal vaporization
         pressure" (Chemglass CG-1842); Norell names "fire-polished tube ends".  So: a polyethylene sleeve that is pushed over the glass and holds by squeezing it.
         Everything about the cap's inside is therefore ESTIMATED here, and marked so.

What this does.  At spawn, before the physics starts, the cap's wall planks are rewritten (the lid plank, the glass, what is drawn, mass, inertia, offsets, friction stay):
  1. above LEAD mm from the mouth: 20 planks whose inner faces stand at the tube's own CITED outer radius, 4.97 / 2 = 2.485 mm: the bore as it is when the cap is on (a
     squeezed sleeve's bore IS the glass's diameter), no room and no press - what the HOST2_CAP_FIT=3 does over the whole height (with 48 planks);
  2. the lowest LEAD mm: the same planks leaning out, to 2.485 + GIVE mm at the mouth.  That is the give of the plastic taken into the shape: a polyethylene mouth opens under
     the fingers' push and the glass's rim is rounded, a rigid plank does neither.  ESTIMATED, default GIVE 0.30 mm over LEAD 1.5 mm:
       0.19 mm  the most the fire-polished rim can be rounded: half the tube's wall, (4.97 - 4.20) / 4 (cited diameters; how round the rim is, is not published);
       0.1 mm   what the mouth opens under about 1 N: a ring 1.5 mm long, 0.9 mm thick (our drawn 6.80 mm less the tube, NOT a maker's number), 2.9 mm mean radius, loaded
                across: 0.149 P R^3 / (E I) = 0.20 mm of diameter a newton at E = 200 MPa (LDPE, general tables 130 .. 390 MPa: 0.30 .. 0.10 mm);
       1.5 mm   how far from its free edge a thin sleeve's opening reaches: sqrt(R t) / (3 (1 - nu^2))^(1/4) = 1.3 mm with nu 0.4 (the textbook's edge length of a shell).
     The lab holds a loose cap up 5 mm over its seat, 2.5 mm under the tube's top: with 1.5 mm the rim is then 1 mm inside the straight bore, and a cap that fingers close on
     there can lean about 2.5 deg (with LEAD 3.0 mm: about 10 deg; line to line: under 2 deg; capnmr/fit_*.txt).
Why not line to line alone (capnmr/fit.py, geometry only, the build's tube pieces): with faces at 2.485 mm over the whole height the cap gets 0.5 mm down only when it is set
within +-0.045 mm of the axis and leans 5 deg or less; with this mouth from +-0.23 mm at every lean up to 15 deg (1.6 to 2.4 mm down from 3 deg of lean on, all 7.5 mm upright).
The wall keeps the importer's 1.05 mm (Matterix scripts/chemsim_labware_import.py min_thickness: PhysX inflates a box whose SMALLEST side is under it), and 20 sides so that
a plank is also 1.05 mm WIDE (1.14 mm; from 22 sides on it is narrower, a plank of a 48-sided ring is 0.47 mm wide).  It passes the old collision outline by 0.20 mm above the mouth
part (HOST2_CAP_FIT=3: 0.16 mm) and by up to 0.52 mm at the mouth's rim.  20 faces at 2.485 mm: the corners between them stand at 2.516 mm, nothing is nearer than the cited radius.

What it does not touch.  The judge for "capped": the lab's own count of the turn and its seat, HOST2_CAP_THREAD's 7 mm, HOST2_CAP_TRUE_TURN.  Uncapping.  Any other cap.
With HOST2_CAP_FIT=3 (or the kind's name there) as well: that part runs first, this one after it on the same cap; the result is this file's.

HOST2_CAP_PUSH: 0 off | 1 the estimate above | G:H = GIVE and LEAD in mm (for tries by hand, e.g. 0.3:3; 0 < G <= 0.6, 1 <= H <= 6).
NOT read back in a simulator yet (pieces 13 -> 41 a cap)."""
from __future__ import annotations

import math
import os

import numpy as np

from . import cap_fit as CF

ENV = "HOST2_CAP_PUSH"
KIND = "norell_nmr_tube_5mm_7in"
TUBE_OD_M = 0.00497                  # CITED: Norell Standard Series 5 mm, outer diameter 4.97 +- 0.013 mm (500 MHz class)
TUBE_ID_M = 0.00420                  # CITED: the same page, inner diameter 4.20 +- 0.025 mm
BORE_FLAT_M = TUBE_OD_M / 2          # the cap's inner faces when it is on: the glass's own radius
GIVE_M = 0.00030                     # ESTIMATED (see above): how far the mouth's faces stand out
LEAD_M = 0.0015                      # ESTIMATED (see above): over which height from the mouth
DRAWN_FLAT_M = 0.003015              # value 2: the DRAWN sleeve of the cap file is 6.03 mm wide inside: the collision wall where the picture's wall is, no number of ours
DRAWN_GIVE_M, DRAWN_LEAD_M = 0.00005, 0.001
SIDES = 20                           # a plank is then 1.14 mm wide; from 22 sides on it is narrower than MIN_WALL_M (see above)
PUSH = {KIND: {"bore_flat_m": BORE_FLAT_M, "give_m": GIVE_M, "lead_m": LEAD_M, "basis": "estimated",
               "source": "tube: outer diameter 4.97 +- 0.013 mm, inner 4.20 +- 0.025 mm (Norell, Standard Series 5 mm NMR tubes, 500 MHz class; CITED). cap: ESTIMATED, no maker gives "
                         "its bore or lip; polyethylene, 'fits tightly' (Chemglass CG-1842); the mouth's give from the rim's rounding (at most half the wall, 0.19 mm) and a "
                         "polyethylene ring's opening under about 1 N (0.1 mm at 200 MPa)"}}
DONE: dict = {}


def value() -> str:
    return os.environ.get(ENV, "0").strip()


def spec():
    """None when off, else (give_m, lead_m).  A value that is neither 0, 1 nor G:H in the allowed range is an error, not 'off'."""
    v = value()
    if v in ("", "0"):
        return None
    if v == "1":
        return GIVE_M, LEAD_M
    if v == "2":
        return DRAWN_GIVE_M, DRAWN_LEAD_M
    try:
        g, h = (float(x) for x in v.split(":"))
    except ValueError:
        raise ValueError(f"{ENV}={v!r}: 0, 1 or GIVE:LEAD in mm") from None
    if not (0.0 < g <= 0.6 and 1.0 <= h <= 6.0):
        raise ValueError(f"{ENV}={v!r}: GIVE over 0 up to 0.6 mm, LEAD 1 to 6 mm")
    return 1e-3 * g, 1e-3 * h


def bore(kind) -> float:
    """How far the wall's inner faces stand from the axis (m): the glass's own radius; with value 2 where the asset's own picture has the sleeve's inner face."""
    return DRAWN_FLAT_M if value() == "2" else PUSH[kind]["bore_flat_m"]


def on() -> bool:
    return spec() is not None


def kind_of(usd_path) -> str | None:
    """The kind whose CAP file this is (.../chemsim_labware/<kind>/cap.usda), if the setting is on and the kind is a push cap of this file."""
    if not on():
        return None
    p = str(usd_path or "").replace("\\", "/")
    if not p.endswith("/cap.usda"):
        return None
    k = p.rsplit("/", 2)[-2]
    return k if k in PUSH else None


# ------------------------------------------------------------------------------------------------ pure (unit-tested)
def give_of_ring_m_per_n(e_pa, wall_m, mean_radius_m, length_m) -> float:
    """How much wider (diameter, m) a thin ring gets across a pair of opposite forces of 1 N pushing it open: 0.149 P R^3 / (E I), I = L t^3 / 12 (the textbook's ring)."""
    return 0.149 * mean_radius_m ** 3 / (e_pa * length_m * wall_m ** 3 / 12.0)


def plan(old, bore_flat_m, give_m, lead_m, sides=SIDES, min_wall=CF.MIN_WALL_M, edge=CF.EDGE) -> dict:
    """old: the wall planks as they are [(centre xyz, yaw_rad, (thickness, width, height))] in the cap's frame, upright, one ring round the z axis.
    -> {"n", "upper": [(centre, yaw, size)] boxes, "lower": [(centre, yaw, points (8, 3) in the plank's frame)], ...}:
    upper: n planks, inner faces bore_flat_m from the axis, from lead_m over the mouth to the old planks' top;
    lower: n planks under them whose inner faces lean out from bore_flat_m at lead_m to bore_flat_m + give_m at the mouth, as thick (square to the face) as the upper ones."""
    c = np.array([p[0] for p in old], float)
    s = np.array([p[2] for p in old], float)
    rc = np.hypot(c[:, 0], c[:, 1])
    if len(old) < 3 or rc.min() < 1e-5 or np.ptp(rc) > 2e-5 or np.ptp(s, axis=0).max() > 2e-5 or np.ptp(c[:, 2]) > 2e-5:
        raise ValueError(f"cap push: the wall is not one ring of equal planks ({len(old)} pieces)")
    t0, w0, h0 = (float(v) for v in s.mean(0))
    r0, zc = float(rc.mean()), float(c[:, 2].mean())
    z_lo, z_hi = zc - h0 / 2, zc + h0 / 2
    inner0, corner0 = r0 - t0 / 2, math.hypot(r0 + t0 / 2, w0 / 2)
    if inner0 > bore_flat_m + 1e-6:
        raise ValueError(f"cap push: the wall stands at {inner0:.6f} m, wider than the bore {bore_flat_m:.6f} m asked")
    if not (give_m > 0 and lead_m > 0 and z_hi - z_lo - lead_m >= 0.001):
        raise ValueError(f"cap push: give {give_m} m over {lead_m} m does not go into a wall {z_hi - z_lo:.6f} m high")
    n, t = int(sides), float(min_wall)
    a0 = float(old[0][1])
    tr = t * math.hypot(1.0, give_m / lead_m)               # radial thickness of a leaning plank that is t thick square to its face
    w_up = 2 * (bore_flat_m + t) * math.tan(math.pi / n) * edge
    w_top = 2 * (bore_flat_m + tr) * math.tan(math.pi / n) * edge
    w_bot = 2 * (bore_flat_m + give_m + tr) * math.tan(math.pi / n) * edge
    rcn = bore_flat_m + t / 2
    zu, hu, zl = (z_lo + lead_m + z_hi) / 2, z_hi - z_lo - lead_m, z_lo + lead_m / 2
    low = [(-t / 2 + (0.0 if sz > 0 else give_m) + (0.0 if sx < 0 else tr), sy * (w_top if sz > 0 else w_bot) / 2, sz * lead_m / 2) for sz in (1, -1) for sy in (-1, 1) for sx in (-1, 1)]
    upper, lower = [], []
    for k in range(n):
        a = a0 + 2 * math.pi * k / n
        upper.append(((rcn * math.cos(a), rcn * math.sin(a), zu), a, (t, w_up, hu)))
        lower.append(((rcn * math.cos(a), rcn * math.sin(a), zl), a, [tuple(p) for p in low]))
    corner_up = math.hypot(bore_flat_m + t, w_up / 2)
    corner_mouth = math.hypot(bore_flat_m + give_m + tr, w_bot / 2)
    return {"n": n, "upper": upper, "lower": lower, "bore_flat_m": bore_flat_m, "mouth_flat_m": bore_flat_m + give_m, "lead_m": lead_m, "wall_m": t,
            "lean_deg": math.degrees(math.atan2(give_m, lead_m)), "z_m": (z_lo, z_hi), "outline_passed_m": max(0.0, corner_up - corner0),
            "outline_passed_mouth_m": max(0.0, corner_mouth - corner0), "old": {"n": len(old), "inner_flat_m": inner0, "outer_corner_m": corner0, "wall_m": t0}}


def flat_at(pl, z_m) -> float:
    """The inner faces' distance from the axis at height z_m (cap frame) of a plan."""
    z_lo = pl["z_m"][0]
    if z_m >= z_lo + pl["lead_m"]:
        return pl["bore_flat_m"]
    return pl["bore_flat_m"] + (pl["mouth_flat_m"] - pl["bore_flat_m"]) * (z_lo + pl["lead_m"] - z_m) / pl["lead_m"]


# ---------------------------------------------------------------- on the stage
_BOX_FACES = [0, 1, 3, 2, 4, 6, 7, 5, 6, 2, 3, 7, 4, 5, 1, 0, 4, 0, 2, 6, 5, 7, 3, 1]        # cap_fit.repair's, for points in cap_fit.box_points' order


def repair(stage, root, give_m=GIVE_M, lead_m=LEAD_M, kind=KIND) -> dict:
    """The cap at `root` gets the wall of plan(); -> what was done.  The wall may be the build's (12 planks) or cap_fit's (48 at the bore already; the planks not needed are set inactive)."""
    from pxr import Gf, UsdGeom, Vt

    old = CF.wall(stage, root)
    for x, _m, _c, _a, _s in old:
        ops = [o.GetOpName() for o in UsdGeom.Xformable(x).GetOrderedXformOps()]
        if ops != ["xformOp:translate", "xformOp:orient"]:
            raise RuntimeError(f"cap push: {kind}: plank {x.GetName()} is placed by {ops}")
    pl = plan([(c, a, s) for _x, _m, c, a, s in old], bore(kind), give_m, lead_m)
    scope = old[0][0].GetParent()
    have = {c.GetName() for c in scope.GetChildren()}
    prims = [(x, m) for x, m, _c, _a, _s in old]
    k = 0
    while len(prims) < 2 * pl["n"]:                    # the further planks: copies of the first one (as cap_fit.repair makes them)
        name = f"c{k:03d}"
        k += 1
        if name in have:
            continue
        x0, m0 = prims[0]
        x = UsdGeom.Xform.Define(stage, scope.GetPath().AppendChild(name)).GetPrim()
        m = UsdGeom.Mesh.Define(stage, x.GetPath().AppendChild(m0.GetName())).GetPrim()
        for src, dst in ((x0, x), (m0, m)):
            for sch in src.GetAppliedSchemas():
                if sch not in dst.GetAppliedSchemas():
                    dst.AddAppliedSchema(sch)
            for t in src.GetAttributes():
                if t.HasAuthoredValue():
                    dst.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom(), t.GetVariability()).Set(t.Get())
            for r in src.GetRelationships():
                if r.HasAuthoredTargets():
                    dst.CreateRelationship(r.GetName(), r.IsCustom()).SetTargets(r.GetTargets())
        prims.append((x, m))
    for x, _m in prims[2 * pl["n"]:]:                  # more planks than are needed (cap_fit's 48): the rest is switched off, physics does not read an inactive piece
        x.SetActive(False)
    prims = prims[:2 * pl["n"]]
    pieces = [(c, a, CF.box_points(size)) for c, a, size in pl["upper"]] + [(c, a, pts) for c, a, pts in pl["lower"]]
    for (x, m), (c, a, pts) in zip(prims, pieces):
        x.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[float(v) for v in c]))
        x.GetAttribute("xformOp:orient").Set(Gf.Quatd(*CF.yaw_quat(a)))
        mesh = UsdGeom.Mesh(m)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in p]) for p in pts]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4] * 6))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(_BOX_FACES))
        if m.GetAttribute("extent").HasAuthoredValue():
            P = np.array(pts, float)
            m.GetAttribute("extent").Set(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in P.min(0)]), Gf.Vec3f(*[float(v) for v in P.max(0)])]))
    return {"kind": kind, "basis": PUSH[kind]["basis"], "planks": 2 * pl["n"], "planks_before": pl["old"]["n"], "bore_flat_mm": round(1e3 * pl["bore_flat_m"], 4),
            "mouth_flat_mm": round(1e3 * pl["mouth_flat_m"], 4), "lead_mm": round(1e3 * pl["lead_m"], 3), "inner_flat_before_mm": round(1e3 * pl["old"]["inner_flat_m"], 4),
            "outline_passed_mm": round(1e3 * pl["outline_passed_m"], 3), "outline_passed_mouth_mm": round(1e3 * pl["outline_passed_mouth_m"], 3), "wall_mm": round(1e3 * pl["wall_m"], 3)}


class RepairPart:
    """host2's entry in the build's part list, AFTER cap_fit's (so that a cap named there too ends as this file makes it) and before the parts that write a collider's
    final offsets and materials."""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        k = kind_of(getattr(cfg, "usd_path", None))
        if k is None:
            return
        import isaaclab.sim as sim_utils
        from pxr import Sdf, UsdPhysics

        give_m, lead_m = spec()
        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            top = stage.GetPrimAtPath(str(root))
            if not top.IsValid() or top.GetAttribute("host2:cap_push").IsValid():
                continue
            if top.IsInstance():                                        # pieces inside an instance cannot be written: a plain prim first
                top.SetInstanceable(False)
            body = top if top.HasAPI(UsdPhysics.RigidBodyAPI) else next((c for c in top.GetChildren() if c.HasAPI(UsdPhysics.RigidBodyAPI)), top)
            DONE[str(root)] = repair(stage, str(body.GetPath()), give_m, lead_m, k)
            top.CreateAttribute("host2:cap_push", Sdf.ValueTypeNames.String, True).Set(f"{k} {1e3 * give_m:g}:{1e3 * lead_m:g}")        # (asked of the stage: it can be made anew)
            print(f"[host2] cap push: {root}: {DONE[str(root)]}", flush=True)
