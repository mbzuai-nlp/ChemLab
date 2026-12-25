"""A syringe holder at the small syringe's place.  Setting HOST2_SYRINGE_STAND=1; absent or 0 = the lab as it was.

What was wrong: the four 2 mL syringes of the water panel (lab 2) stand free on their 4 mm Luer tips at analysis_drawer:D1 to D4, 80 mm apart.  A thing
that stands so falls from 3 deg of lean on; it can be taken from above only at the plunger; set back on its tip it falls and takes its neighbour along.  Of
the 32 hand tries of the draw 8 were lost to exactly this (taking 2, carrying by the plunger 4, set back 2), 1 was OK.
the project approved a holder for these syringes on 11-22 (row 6211, item_racks.py of the build: "the syringes must be in a rack at step 0"); it stands
behind a gate that is closed since 12-15 (EB_PHYS1214_CAV_ITEM_RACKS: a body more in the scene), so the rooms never had it.

What is added, for the places named in PLACES (task -> place keys; a task or place not named: nothing changes):
  one McMaster-Carr 5823N1 "Syringe Holder" per place, the holder of that row, with that row's numbers.
    PUBLISHED (https://www.mcmaster.com/products/syringe-holders/, read 2026-11-22 by the row's author and again 2026-12-23): for 3 syringes,
      holes 0.61 / 0.79 / 1.08 in (15.49 / 20.07 / 27.43 mm), 3 in wide x 4 in deep x 5 3/4 in high (76.2 x 101.6 x 146.05 mm), metal,
      "hang syringes when not in use", "work with most 5 ml to 30 ml syringes".
    ASSUMED by the library row (the page shows no drawing), taken over unchanged: a bent sheet stand (base, rear upright, top plate), sheet 2 mm steel,
      the holes in one row across the width with equal webs (3.3 mm), in the middle of the depth.
    ESTIMATED here: friction 0.30 / 0.25 (steel sheet against polypropylene), colour.
  The 2 mL syringe hangs in the SMALL hole by its finger flange (22 x 10.5 mm against a 15.49 mm hole: it cannot fall through in any turn; the
  10.5 mm barrel has 2.5 mm of air on every side).  Its origin is then 74.05 mm over the surface (top plate 146.05 mm, flange underside 72 mm over the
  origin), its Luer tip end 76 mm over the surface.  The maker names 5 to 30 mL: a 2 mL syringe is below that range and hangs loosely; that is said, not hidden.
  The holder is fixed on the surface (static bodies, as the lab's pads, room/rests.py and room/vial_rack.py): the small hole's middle over the place's
  own point, the upright on the side away from the robot's station, the width along the robot's line.  One holder per place, as in the library row
  (the two larger holes hold nothing of this task: the 22 mm flange would hold in the 20.07 mm hole by under 1 mm a side).
  Bodies: boxes.  Each hole is made as an EIGHT-sided hole about the published circle (the square of the hole's width with its four corners cut by
  boxes turned 45 deg); the library's own body has 16-sided holes about the same circle.  The largest hole's corner boxes are 0.30 r deep instead of
  0.41 r (they would stand 0.7 mm out of the plate's side): four notches of 3 x 1.6 mm at that hole's corners.  Marked as simplifications; drawn the same.
  The place's point of rest is raised to the hanging seat in the build's own target objects (room/rests.py's code is used), so where(), the place
  judge, the helper's set-down, the facts and the reward measure against the hanging syringe.  A syringe that stands at its place at the open of the
  task is hung into its holder (the build's own pose writer; room/standing.py keeps it until the physics has the holder).
No tolerance, amount, verb list, text or judge changes.  The place judge is the lab's own (base centre within its own numbers, tilted less than 15 deg).

What a hand can do with it that it could not before (stand-alone physics; NOT shown with the lab's hands yet):
  the barrel is free from the front and both sides under the plate (60 mm of it) - one hand takes it there, palm toward the upright, and pushes the
  syringe up through the hole; the other hand takes the barrel between plate and flange; the plunger is never touched.  Set back: the tip into the
  hole from above (2.5 mm a side), let go up to 25 mm over the seat: it drops and hangs.
NOT there: the plunger is still one piece with the barrel (the draw stays the two-hand rule of rua/host2/syringe_hand.py); the holder does not hold
the syringe for a one-hand draw (it only hangs); nothing else may stand inside a holder's foot (the open says so aloud if something does).
"""
from __future__ import annotations

import math
import os

ENV = "HOST2_SYRINGE_STAND"
ROOT = "/World/rua_syringe_stands"
COLOUR = (0.62, 0.64, 0.66)          # the library body's own colour
FRICTION = (0.30, 0.25)              # static, dynamic: an estimate
IN = 0.0254
SIZE = (3.0 * IN, 4.0 * IN, 5.75 * IN)             # width, depth, height: published
HOLES = (0.61 * IN, 0.79 * IN, 1.08 * IN)          # published
SHEET = 0.002                                      # the library row's assumption
WEB = (SIZE[0] - sum(HOLES)) / 4.0                 # equal webs: the library row's assumption (3.302 mm)
HOLE_X = tuple(-SIZE[0] / 2.0 + WEB * (i + 1) + sum(HOLES[:i]) + HOLES[i] / 2.0 for i in range(3))     # the holes' middles across the width
SYRINGE = {"type": "labware.antonpaar_syringe_2ml_luer_51974", "hole": 0, "flange_z": 0.072, "tip_z": 0.002, "od": 0.0105, "flange": (0.022, 0.0105)}
SEAT = SIZE[2] - SYRINGE["flange_z"]               # the hanging syringe's origin over the surface: 0.07405
CORNER_DEEP = (math.sqrt(2.0) - 1.0, math.sqrt(2.0) - 1.0, 0.30)    # the corner boxes' depth in hole radii (see the module text for the third)
TEXT = "McMaster-Carr 5823N1 syringe holder"
PLACES = {
    "l6_lab2_water_panel": ("analysis_drawer:D1", "analysis_drawer:D2", "analysis_drawer:D3", "analysis_drawer:D4"),
}
STATE = {"stands": {}}               # place key -> {"item", "base", "yaw", "by", "seat_z", "top_z", "boxes"}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def parts() -> list:
    """[(name, (x, y, z of the middle), (sx, sy, sz), turn about z in rad)] in the holder's frame: x across the width (the small hole at -x), +y the
    upright's side, z from the surface."""
    w, d, h = SIZE
    t, zt = SHEET, SIZE[2] - SHEET / 2.0
    out = [("base", (0.0, 0.0, t / 2.0), (w, d, t), 0.0),
           ("upright", (0.0, d / 2.0 - t / 2.0, t + (h - 2.0 * t) / 2.0), (w, t, h - 2.0 * t), 0.0)]
    edges = [-w / 2.0] + [v for i in range(3) for v in (HOLE_X[i] - HOLES[i] / 2.0, HOLE_X[i] + HOLES[i] / 2.0)] + [w / 2.0]
    for i in range(0, len(edges), 2):                                              # the four webs, over the whole depth
        out.append((f"web{i // 2}", ((edges[i] + edges[i + 1]) / 2.0, 0.0, zt), (edges[i + 1] - edges[i], d, t), 0.0))
    for i in range(3):
        r = HOLES[i] / 2.0
        for nm, sg in (("front", -1.0), ("rear", 1.0)):                             # the plate in front of and behind the hole
            out.append((f"h{i}_{nm}", (HOLE_X[i], sg * (r + (d / 2.0 - r) / 2.0), zt), (2.0 * r, d / 2.0 - r, t), 0.0))
        deep, wide = CORNER_DEEP[i] * r, 2.0 * r * math.tan(math.pi / 8.0)
        for k in range(4):                                                         # the four cut corners: an eight-sided hole about the circle
            a = math.pi / 4.0 + k * math.pi / 2.0
            out.append((f"h{i}_c{k}", (HOLE_X[i] + (r + deep / 2.0) * math.cos(a), (r + deep / 2.0) * math.sin(a), zt), (deep, wide, t), a))
    return out


def origin(point, yaw: float) -> tuple:
    """the middle of the holder's foot on the surface, its small hole's middle over `point`"""
    return (float(point[0]) - math.cos(yaw) * HOLE_X[SYRINGE["hole"]], float(point[1]) - math.sin(yaw) * HOLE_X[SYRINGE["hole"]], float(point[2]))


def boxes(point, yaw: float) -> list:
    """[(name, centre, size, yaw)] in the room: the holder on the surface, its small hole over `point` (x, y, z of the surface), its width along `yaw`,
    its upright toward yaw + 90 deg."""
    o, c, s = origin(point, yaw), math.cos(float(yaw)), math.sin(float(yaw))
    return [(n, (o[0] + c * x - s * y, o[1] + s * x + c * y, o[2] + z), tuple(float(v) for v in sz), float(yaw) + a) for n, (x, y, z), sz, a in parts()]


def foot(point, yaw: float) -> list:
    """the four corners of the holder's foot in the room"""
    o, c, s = origin(point, yaw), math.cos(float(yaw)), math.sin(float(yaw))
    return [(o[0] + c * x - s * y, o[1] + s * x + c * y) for x, y in ((-SIZE[0] / 2, -SIZE[1] / 2), (SIZE[0] / 2, -SIZE[1] / 2), (SIZE[0] / 2, SIZE[1] / 2), (-SIZE[0] / 2, SIZE[1] / 2))]


def inside(point, yaw: float, xy, margin: float = 0.0) -> bool:
    """is the room point xy inside the foot of the holder at `point` (grown by margin)?"""
    o, c, s = origin(point, yaw), math.cos(float(yaw)), math.sin(float(yaw))
    dx, dy = float(xy[0]) - o[0], float(xy[1]) - o[1]
    return abs(c * dx + s * dy) <= SIZE[0] / 2.0 + margin and abs(-s * dx + c * dy) <= SIZE[1] / 2.0 + margin


def author(stage, path: str, bx) -> int:
    """Static boxes, drawn and solid (the same way as room/rests.py author; own colour and friction).  An earlier open on the same stage is replaced."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    for p in (ROOT, path):
        if not stage.GetPrimAtPath(p).IsValid():
            UsdGeom.Xform.Define(stage, Sdf.Path(p))
    mp = f"{ROOT}/steel"
    if not stage.GetPrimAtPath(mp).IsValid():
        m = UsdShade.Material.Define(stage, mp)
        pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        pm.CreateStaticFrictionAttr(FRICTION[0])
        pm.CreateDynamicFrictionAttr(FRICTION[1])
        pm.CreateRestitutionAttr(0.0)
    mat = UsdShade.Material(stage.GetPrimAtPath(mp))
    for name, c, s, yaw in bx:
        q = f"{path}/{name}"
        if stage.GetPrimAtPath(q).IsValid():
            stage.RemovePrim(q)
        b = UsdGeom.Cube.Define(stage, q)
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddRotateZOp().Set(math.degrees(yaw))
        b.AddScaleOp().Set(Gf.Vec3f(*s))
        b.CreateDisplayColorAttr([Gf.Vec3f(*COLOUR)])
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    return len(bx)


def heading(inner, t) -> tuple:
    """(the holder's yaw, from what): its width along the robot's line at the place's station, its upright away from the robot (the station's facing);
    a place without a station of the room: the target's own heading (the build: a holder's front is its -y turned by yaw_w)."""
    try:
        from .. import scene as SC

        st = (SC.stations(inner) or {}).get(str(getattr(t, "station", "") or ""))
        if st is not None and st.get("facing_yaw") is not None:
            return float(st["facing_yaw"]) - math.pi / 2.0, f"station {t.station}"
    except Exception:  # noqa: BLE001 - no station table here: the target's heading
        pass
    return float(getattr(t, "yaw_w", 0.0) or 0.0), "the place's own heading"


def install(inner, inv, locate, stage=None) -> dict:
    """locate(inner, place key) -> world location (room/port.py).  -> {place key: what was made}; {} for a task without a named place or without the setting."""
    want = PLACES.get(str((inv or {}).get("task") or "")) or ()
    STATE["stands"] = {}
    if not want or not on():
        return {}
    from . import rests as RST
    from . import standing as STD

    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    scene, out, items = inner.scene, {}, (inv or {}).get("items") or {}
    for key in want:
        place, _, pos = key.partition(":")
        cid = next((c for c, v in items.items() if v.get("type") == SYRINGE["type"] and (v.get("location") or {}).get("place") == place
                    and str((v.get("location") or {}).get("position")) == pos), None)
        t = scene.target(dict(locate(inner, key)), cid) if cid else None
        if t is None or isinstance(t, (list, tuple)) or getattr(t, "rest_w", None) is None:
            out[key] = "no point of rest there" if cid else "no 2 mL syringe starts there"
            continue
        obj = scene.containers.get(cid, cid)
        p, q = inner.pose(obj)
        r0 = tuple(float(c) for c in t.rest_w)
        if getattr(t, "_rua_rest", False):                                    # a second open on the same targets: the surface is SEAT - d0 below; d0 is not known again
            out[key] = "already raised"
            continue
        here = abs(float(p[0]) - r0[0]) < 0.01 and abs(float(p[1]) - r0[1]) < 0.01 and abs(float(p[2]) - r0[2]) < 0.01
        d0 = (float(p[2]) - r0[2]) if here else 0.0                           # the standing syringe's origin over the place's point (the build's own rest)
        surface = r0[2] + d0 + SYRINGE["tip_z"]                               # where its Luer tip end stands: the surface
        h = (surface + SEAT) - (r0[2] + d0)                                   # the origin's way up from standing to hanging
        RST._raise(scene, t, cid, key, h)
        base = (r0[0], r0[1], surface)
        yaw, by = heading(inner, t)
        bx = boxes(base, yaw)
        path = f"{ROOT}/{key.replace(':', '_')}"
        author(stage, path, bx)
        STATE["stands"][key] = {"item": cid, "base": base, "yaw": yaw, "by": by, "seat_z": surface + SEAT, "top_z": surface + SIZE[2], "boxes": bx}
        out[key] = {"item": cid, "hole_at": [round(c, 4) for c in base], "yaw_deg": round(math.degrees(yaw), 1), "by": by, "raised_mm": round(h * 1e3, 2),
                    "seat_z": round(surface + SEAT, 4), "top_z": round(surface + SIZE[2], 4), "boxes": len(bx)}
        if here:                                                              # it stands at its place at the open: hung into the holder, as it is turned
            from matterix_tasks.chemlab_embodied import god_assist as GA

            at = ((base[0], base[1], surface + SEAT), tuple(float(c) for c in q))
            GA._write_pose(inner, obj, at[0], at[1])
            out[key]["start"] = {"lifted_mm": round((at[0][2] - float(p[2])) * 1e3, 2)}
            STD.expect(obj, f"syringe stand {key}", [(f"{path}/{n}", c) for n, c, _s, _y in bx if n in ("base", "upright", "h0_front", "h0_rear")], at=at)
    made = STATE["stands"]
    for key, r in made.items():                                               # said aloud: a foot that meets another holder's, a thing of the lab inside a foot
        bad = [k for k, o in made.items() if k != key and any(inside(r["base"], r["yaw"], c) for c in foot(o["base"], o["yaw"]))]
        own = {v["item"] for v in made.values()}
        for cid, obj in (getattr(scene, "containers", None) or {}).items():
            if cid in own:
                continue
            try:
                pc, _q = inner.pose(obj)
            except Exception:  # noqa: BLE001 - not a body of this scene
                continue
            if inside(r["base"], r["yaw"], pc, 0.005) and r["base"][2] - 0.02 < float(pc[2]) < r["top_z"] + 0.02:
                bad.append(cid)
        if bad:
            out[key]["IN_THE_WAY"] = sorted(bad)
    (inner.__dict__.get("_where_places_cache") or {}).clear()                 # where()'s list of places per container: made anew from the raised targets
    return out


def facts(key: str):
    """One line for the step's facts about the holder at a place (None: none there): what it is, where the hole, the plate and the upright are, and
    how the syringe hangs.  Sizes and heights only; no advice."""
    r = STATE["stands"].get(key)
    if r is None:
        return None
    b, yaw = r["base"], r["yaw"]
    rear = (-math.sin(yaw), math.cos(yaw))
    return (f"The place {key} is the small hole of a syringe holder fixed on the surface ({TEXT}: {SIZE[0] * 1e3:.0f} mm wide, {SIZE[1] * 1e3:.0f} mm deep, "
            f"{SIZE[2] * 1e3:.0f} mm high; a 2 mm base, a 2 mm top plate, a 2 mm upright along the side toward [{rear[0]:.2f}, {rear[1]:.2f}] at {SIZE[1] / 2 * 1e3:.0f} mm from the hole; "
            f"open on the other three sides): the hole is {HOLES[0] * 1e3:.1f} mm wide, its middle at [{b[0]:.3f}, {b[1]:.3f}], the top plate's top at z {r['top_z']:.3f}, "
            f"the surface at z {b[2]:.3f}. A 2 mL syringe hangs in it by its finger flange (22 x 10.5 mm), barrel O 10.5 mm down through the hole "
            f"({(HOLES[0] - SYRINGE['od']) / 2 * 1e3:.1f} mm of air a side): {((SIZE[2] - SHEET) - (SEAT + 0.010)) * 1e3:.0f} mm of barrel are free under the plate "
            f"(z {b[2] + SEAT + 0.010:.3f} to {r['top_z'] - SHEET:.3f}), flange, plunger rod and thumb disc stand over the plate.")
