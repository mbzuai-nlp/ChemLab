"""A real 50-place rack for 12 x 32 mm vials round a 2 mL vial's place (12-23/24).
Setting HOST2_VIAL_RACK50=1; absent or 0 = the lab as it was.  NEW EQUIPMENT: in no room, no list and no version; it waits for the project's yes.

Why.  The 2 mL sample vials (Agilent 5182-0715, the library's labware.agilent_vial_2ml_screw: 11.6 mm wide, 30.5 mm of glass, cap seat 25.5 mm over the foot,
1.96 g) are opened and closed 40 times in two tasks while they stand free on a pad.  A person stands such vials in a vial rack.  an earlier check built the library's
SCIEX PA 800 Plus tray round the place (HOST2_VIAL_RACK, a capillary-electrophoresis tray, 16 mm deep wells); this is the rack a gas-chromatography bench has.

The product: WHEATON polypropylene vial rack, 50 positions, 12.5 mm open ID, DWK Life Sciences art. 985800.
  PUBLISHED  (a distributor's page read 12-23, https://www.analytics-shop.com/us/wn985800 : "Vial rack, PP, 100x190x22, cup ID 12.5 mm, for 50 vials";
             "Each well has an opening in the bottom to facilitate drainage"; "stable and stackable, even when the vials are in place"; "Alphanumeric indexing";
             a second one, zoro.com G5869534: 7 31/64 in x 3 15/16 in x 7/8 in, tube size 12.5 mm, for 12 x 32 mm autosampler vials, polypropylene, white):
             100 x 190 x 22 mm, 50 wells of 12.5 mm, polypropylene.
  SEEN IN A SEARCH EXTRACT ONLY (the maker's own page answered 403 and was not fetched another way): 5 x 10 wells.
  ESTIMATED, on no page: the pitch (18 mm both ways: the one square pitch that leaves the same 14 mm from the outer wells' middles to the rim on both sides:
             9 x 18 + 28 = 190, 4 x 18 + 28 = 100); the well's depth (20 mm: a 2 mm floor under a 22 mm rack; NO maker publishes a depth; a marketplace text for
             another 50-place rack says "about 14 mm"); the mass; friction 0.35 / 0.30 (polypropylene against glass, a number for his tray).
  SIMPLIFIED, marked: each round well is a square well 12.5 mm wide between bars (the way: the play in the four main directions is the round well's,
             0.45 mm a side for the library's 11.6 mm vial: it can lean 2.6 deg at most in a 20 mm deep well); the drain opening in the floor is not made.

What the rack does and does not do (the numbers a person's hand and ours meet):
  - it keeps the vial standing and in its place.  It does NOT keep it from turning about its own axis: a round well 0.9 mm wider than the vial, friction only.
    No maker of a 12 x 32 mm rack names a hold against turning (searched 12-23: Wheaton, Thermo SureSTART 6EVR1232B, Restek 22856, MicroSolv 9502R, Supelco 23207,
    Waters 186004487; Restek's rack with "vials lock in rack for one-handed cap removal" is for 6 to 20 mL headspace vials).
  - its top is 20 mm over the vial's foot (ESTIMATED depth): 4.45 mm of straight glass and the neck stand free under the cap, whose lower edge is 26 mm over the foot.

The rack is fixed on the surface (static boxes, as the lab's pads, room/rests.py's rests and the tray; an earlier check: the fixed form is the one to train with,
the lab does not save and put back a loose body made after the build).  The named well's middle stands on the place's own point of rest, which is raised by the
floor (2 mm) with room/rests.py's own code.  No tolerance, amount or judge changes.

Code: parts(), boxes(), author(), install() and facts() are an earlier check's, with this product's table.
"""
from __future__ import annotations

import math
import os

ENV = "HOST2_VIAL_RACK50"
ROOT = "/World/rua_vial_racks50"
COLOUR = (0.93, 0.93, 0.90)             # white polypropylene (the second page: "White")
PUBLISHED = {"maker": "DWK Life Sciences (WHEATON)", "article": "985800", "size_mm": (100.0, 190.0, 22.0), "wells": 50, "well_id_mm": 12.5, "material": "polypropylene",
             "source": "https://www.analytics-shop.com/us/wn985800 (read 2026-12-23); zoro.com G5869534 (read 2026-12-23)"}
SEARCH_EXTRACT = {"layout": (5, 10)}    # the maker's page (dwk.com) answered 403; not fetched another way
ESTIMATED = {"pitch_mm": 18.0, "well_depth_mm": 20.0, "floor_mm": 2.0, "friction": (0.35, 0.30), "mass_kg": 0.12}
VIAL = {"asset": "labware.agilent_vial_2ml_screw", "radius_m": 0.0058, "glass_m": 0.0305, "body_top_m": 0.02445, "cap_seat_m": 0.0255, "cap_low_edge_m": 0.026}    # the library's numbers; the cap's lower edge: the reading
FRICTION = ESTIMATED["friction"]
KINDS = {
    # size (across, along, height), floor, well width, pitch (across, along), wells (across, along): m; across = the rack's short side
    "wheaton_985800": {"asset": None, "size": tuple(v / 1e3 for v in PUBLISHED["size_mm"]), "floor": ESTIMATED["floor_mm"] / 1e3, "hole": PUBLISHED["well_id_mm"] / 1e3,
                       "pitch": (ESTIMATED["pitch_mm"] / 1e3,) * 2, "n": SEARCH_EXTRACT["layout"], "text": "WHEATON polypropylene vial rack, 50 wells for 12 x 32 mm vials (DWK 985800)",
                       "for": ("vial_2ml",)},
}
PLACES = {
    # only a place where the task's verb list stands nothing but 2 mL vials, and only for the proof by hand: hood_pad:P2 of the ester task (six vials, one at a
    # time, ten uncaps and ten recaps), the place of the tray and of the tries.  Well (5, 1) is the corner nearest the robot on its left as it stands at
    # the hood (the convention: the across axis points at the robot, the long side to the robot's right): 14 mm of rack toward the robot and to the left.
    "l6_lab1_gc_monitored_ester": {"hood_pad:P2": {"kind": "wheaton_985800", "hole": (5, 1)}},
}
STATE = {"racks": {}}                   # place key -> {"kind", "base", "yaw", "hole", "top_z", "floor_z", "boxes"}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def top_over_foot(kind: str = "wheaton_985800") -> float:
    """how high the rack's top stands over the foot of a vial in a well, m"""
    k = KINDS[kind]
    return k["size"][2] - k["floor"]


def free_glass(kind: str = "wheaton_985800") -> dict:
    """what of the library's 2 mL vial stands out of the rack, m: the straight glass under the shoulder, all glass, and up to the cap's lower edge"""
    t = top_over_foot(kind)
    return {"straight_glass": VIAL["body_top_m"] - t, "glass": VIAL["glass_m"] - t, "under_the_cap": VIAL["cap_low_edge_m"] - t}


def play(kind: str = "wheaton_985800") -> dict:
    """the vial's play in its well: m a side, and the most it can lean, deg"""
    k = KINDS[kind]
    side = k["hole"] / 2.0 - VIAL["radius_m"]
    return {"side_m": side, "lean_deg": math.degrees(math.atan2(2.0 * side, top_over_foot(kind)))}


def hole_xy(kind: str, hole) -> tuple:
    """the middle of well (i across 1.., j along 1..) from the rack's middle, in the rack's frame (x across, y along)"""
    k = KINDS[kind]
    return ((int(hole[0]) - (k["n"][0] + 1) / 2.0) * k["pitch"][0], (int(hole[1]) - (k["n"][1] + 1) / 2.0) * k["pitch"][1])


def parts(kind: str) -> list:
    """[(name, (x, y, z of the middle), (sx, sy, sz))] in the rack's frame, z from the surface: the floor and the bars between the wells"""
    k = KINDS[kind]
    (sx, sy, h), fl, w, (nx, ny) = k["size"], k["floor"], k["hole"], k["n"]
    out = [("floor", (0.0, 0.0, fl / 2.0), (sx, sy, fl))]
    for name, n, size, axis in (("bar_x", nx, sx, 0), ("bar_y", ny, sy, 1)):
        p = k["pitch"][axis]
        edges = [-size / 2.0] + [v for i in range(n) for v in ((i - (n - 1) / 2.0) * p - w / 2.0, (i - (n - 1) / 2.0) * p + w / 2.0)] + [size / 2.0]
        for i in range(0, len(edges), 2):                                   # the solid between two wells, and the two rims
            a, b = edges[i], edges[i + 1]
            c, s = [0.0, 0.0, fl + (h - fl) / 2.0], [sx, sy, h - fl]
            c[axis], s[axis] = (a + b) / 2.0, b - a
            out.append((f"{name}{i // 2}", tuple(c), tuple(s)))
    return out


def boxes(kind: str, point, yaw: float, hole) -> list:
    """[(name, centre, size, yaw)] in the room: the rack standing on the surface under `point` (x, y, z of the surface), its well `hole` over the point, its long side at `yaw`"""
    hx, hy = hole_xy(kind, hole)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    to = lambda x, y: (float(point[0]) + c * (y - hy) - s * (-(x - hx)), float(point[1]) + s * (y - hy) + c * (-(x - hx)))    # the rack's y (long side) along yaw
    out = []
    for name, (x, y, z), (sx, sy, sz) in parts(kind):
        X, Y = to(x, y)
        out.append((name, (X, Y, float(point[2]) + z), (sy, sx, sz), float(yaw)))
    return out


def footprint(kind: str, point, yaw: float, hole) -> list:
    """the four corners of the rack in the room, (x, y): for a look at what stands in its way before it is made"""
    (sx, sy, _h), (hx, hy) = KINDS[kind]["size"], hole_xy(kind, hole)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    return [(float(point[0]) + c * (y - hy) + s * (x - hx), float(point[1]) + s * (y - hy) - c * (x - hx)) for x, y in ((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2), (-sx / 2, sy / 2))]


def author(stage, path: str, bx) -> int:
    """Static boxes, drawn and solid (the same way as room/rests.py author; own colour and friction).  An earlier open on the same stage is replaced."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    for p in (ROOT, path):
        if not stage.GetPrimAtPath(p).IsValid():
            UsdGeom.Xform.Define(stage, Sdf.Path(p))
    mp = f"{ROOT}/polypropylene"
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


def install(inner, inv, locate, stage=None) -> dict:
    """locate(inner, place key) -> world location (room/port.py).  -> {place key: what was made}; {} for a task without a named place or without the setting."""
    want = PLACES.get(str((inv or {}).get("task") or "")) or {}
    STATE["racks"] = {}
    if not want or not on():
        return {}
    from . import rests as RST

    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    scene, out = inner.scene, {}
    for key, w in want.items():
        kind, hole = w["kind"], w["hole"]
        k = KINDS[kind]
        cid = next((c for c in ((inv or {}).get("items") or {}) if str(c).startswith(k["for"]) and "tray" not in str(c)), None)
        t = scene.target(dict(locate(inner, key)), cid) if cid else None
        if t is None or isinstance(t, (list, tuple)) or getattr(t, "rest_w", None) is None:
            out[key] = "no point of rest there"
            continue
        base = RST._raise(scene, t, cid, key, k["floor"])                    # the surface point under the well; the place's point of rest is now the well's floor
        yaw = math.radians(float(w["yaw_world_deg"])) if "yaw_world_deg" in w else float(getattr(t, "yaw_w", 0.0) or 0.0)
        yaw += math.radians(float(os.environ.get(ENV + "_TURN_DEG", "0") or 0.0))      # for the proof by hand only: the rack turned about its well (the room round the place is not known offline)
        bx = boxes(kind, base, yaw, hole)
        author(stage, f"{ROOT}/{key.replace(':', '_')}", bx)
        STATE["racks"][key] = {"kind": kind, "base": base, "yaw": yaw, "hole": tuple(hole), "floor_z": base[2] + k["floor"], "top_z": base[2] + k["size"][2], "boxes": bx}
        out[key] = {"kind": kind, "hole": list(hole), "hole_at": [round(c, 4) for c in base[:2]], "yaw_deg": round(math.degrees(yaw), 1), "floor_z": round(base[2] + k["floor"], 4),
                    "top_z": round(base[2] + k["size"][2], 4), "boxes": len(bx), "corners": [[round(v, 3) for v in c] for c in footprint(kind, base, yaw, hole)]}
    (inner.__dict__.get("_where_places_cache") or {}).clear()                # where()'s list of places per container: made anew from the raised targets
    return out


def facts(key: str):
    """One line for the step's facts about the rack at a place (None: none there): what it is, where its top and the well's floor are."""
    r = STATE["racks"].get(key)
    if r is None:
        return None
    k = KINDS[r["kind"]]
    return (f"The place {key} is a well of a vial rack fixed on the surface ({k['text']}; {k['size'][0] * 1e3:.0f} x {k['size'][1] * 1e3:.0f} mm, long side along yaw "
            f"{math.degrees(r['yaw']):.0f} deg): the well is {k['hole'] * 1e3:.1f} mm wide, its middle at [{r['base'][0]:.3f}, {r['base'][1]:.3f}], its floor at z {r['floor_z']:.3f}, "
            f"the rack's top at z {r['top_z']:.3f}; the next wells are {min(k['pitch']) * 1e3:.0f} mm away. The well keeps a vial standing; it does not keep it from turning.")
