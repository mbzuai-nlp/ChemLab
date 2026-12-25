"""A rack round the place of a 20 mL vial whose cap is turned.  Setting HOST2_VIAL_RACK20=1; absent or 0 = the lab as it was.

What was wrong: the 20 mL headspace vials (Agilent, 22.75 x 75 mm, 16 g empty; the reaction vial, the palladium on carbon, the alumina and mannitol
references are all this vial) stand loose on a pad when their cap is taken off and put on.  A hand that turns the 20 mm cap carries the vial round or
pushes it over: the records say 2 uncaps done of 116 on slim vessels that stood free against 88 of 229 on held ones, the only vessel tried both ways
(this vial) 1 of 19 free against 5 of 23 in the Radleys well.  A person stands such a vial in a rack, or holds it with the other hand.

What is added, for the places named in PLACES (task -> place key -> item, kind, hole; a task or place not named: nothing changes):
  fisher_acrylic_25   Fisherbrand acrylic rack for autosampler vials, cat. no. 24 21 1002 (24211002).  PUBLISHED (Thermo Fisher Scientific product page
                      https://www.thermofisher.cn/order/catalog/product/24211002, read 2026-12-23): 25 positions, inner diameter 24 mm, 160 x 160 x 30 mm
                      (L x W x H), acrylic, transparent, for 5, 10 and 20 mL headspace vials, "stable standing position".
                      ESTIMATED, not on the page: 5 x 5 holes laid out evenly (32 mm apart, the library's own rule for a rack without a published
                      pitch); one solid block with blind holes 25 mm deep (5 mm floor), as acrylic vial racks of this kind are made; mass 0.58 kg
                      (the block less its holes at 1.19 g/cm3); no feet (none are named).
                      A 22.75 mm vial has 0.6 mm of air a side (it can lean 2.9 deg at most); the rack's top is 25 mm over the vial's foot, the cap's
                      lower edge about 63 mm: 38 mm of glass and the whole cap stand out (the limit for this vial: a rack no higher than 44 mm
                      over the foot).  It is 5 mm wider than a 0.15 m pad on every side: with the vial in the middle hole it stands on its own pad and
                      nothing of the room has to move.
  mn_rack_36          MACHEREY-NAGEL vial rack REF 702503, the library's own rack for this vial (labware.mn_702503_vial_rack_23mm, Chemistry-Sim
                      scripts/labware/racks.py; in the build as overlay part cavities/item_racks_1122).  PUBLISHED
                      (https://www.mn-net.com/vial-racks-max.-diameter-23.1-mm-36-pos.-stackable-if-empty-702503, read again 2026-12-23): 36 positions,
                      323 x 91 x 30 mm, polypropylene, for headspace vials of 23.1 mm, "safe standing position of the vials on the lab bench",
                      5 racks weigh 1353 g with their packing (so one at most 0.27 kg).  The LIBRARY'S labelled assumptions, taken over unchanged
                      (parts() makes the library asset's own boxes, rua/tests/test_vial_rack20_1223.py compares them one by one): 3 rows of 12,
                      26.42 mm apart along and 28.33 mm across (laid out evenly inside the walls), square openings of 23.1 mm in a deck at 19 to 22 mm, 3 mm walls
                      26 mm high, 2 mm floor.
                      Left out: its six stacking pins (3 mm wide, 26 to 30 mm).  The vial has 0.17 mm of air a side; the deck's top is 20 mm and the wall's 24 mm over its foot.
                      It is 323 mm long: it stands only where the room has that much free bench (so far one place, found by an earlier check).
Two forms: HOST2_VIAL_RACK20=1 = the rack as the product is, ONE LOOSE BODY with its mass (acrylic 0.58 kg, polypropylene 0.27 kg),
held by nothing but its weight and its foot's friction on the bench (author_loose; made anew at every open, so each episode begins with it in its
place; pose_now() reads how far a hand has pushed it).  HOST2_VIAL_RACK20=2 = the rack fixed on the surface (static bodies, as the lab's own pads,
room/rests.py, room/vial_rack.py and room/syringe_stand.py): the form of the first hand tries.  In both the named hole's
middle is on the place's own point of rest.  The place's point of rest is raised by the rack's floor in the build's own target objects (room/rests.py's
code is used), so where(), the place judge, the helper's set-down, the facts and the reward measure against the hole's floor.  The used hole of the
acrylic rack is eight-sided about the published circle (the square of the hole's width with its corners cut, as room/syringe_stand.py does); its
other holes, which nothing stands in, are left square.  Marked as simplifications; drawn the same.
No tolerance, amount, verb list, text or judge changes.  The step's facts measure the hole and its neighbours with rays as before.

What the real rack gives, and what it does not (nothing more is made here):
  - it keeps the vial upright and in its place: yes, by the hole's wall;
  - it keeps the vial from TURNING with its cap: NO.  A round vial in a round hole is held by friction only (its foot on the hole's floor, its wall
    on the hole's wall when something presses it there).  Neither maker names a lock, a rib or a soft lining.  (A search extract for another maker's
    36-hole rack, Restek 22643, says "vials lock in rack for convenient one-handed cap removal"; both pages that carry it refused to be read, so
    nothing was built on it.)  A person presses down on the cap while turning, or holds the glass with the other hand.
  - it stays where it stands: the real acrylic block by its weight only (about 0.58 kg: it slides from a sideways push of about 2 N at a friction
    of 0.35), the polypropylene rack from about 1 N.  HERE THE RACK IS FIXED: that is more than the product gives, and the one thing in this file
    that is.  A loose body with that mass is the true form: value 1 since 21:05 (value 2 keeps the fixed one).
NOT there: nothing else may stand at a place that has a rack (PLACES names only places where the task's verb list puts nothing but this vial; the
open says so aloud when another thing stands inside a rack's foot).  Places the vial shares with a flask, beaker or bottle (campaign hood_pad:P1 and
bench_pad:P1, PLGA storage_pad:P6, Parr hood_pad:P1 and P2) and the 28 mm scintillation vial (sensitiser hood_pad:P1) have no rack: see the row.
Estimates, marked: friction 0.40 / 0.35 (acrylic; the low end of what general engineering tables give for acrylic on dry clean steel, 0.4 to 0.5
static, e.g. https://us.misumi-ec.com/blog/coefficient-of-friction/ read 12-23; no published value for acrylic on an epoxy resin bench top was found;
the simulator takes the mean of this and the bench's own material), 0.35 / 0.30 (polypropylene against glass, as room/vial_rack.py), colours.
"""
from __future__ import annotations

import math
import os

ENV = "HOST2_VIAL_RACK20"
ROOT = "/World/rua_vial_racks20"
VIAL = "labware.agilent_hs_vial_20ml"
VIAL_D, VIAL_H = 0.02275, 0.075                    # the library's vial (labware_index.json: radius 11.38 mm, height 75 mm without its cap)
KINDS = {
    # size (across, along, height), floor, hole width, pitch (across, along), holes (across, along), grid (z from, z to: the solid between the holes),
    # wall (thickness, height; None: the grid reaches the rack's sides), m; across = the rack's short side
    "fisher_acrylic_25": {"asset": None, "size": (0.160, 0.160, 0.030), "floor": 0.005, "hole": 0.024, "pitch": (0.032, 0.032), "n": (5, 5), "grid": (0.005, 0.030), "wall": None,
                          "round": True, "mass_kg": 0.58, "friction": (0.40, 0.35), "colour": (0.80, 0.86, 0.90), "top": 0.030,
                          "text": "Fisherbrand acrylic vial rack 24 21 1002, 5 x 5 holes", "source": "https://www.thermofisher.cn/order/catalog/product/24211002"},
    "mn_rack_36": {"asset": "labware.mn_702503_vial_rack_23mm", "size": (0.091, 0.323, 0.030), "floor": 0.002, "hole": 0.0231, "pitch": (0.085 / 3.0, 0.317 / 12.0), "n": (3, 12),
                   "grid": (0.019, 0.022), "wall": (0.003, 0.026), "round": False, "mass_kg": 0.27, "friction": (0.35, 0.30), "colour": (0.10, 0.30, 0.62), "top": 0.026,
                   "text": "MACHEREY-NAGEL vial rack 702503, 3 x 12 holes", "mid": (2, 6),
                   "hole_evidence": "lower bound: the maker's page (read 12-23) gives 23.1 mm as the largest vial (table: 23 mm) and no hole; the real hole is a little wider, "
                                    "by how much is not published; nothing widened.  Our 20 mL vial is 22.76 mm: 0.17 mm of air a side",
                   "source": "https://www.mn-net.com/vial-racks-max.-diameter-23.1-mm-36-pos.-stackable-if-empty-702503"},
}
A, MID = "fisher_acrylic_25", (3, 3)
# Where the square acrylic rack finds no room, the library's own narrow one is tried (91 mm deep along the bench front, 323 mm long): the ester's hood pad has 143 to 175 mm
# between the shut sash and the hotplate (second hold; "a person would shift the rack or use a smaller one"; no 4- or 6-hole block for 23 mm vials with
# published sizes was found, the two Reacti-Blocks read have holes of 25 and 28.5 mm, 46 and 70 mm deep).  A place's own "else" (a list, [] for none) overrides this.
ELSE = {"fisher_acrylic_25": ("mn_rack_36",)}

PLACES = {
    # only places where the task's verb list (an earlier version's lists) puts nothing but this vial.  hole (across, along); the acrylic
    # rack's middle hole stands on the pad's own middle.  uncap / recap = the verbs of an earlier version's lists that happen there
    # 12-25: the ester's hood_pad:P1 is NOT named any more.  The square rack has no room there (hotplate), the narrow one that was tried instead reaches over
    # hood_pad:P2 and walls the six 2 mL vials in to 8 mm under their top (first text of ester 184 in a room with the value on); and the step it was for
    # is done on the bare pad with both hands (ester 44)
    "l6_lab1_acetanilide_campaign": {"bench_pad:P3": {"item": "hs_vial_20ml_2", "kind": A, "hole": MID},                      # uncap 346
                                     "analysis_pad:P3": {"item": "hs_vial_20ml_2", "kind": A, "hole": MID}},                  # recap 380
    # the alumina reference: the library's own rack, at the place an earlier check found for it (12-23 18:52, offline on the room as built: nothing in the rack's
    # box, bench under its four corners, nearest other thing 33 mm): long side into the bench's depth (world +y), the vial in the end hole nearest
    # the robot, the rack behind it and to the side away from pad P2
    # the ACRYLIC rack here, and never the narrow one ("else": []): in the narrow one (0.17 mm of air, 3 mm of deck) the bottle leaned 18 deg with
    # its foot 12 mm up after a lost recap (slot 66); the acrylic one finds its own hole there, nothing in its foot (slot 45)
    "l6_lab3_calcination": {"characterization_pad:P1": {"item": "bet_ref_alumina", "kind": A, "hole": MID, "yaw_world_deg": 90.0, "else": []}},   # scrape 79, uncap 78, recap 80
    "l6_lab4_plga_np_size": {"bench_pad:P2": {"item": "hs_vial_20ml_1", "kind": A, "hole": MID},                              # uncap 5, recap 64
                             "prep_pad:P1": {"item": "hs_vial_20ml_1", "kind": A, "hole": MID}},                               # uncap 100, 208, 374, recap 104, 212
    # the mannitol's two analysis pads adjoin (150 mm from middle to middle, measured on the room as built): two 160 mm racks
    # on their pads' middles would stand 10 mm inside each other, so each vial takes the hole next to the middle on the OTHER pad's side ("apart": install()
    # finds which hole that is from the two places' own points) and the racks stand 54 mm apart, each 37 mm over its pad's outer edge
    "l6_lab5_spray_dried_mannitol": {"analysis_pad:P1": {"item": "mannitol_sd_ref", "kind": A, "hole": MID, "apart": "analysis_pad:P2"},   # uncap 96, recap 103
                                     "analysis_pad:P2": {"item": "hs_vial_20ml_1", "kind": A, "hole": MID, "apart": "analysis_pad:P1"},    # uncap 137, recap 144
                                     "ws_spray:P5": {"item": "hs_vial_20ml_1", "kind": A, "hole": MID}},                      # uncap 112, recap 120
}
STATE = {"racks": {}}                # place key -> {"item", "kind", "base", "yaw", "hole", "top_z", "floor_z", "boxes"}


# A room variant can name racks of its own (inventory field "vial_racks20": {place key: {"item", "kind", "hole"}}), for a vial whose pad other
# vessels use too: the variant's gold_changes give the vial another pad for the step its cap is turned at, and the rack stands there (the project,
# 12-23 20:58).  inventories/l6_lab4_plga_np_size.rack20.json (the vial's last set-down, storage_pad:P6 -> its own start pad P5);
# inventories/l6_lab1_acetanilide_campaign.hood_bench_rack20.json (the product vial's set-down for its filling, bench_pad:P1 -> bench_pad:P3, the
# pad of the reference vial, which has left it for good by then: "also" names the second vial of a hole).
def _value() -> tuple:
    """(form, tasks): HOST2_VIAL_RACK20 = 1 or 2, and (a mend is on only for the room that needs it) after an @ the tasks, comma
    separated, whose places in PLACES get their rack: "2@l6_lab3_calcination".  Without an @ every task of PLACES, as before."""
    form, _, tasks = (os.environ.get(ENV) or "0").strip().partition("@")
    return form.strip(), [t.strip() for t in tasks.split(",") if t.strip()]


def on() -> bool:
    return _value()[0] in ("1", "2")


def places(task) -> dict:
    """PLACES of a task, if the setting reaches it (see _value).  A room variant's own field vial_racks20 is not touched by the list of tasks."""
    only = _value()[1]
    return {} if only and str(task) not in only else dict(PLACES.get(str(task)) or {})


def loose() -> bool:
    """1 = the rack as the product is: ONE loose body with its mass, standing on the bench by its weight ("the rack must not be fixed
    to the bench if the real one is not").  2 = fixed on the bench (static boxes): the form of the first hand tries (20:24 to 20:46), kept for comparison."""
    return _value()[0] == "1"


def hole_xy(kind: str, hole) -> tuple:
    """the middle of hole (i across 1.., j along 1..) from the rack's middle, in the rack's frame (x across, y along)"""
    k = KINDS[kind]
    return ((int(hole[0]) - (k["n"][0] + 1) / 2.0) * k["pitch"][0], (int(hole[1]) - (k["n"][1] + 1) / 2.0) * k["pitch"][1])


def parts(kind: str, hole=None) -> list:
    """[(name, (x, y, z of the middle), (sx, sy, sz), turn about z in rad)] in the rack's frame, z from the surface: floor, walls, the solid between
    the holes; for a kind with round holes and a named `hole`, the four corner pieces that make that hole eight-sided."""
    k = KINDS[kind]
    (sx, sy, _h), fl, w, (nx, ny), (g0, g1), wall = k["size"], k["floor"], k["hole"], k["n"], k["grid"], k["wall"]
    t = wall[0] if wall else 0.0
    ix, iy = sx - 2.0 * t, sy - 2.0 * t                                      # what lies inside the walls
    out = [("floor", (0.0, 0.0, fl / 2.0), (ix, iy, fl), 0.0)]
    if wall:
        out += [("wall_x0", (-(sx - t) / 2.0, 0.0, wall[1] / 2.0), (t, sy, wall[1]), 0.0), ("wall_x1", ((sx - t) / 2.0, 0.0, wall[1] / 2.0), (t, sy, wall[1]), 0.0),
                ("wall_y0", (0.0, -(sy - t) / 2.0, wall[1] / 2.0), (ix, t, wall[1]), 0.0), ("wall_y1", (0.0, (sy - t) / 2.0, wall[1] / 2.0), (ix, t, wall[1]), 0.0)]
    for name, n, size, axis in (("bar_x", nx, ix, 0), ("bar_y", ny, iy, 1)):
        p = k["pitch"][axis]
        edges = [-size / 2.0] + [v for i in range(n) for v in ((i - (n - 1) / 2.0) * p - w / 2.0, (i - (n - 1) / 2.0) * p + w / 2.0)] + [size / 2.0]
        for i in range(0, len(edges), 2):                                   # the solid between two holes, and the two rims
            a, b = edges[i], edges[i + 1]
            c, s = [0.0, 0.0, (g0 + g1) / 2.0], [ix, iy, g1 - g0]
            c[axis], s[axis] = (a + b) / 2.0, b - a
            out.append((f"{name}{i // 2}", tuple(c), tuple(s), 0.0))
    if k["round"] and hole is not None:
        hx, hy = hole_xy(kind, hole)
        r, d = w / 2.0, (math.sqrt(2.0) - 1.0) * w / 2.0                      # the corner piece: from the circle out to the square's corner
        for i in range(4):
            a = math.pi / 4.0 + i * math.pi / 2.0
            out.append((f"corner{i}", (hx + (r + d / 2.0) * math.cos(a), hy + (r + d / 2.0) * math.sin(a), (g0 + g1) / 2.0), (d, 2.0 * d, g1 - g0), a))
    return out


def boxes(kind: str, point, yaw: float, hole) -> list:
    """[(name, centre, size, yaw)] in the room: the rack standing on the surface under `point` (x, y, z of the surface), its hole `hole` over the
    point, its long side (the rack's y) at `yaw`"""
    hx, hy = hole_xy(kind, hole)
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    out = []
    for name, (x, y, z), (sx, sy, sz), turn in parts(kind, hole):
        X = float(point[0]) + c * (y - hy) - s * (-(x - hx))                  # the rack's y along yaw, its x to the right of it
        Y = float(point[1]) + s * (y - hy) + c * (-(x - hx))
        out.append((name, (X, Y, float(point[2]) + z), (sy, sx, sz), float(yaw) + turn))
    return out


DEPEN_M_S = 0.5                              # two bodies found inside each other are pushed apart no faster than this (the loose rack; the simulator's default has no limit)


def local(kind: str, hole) -> list:
    """[(name, centre, size, turn)] in the frame of the loose body: its origin on the surface under the hole `hole`, its x along the rack's long side
    (the rack's y), z up.  boxes() is this list turned by the yaw and moved to the point."""
    hx, hy = hole_xy(kind, hole)
    return [(name, (y - hy, -(x - hx), z), (sy, sx, sz), turn) for name, (x, y, z), (sx, sy, sz), turn in parts(kind, hole)]


def foot(kind: str, point, yaw: float, hole) -> list:
    """the four corners of the rack's foot in the room"""
    hx, hy = hole_xy(kind, hole)
    (sx, sy, _h), c, s = KINDS[kind]["size"], math.cos(float(yaw)), math.sin(float(yaw))
    return [(float(point[0]) + c * (y - hy) - s * (-(x - hx)), float(point[1]) + s * (y - hy) + c * (-(x - hx))) for x in (-sx / 2.0, sx / 2.0) for y in (-sy / 2.0, sy / 2.0)]


def inside(kind: str, point, yaw: float, hole, xy, margin: float = 0.0) -> bool:
    """is the room point xy over the rack's foot (grown by margin)?"""
    hx, hy = hole_xy(kind, hole)
    (sx, sy, _h), c, s = KINDS[kind]["size"], math.cos(float(yaw)), math.sin(float(yaw))
    dx, dy = float(xy[0]) - float(point[0]), float(xy[1]) - float(point[1])
    y, x = c * dx + s * dy + hy, -(-s * dx + c * dy) + hx                     # back into the rack's frame
    return abs(x) <= sx / 2.0 + margin and abs(y) <= sy / 2.0 + margin


def author(stage, path: str, bx, kind: str) -> int:
    """Static boxes, drawn and solid (the same way as room/rests.py author; the kind's own colour and friction).  An earlier open on the same stage is replaced."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    k = KINDS[kind]
    for p in (ROOT, path):
        if not stage.GetPrimAtPath(p).IsValid():
            UsdGeom.Xform.Define(stage, Sdf.Path(p))
    mp = f"{ROOT}/mat_{kind}"
    if not stage.GetPrimAtPath(mp).IsValid():
        m = UsdShade.Material.Define(stage, mp)
        pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        pm.CreateStaticFrictionAttr(k["friction"][0])
        pm.CreateDynamicFrictionAttr(k["friction"][1])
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
        b.CreateDisplayColorAttr([Gf.Vec3f(*k["colour"])])
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    return len(bx)


def author_loose(stage, path: str, kind: str, point, yaw: float, hole) -> int:
    """The rack as ONE loose body (HOST2_VIAL_RACK20=1): a rigid body with the kind's mass at `path`, its origin on the surface point under the used hole,
    its boxes as its colliders (local()), the kind's colour and friction.  Nothing holds it but its weight and the friction of its foot on the bench.
    An earlier open on the same stage is replaced, so every open begins with the rack where it belongs."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    k = KINDS[kind]
    if not stage.GetPrimAtPath(ROOT).IsValid():
        UsdGeom.Xform.Define(stage, Sdf.Path(ROOT))
    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)
    root = UsdGeom.Xform.Define(stage, Sdf.Path(path))
    root.AddTranslateOp().Set(Gf.Vec3d(float(point[0]), float(point[1]), float(point[2])))
    root.AddRotateZOp().Set(math.degrees(float(yaw)))
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(k["mass_kg"]))
    try:                                                                      # second hold, 21:37: made over a vial that lay in its place, the rack left at 70 m/s (13 m, then 174 m away)
        from pxr import PhysxSchema

        PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim()).CreateMaxDepenetrationVelocityAttr(DEPEN_M_S)
    except ImportError:                                                       # a plain USD without the simulator's schema (tests): the same attribute by name
        root.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
        root.GetPrim().CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(DEPEN_M_S)
    mp = f"{ROOT}/mat_{kind}"
    if not stage.GetPrimAtPath(mp).IsValid():
        m = UsdShade.Material.Define(stage, mp)
        pm = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        pm.CreateStaticFrictionAttr(k["friction"][0])
        pm.CreateDynamicFrictionAttr(k["friction"][1])
        pm.CreateRestitutionAttr(0.0)
    mat = UsdShade.Material(stage.GetPrimAtPath(mp))
    n = 0
    for name, c, s, turn in local(kind, hole):
        b = UsdGeom.Cube.Define(stage, f"{path}/{name}")
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddRotateZOp().Set(math.degrees(turn))
        b.AddScaleOp().Set(Gf.Vec3f(*s))
        b.CreateDisplayColorAttr([Gf.Vec3f(*k["colour"])])
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        n += 1
    return n


def pose_now(key: str):
    """where the loose rack of a place is now, read from the physics: {"moved_mm": its origin's way on the bench since the open, "z_mm", "turned_deg", "tilt_deg"};
    None: no loose rack there, or the physics does not say."""
    r = (STATE.get("racks") or {}).get(key)
    if r is None or not r.get("loose"):
        return None
    try:
        import omni.physx

        t = omni.physx.get_physx_interface().get_rigidbody_transformation(r["path"])
        if not t or not t.get("ret_val", True):
            return None
        p, q = t["position"], t["rotation"]                                   # rotation as x, y, z, w
        x, y, z, w = (float(c) for c in q)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))
        d = (yaw - r["yaw"] + math.pi) % (2.0 * math.pi) - math.pi
        return {"moved_mm": round(1e3 * math.hypot(float(p[0]) - r["base"][0], float(p[1]) - r["base"][1]), 1), "z_mm": round(1e3 * (float(p[2]) - r["base"][2]), 1),
                "turned_deg": round(math.degrees(d), 1), "tilt_deg": round(tilt, 1), "at": [round(float(c), 4) for c in p]}
    except Exception as exc:  # noqa: BLE001 - said, not hidden
        return {"error": f"{type(exc).__name__}: {exc}"[:160]}


def in_foot(kind: str, base, yaw: float, hole, skip=()):
    """What the physics has inside the rack's box (from 4 mm over the surface to the rack's top) when the vial's hole is `hole`: the colliders' names,
    those of `skip` (the vial itself, its cap) left out.  None: the physics cannot be asked here (no simulator).  12-23 21:27, second hold: the
    ester's hood pad has the IKA hotplate's housing 17 mm inside the foot of a rack whose middle hole is on the pad's point; the loose rack was
    pushed out by it at once, the fixed one of the first hold stood inside it (two static bodies do not push each other)."""
    try:
        import carb
        from omni.physx import get_physx_scene_query_interface as SQ
    except Exception:  # noqa: BLE001 - not in a simulator
        return None
    k, f, lo = KINDS[kind], foot(kind, base, yaw, hole), 0.004
    c = (sum(q[0] for q in f) / 4.0, sum(q[1] for q in f) / 4.0, float(base[2]) + lo + (k["top"] - lo) / 2.0)
    got = []

    def rep(hit):
        n = f"{hit.rigid_body} | {hit.collision}"
        if not any(x and x in n for x in skip):
            got.append(n[-80:])
        return True

    SQ().overlap_box(carb.Float3(k["size"][1] / 2.0, k["size"][0] / 2.0, (k["top"] - lo) / 2.0), carb.Float3(*c),
                     carb.Float4(0.0, 0.0, math.sin(float(yaw) / 2.0), math.cos(float(yaw) / 2.0)), rep, False)
    return sorted(set(got))


def free_hole(kind: str, base, yaw: float, hole, skip=()) -> tuple:
    """(the hole to use, what stands in the foot with the wanted hole): the wanted hole when its foot is free or the physics cannot be asked, else the
    nearest hole whose foot is free (the vial stays on the place's point, the rack lies further from what is in the way); (None, names): no hole is."""
    first = in_foot(kind, base, yaw, hole, skip)
    if not first:
        return tuple(hole), first
    n = KINDS[kind]["n"]
    for _d, i, j in sorted((abs(i - hole[0]) + abs(j - hole[1]), i, j) for i in range(1, n[0] + 1) for j in range(1, n[1] + 1) if (i, j) != tuple(hole)):
        if not in_foot(kind, base, yaw, (i, j), skip):
            return (i, j), first
    return None, first


def _same(scene, t, key) -> list:
    """every target object the build keeps for the place `key` beside t (room/rests.py _raise's list): t itself first"""
    objs = [t]
    for c in list((getattr(scene, "start_targets", None) or {}).values()) + list((getattr(scene, "_target_cache", None) or {}).values()):
        for x in c if isinstance(c, (list, tuple)) else (c,):
            if x is not None and getattr(x, "key", None) == key and getattr(x, "rest_w", None) is not None and not any(x is o for o in objs):
                objs.append(x)
    return objs


def clear(stage) -> int:
    """every rack an earlier open left on the stage, removed (the materials stay) -> how many.  Each open makes its own racks anew: a loose rack begins
    every episode in its place, and a task without racks does not inherit those of the lab's other task."""
    try:
        root = stage.GetPrimAtPath(ROOT)
        kids = [c for c in root.GetChildren() if not c.GetName().startswith("mat_")] if root and root.IsValid() else []
    except AttributeError:                                                    # not a stage (a test's stand-in)
        return 0
    for c in kids:
        stage.RemovePrim(c.GetPath())
    return len(kids)


def heading(inner, t) -> tuple:
    """(the rack's yaw, from what): its sides along the robot's line at the place's station (the station's facing; room/syringe_stand.py's rule, copied so
    that this file stands alone); a place without a station of the room: the target's own heading."""
    try:
        from .. import scene as SC

        st = (SC.stations(inner) or {}).get(str(getattr(t, "station", "") or ""))
        if st is not None and st.get("facing_yaw") is not None:
            return float(st["facing_yaw"]) - math.pi / 2.0, f"station {t.station}"
    except Exception:  # noqa: BLE001 - no station table here: the target's heading
        pass
    return float(getattr(t, "yaw_w", 0.0) or 0.0), "the place's own heading"


def hole_apart(kind: str, hole, yaw: float, here, other) -> tuple:
    """the hole next to `hole` on the side of the room point `other`, seen from the place's point `here`: with the vial in it the rack lies one pitch
    further from `other` (along the rack's side that points there most)"""
    c, s = math.cos(float(yaw)), math.sin(float(yaw))
    dx, dy = float(other[0]) - float(here[0]), float(other[1]) - float(here[1])
    y, x = c * dx + s * dy, -(-s * dx + c * dy)                               # the way to the other place in the rack's frame (x across, y along)
    i, j = int(hole[0]), int(hole[1])
    if abs(x) >= abs(y):
        i += 1 if x > 0 else -1
    else:
        j += 1 if y > 0 else -1
    n = KINDS[kind]["n"]
    return (min(max(i, 1), n[0]), min(max(j, 1), n[1]))


def install(inner, inv, locate, stage=None) -> dict:
    """locate(inner, place key) -> world location (room/port.py).  -> {place key: what was made}; {} for a task without a named place or without the setting."""
    want = {**places((inv or {}).get("task") or ""), **((inv or {}).get("vial_racks20") or {})}   # + the racks a room variant names itself
    STATE["racks"] = {}
    if not on():
        return {}
    if stage is None:
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
    gone = clear(stage)                                                       # the racks of the open before (another task of the same lab, or this one's, pushed about)
    gen = STATE["gen"] = int(STATE.get("gen") or 0) + 1
    if not want:
        return {"removed": gone} if gone else {}
    from . import rests as RST

    scene, out, items = inner.scene, {}, (inv or {}).get("items") or {}
    for key, w in want.items():
        kind, hole, cid = w["kind"], tuple(w["hole"]), w["item"]
        if (items.get(cid) or {}).get("type") != VIAL:
            out[key] = f"{cid} is not a 20 mL headspace vial of this task"
            continue
        t = scene.target(dict(locate(inner, key)), cid)
        if t is None or isinstance(t, (list, tuple)) or getattr(t, "rest_w", None) is None:
            out[key] = "no point of rest there"
            continue
        if getattr(t, "_rua_rest", False) and not getattr(t, "_rua_rack20", False):   # raised by another module (room/vial_rack.py names the calcination place too): its thing stands there
            out[key] = "already raised"
            continue
        yaw, by = (math.radians(float(w["yaw_world_deg"])), "named") if "yaw_world_deg" in w else heading(inner, t)
        if w.get("apart") in want:                                           # two racks whose pads adjoin: each vial one hole toward the other
            o = scene.target(dict(locate(inner, w["apart"])), want[w["apart"]]["item"])
            if o is not None and not isinstance(o, (list, tuple)) and getattr(o, "rest_w", None) is not None:
                hole = hole_apart(kind, hole, yaw, t.rest_w, o.rest_w)
        was = getattr(t, "_rua_rack20", None)                                 # the floor an earlier open of ours raised this place by (None: it is as the room made it)
        surf = tuple(float(c) for c in t.rest_w)                              # the surface point under the hole
        surf = (surf[0], surf[1], surf[2] - float(was)) if was is not None else surf
        mine = [str(scene.containers.get(c, c)) for c in [cid, *(w.get("also") or [])]]
        tried, hole2, inway, first = [], None, None, (kind, list(hole))
        for kd in [kind, *(w.get("else") if "else" in w else ELSE.get(kind, ()))]:    # the room's own things decide which rack and which hole: asked of the physics
            h0 = hole if kd == kind else tuple(KINDS[kd].get("mid") or MID)
            hole2, inway = free_hole(kd, surf, yaw, h0, mine)
            tried.append((kd, list(h0), inway))
            if hole2 is not None:
                kind, hole = kd, h0
                break
        ts = [t] + [x for c2 in w.get("also") or [] if (items.get(c2) or {}).get("type") == VIAL for x in [scene.target(dict(locate(inner, key)), c2)]
                    if x is not None and not isinstance(x, (list, tuple)) and getattr(x, "rest_w", None) is not None]
        if hole2 is None:                                                     # no rack: the place as the room made it (an earlier open's raise taken back)
            for x in ts:
                for y in _same(scene, x, key):
                    if getattr(y, "_rua_rack20", None) is not None:
                        y.rest_w, y._rua_rest, y._rua_rack20 = (float(y.rest_w[0]), float(y.rest_w[1]), float(y.rest_w[2]) - float(y._rua_rack20)), False, None
            out[key] = {"no_rack": "no hole leaves a rack's foot free of the room's things; the place stays as it is",
                        "tried": [{"kind": a, "in_the_foot": (c or [])[:6]} for a, _b, c in tried]}
            continue
        k = KINDS[kind]
        moved_from, hole = (list(hole), hole2) if tuple(hole2) != tuple(hole) else (None, hole)
        base, also = surf, []
        for n, x in enumerate(ts):                                            # the place's point of rest is the hole's floor, for every vial that is set down there
            for y in _same(scene, x, key):
                if getattr(y, "_rua_rest", False) and getattr(y, "_rua_rack20", None) is None:
                    continue                                                  # another module's
                z0 = float(y.rest_w[2]) - float(getattr(y, "_rua_rack20", None) or 0.0)
                y.rest_w, y._rua_rest, y._rua_rack20 = (float(y.rest_w[0]), float(y.rest_w[1]), z0 + k["floor"]), True, k["floor"]
            if n:
                also.append([c2 for c2 in w.get("also") or [] if (items.get(c2) or {}).get("type") == VIAL][n - 1])
        bx = boxes(kind, base, yaw, hole)
        path = f"{ROOT}/{key.replace(':', '_')}_{gen}"                       # a path of its own at every open: a prim removed and made again at the SAME path in one
        #                                                                       frame is not in the physics afterwards (second hold, 21:27: "could not locate any objects")
        if loose():
            author_loose(stage, path, kind, base, yaw, hole)
        else:
            author(stage, path, bx, kind)
        STATE["racks"][key] = {"item": cid, "kind": kind, "base": base, "yaw": yaw, "hole": tuple(hole), "floor_z": base[2] + k["floor"], "top_z": base[2] + k["top"], "boxes": bx,
                               "loose": loose(), "path": path, "also": also}
        out[key] = {"item": cid, "kind": kind, "hole": list(hole), "hole_at": [round(c, 4) for c in base[:2]], "yaw_deg": round(math.degrees(yaw), 1), "by": by,
                    "floor_z": round(base[2] + k["floor"], 4), "top_z": round(base[2] + k["top"], 4), "boxes": len(bx),
                    "form": f"loose body, {k['mass_kg']} kg, friction {k['friction'][0]} / {k['friction'][1]}" if loose() else "fixed on the surface"}
        if also:
            out[key]["also"] = also
        if moved_from:
            out[key].update(hole_wanted=moved_from, in_the_foot_there=inway[:4])
        if kind != first[0]:
            out[key].update(kind_wanted=first[0], in_its_foot=(tried[0][2] or [])[:4])
        if inway is None:
            out[key]["foot"] = "not asked of the physics"
        obj = scene.containers.get(cid, cid)
        try:                                                                  # the vial stands there at the open (no list does that today): into the hole, as it stands
            p, q = inner.pose(obj)
            if abs(float(p[0]) - base[0]) < 0.01 and abs(float(p[1]) - base[1]) < 0.01 and float(p[2]) < base[2] + k["floor"] - 0.001:
                from . import standing as STD

                out[key]["start"] = RST._lift(inner, obj, base[2] + k["floor"] + (float(p[2]) - base[2]))
                STD.expect(obj, f"vial rack {key}", [(f"{path}/{n}", c) for n, c, _s, _y in bx[:1]],
                           at=((float(p[0]), float(p[1]), float(p[2]) + k["floor"]), tuple(float(c) for c in q)))
        except Exception as exc:  # noqa: BLE001 - said, not hidden
            out[key]["start"] = f"{type(exc).__name__}: {exc}"[:160]
    made = STATE["racks"]
    for key, r in made.items():                                               # said aloud: a thing of the lab inside a rack's foot, a foot that meets another rack's
        bad = [o for o, q in made.items() if o != key and any(inside(r["kind"], r["base"], r["yaw"], r["hole"], c) for c in foot(q["kind"], q["base"], q["yaw"], q["hole"]))]
        for cid, obj in (getattr(scene, "containers", None) or {}).items():
            if cid == r["item"] or cid in (r.get("also") or ()):
                continue
            try:
                pc, _q = inner.pose(obj)
            except Exception:  # noqa: BLE001 - not a body of this scene
                continue
            if inside(r["kind"], r["base"], r["yaw"], r["hole"], pc, 0.005) and r["base"][2] - 0.02 < float(pc[2]) < r["top_z"] + 0.02:
                bad.append(cid)
        if bad:
            out[key]["IN_THE_WAY"] = sorted(bad)
    (inner.__dict__.get("_where_places_cache") or {}).clear()                # where()'s list of places per container: made anew from the raised targets
    return out


def facts(key: str):
    """One line for the step's facts about the rack at a place (None: none there): what it is, where its top and the hole's floor are.  Sizes and
    heights only; no advice.  Not called from rua/skills/_facts.py (the facts of a place name the raised point of rest and measure the hole with rays)."""
    r = STATE["racks"].get(key)
    if r is None:
        return None
    k = KINDS[r["kind"]]
    return (f"The place {key} is a hole of a rack {'that stands loose on the surface' if r.get('loose') else 'fixed on the surface'} ({k['text']}; {k['size'][0] * 1e3:.0f} x {k['size'][1] * 1e3:.0f} mm, long side along yaw "
            f"{math.degrees(r['yaw']):.0f} deg): the hole is {k['hole'] * 1e3:.1f} mm wide, its middle at [{r['base'][0]:.3f}, {r['base'][1]:.3f}], its floor at z {r['floor_z']:.3f}, "
            f"the rack's top round it at z {r['top_z']:.3f}; the next holes are {min(k['pitch']) * 1e3:.0f} mm away. Nothing but its wall and floor holds the vial: "
            f"it can turn in the hole.")
