"""An automatic liquid sampler on the GC 8890, as the lab is built (agent gc_sampler).  Setting HOST2_GC_SAMPLER=1; default 0 = the lab as it was.

What was wrong.  The lab's GC (agilent_gc8890b) has no sampler.  The text world's twin has a "sampling lid" (lid.set_angle; it refuses to take, give back or load a vial
below 60 deg) and a place `agilent_gc8890b:vial`.  The build bound the lid to the only hinged part the asset has, the COLUMN OVEN DOOR, and stood the vial on a flat pad
on the bench beside the GC.  So the hand opened and shut the oven door round every injection (24 door verbs in the ester task, 8 in the Parr task).  On the real
instrument the oven stays shut while it runs and the vial goes into the sampler: "Load the sample vial into the assigned location in the ALS tray or turret"
(Agilent 8890 / 8850 GC operation manual, "To run a method to process a single ALS sample", step 2; Chemistry-Sim/references/manuals/agilent_gc8890b).

What it is now.  An Agilent 7693A injector (G4513A) with its standalone 16-sample turret on the GC's front inlet (the 8890's standard sampler; the same manual names the
7693A and the 7650A).  The turret sits at the foot of the injector tower right over the inlet, open from above, no lid.  Fixed to the GC's body (the real turret is
turned by its motor only, the tower is screwed to its mounting post):

  post     the mounting post beside the inlet
  turret   a disc with the standalone turret's 19 positions (Agilent 7693A Installation, Operation and Maintenance, G4513-90010, Table 12 and Figure 53: sample
           vials 1 to 16, then the 4 mL bottles W waste, B solvent B, A solvent A; seen from above and going clockwise from the injector opening: 1 .. 16, W, B, A) and the open sector at
           the rear where the needle goes down to the inlet (the manual's "turret injector opening").  A pocket is 12.4 mm clear for the 11.6 mm vial (0.4 mm all
           round) and 13 mm deep: the vial stands 17.5 mm out of it.  The depth is not written in the manual; it follows its Figure 46 (sample vial label
           dimensions): the lowest 13.4 mm of a vial must carry "no label or tape", the label (up to 12.56 mm wide) ends 26.6 mm above the bottom: the bare
           foot is what stands in a pocket, and what is taken hold of, by the tray's gripper and by fingers, is above the label: shoulder, neck and cap
           (Figure 44: vial 32 +- 0.5 mm, 33.5 +- 1.5 with its cap).  Tried in the simulator before the source was found: 16 mm (place OK, the hand's
           finger ends reach 14 mm below its grip point and got the top millimetre only), 10 mm (place and pick OK in labs 1 and 5).
  tower    the injector's housing (syringe carriage) over the rear half of the turret, and the turret's hub under it

Sizes.  From Agilent: injector 3.9 kg, its top 95 cm over the bench on an 8890 (7693A site preparation checklist G4513-90052 / specification 5990-3526EN, as the search
result quotes them; the tables themselves were not readable from here), the 8890 0.50 m high: the tower ends 0.45 m over the GC's top cover.  Vial: the lab's own
labware.agilent_vial_2ml_screw (Agilent 5182-0715).  Everything else is a stated engineering estimate from photographs of the 7693A (tower 95 x 165 mm, turret 133 mm
across, pocket circle 110 mm, the angles of the positions, the bottles 15 x 45 mm): marked "estimate" below; a record of the project asks the library for the measured part.
The needle axis lies on the pocket circle, over the asset's inlet (-0.075, -0.162): the turret's axis is 55 mm in front of it.  The asset's inlet is 93 mm behind the
GC's front, so the turret stands 28 mm out over the front edge, above the oven door (door top 0.36 m, turret underside 0.405 m).

Three places change alike: the collision boxes (Cube prims beside the asset's own, on the GC's base link), what is drawn (the same boxes as meshes: the cameras see what
the hand meets) and the parsed description (gestures._urdf: facts, planner, reward).  Boxes only, turned about z, as the asset library builds its own rings.

The seat.  One slot row `vial` (kind hole) at the pocket right of the front spoke goes into the build's slot table of this process (nothing on disk), and the build's
rule "the GC's vial stands on a pad beside it" (scene_more.SLOT_MORE) is replaced by "the slot of that name": place / pick of `agilent_gc8890b:vial` aim at the pocket
with the build's own slot mechanism (SlotAttach, its tolerance, its judge).

The lid.  The text world is not changed here (its twin is the library's): its lid state stays, as a text state.  With the setting on it is no part of the room: no hand
verb (labtask/expand.py asks text_only()), and the build's joint mirror loses the row lid.angle_rad -> oven_door_joint (mirror_cfg()), so the oven door stays shut and is
still a real door a hand can open.  What the library has to change so that the text command goes too: a record of the project.

Not changed: masses (the GC stands fixed), the GC's own boxes, joints, chemistry, amounts, run times, grading.  Lengths in m, the GC asset's frame (front -y)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_GC_SAMPLER"
GC, ASSET, LINK = "agilent_gc8890b", "instrument.agilent_gc8890b", "als_7693a"
LID_CAP, LID_JOINT = "lid.set_angle", "oven_door_joint"

INLET = (-0.075, -0.162)             # asset: inlet_body / septum_cap joint origin
COVER_TOP = 0.3785                   # asset: top cover boxes end here
R_C = 0.055                          # estimate: pocket circle (16 pockets of 15.5 deg + 4 bottle positions of 19 deg + 36 deg open sector = 360)
AXIS = (INLET[0], INLET[1] - R_C)    # the needle axis lies on the pocket circle
Z_UNDER, Z_FLOOR, Z_TOP = 0.405, 0.422, 0.435        # estimate: turret underside (18 mm over the septum nut, top 0.387) and top; pocket 13 mm deep (G4513-90010 Figure 46: the bare 13.4 mm foot)
R_OUT, R_CORE = 0.0665, 0.0460       # turret's outer radius and its solid core (estimates); a pocket's inner wall stands at R_C - POCKET / 2
POCKET = 0.0124                      # clear width of a pocket: the 11.6 mm vial + 0.4 mm all round (estimate; Agilent gives the vial 11.6 +- 0.2 mm)
W_SAMPLE, W_BOTTLE, N_RIGHT, N_LEFT = 15.5, 19.0, 9, 7    # deg per position (estimate); sample pockets right and left of the front spoke
BOTTLE_R, BOTTLE_H = 0.0075, 0.045   # 4 mL solvent / waste bottle, 15 x 45 mm
TOWER = ((-0.1225, -0.215, 0.475), (-0.0275, -0.050, 0.830))       # lo, hi: 95 x 165 mm (estimate), its top 0.45 m over the cover (Agilent: 95 cm over the bench)
HUB = ((AXIS[0] - 0.018, AXIS[1] - 0.018, Z_TOP), (AXIS[0] + 0.018, AXIS[1] + 0.018, 0.475))
POST = ((-0.113, -0.128, COVER_TOP), (-0.097, -0.112, 0.475))      # estimate: 16 mm post behind the inlet, under the tower
SEAT_DEG = 0.5 * W_SAMPLE            # the task's pocket: the first one right (+x) of the front spoke (Agilent's position 9)
LOOKS = {"turret": ("Graphite_control_fascia", (0.16, 0.17, 0.18)), "bottles": (None, (0.62, 0.42, 0.16)), "tower": ("Warm_light_gray_enamel", (0.80, 0.79, 0.76)),
         "post": ("Brushed_stainless_steel", (0.70, 0.71, 0.72))}
DONE: dict = {}                      # prim path of the asset -> what was written


def on(value=None) -> bool:
    """The setting: this process's HOST2_GC_SAMPLER, or the value a simulator told its driver (/rua/health gc_sampler)."""
    return str(os.environ.get(ENV, "0") if value is None else value) == "1"


def text_only(iid, cap, value=None) -> bool:
    """With the sampler the twin's lid is no part of the room: its call is no hand verb."""
    return on(value) and (str(iid), str(cap)) == (GC, LID_CAP)


TEXT_SIDE = ("with the 7693A sampler on the GC (HOST2_GC_SAMPLER) the vial goes into the turret, which has no lid; the twin's lid state is the text world's own and moves "
             "no part of the room (the column oven door stays shut)")


# ---------------------------------------------------------------- geometry
def _at(deg, r):
    """A point of the turret at `deg` from the front (-y), towards +x, r from its axis."""
    a = math.radians(deg)
    return AXIS[0] + r * math.sin(a), AXIS[1] - r * math.cos(a)


def _yaw(deg):
    """The turn about z that lays a box's x axis along the radius at `deg`."""
    return math.radians(deg - 90.0)


def positions() -> list:
    """[(name, centre deg from the front spoke, + = right, width deg)]: Agilent's 19 positions as they follow round the turret (G4513-90010 Figure 53, Table 12; seen from
    above, clockwise from the injector opening at the rear): 1 .. 9 down the right side to the front spoke, 10 .. 16 up the left side, then the bottles W, B, A.
    The rest of the round (55 deg at the rear, over the inlet) is open: the manual's photograph shows the opening as a narrow cut; ours is an estimate."""
    out = [(str(N_RIGHT - k), W_SAMPLE * (k + 0.5), W_SAMPLE) for k in range(N_RIGHT)]
    out += [(str(N_RIGHT + 1 + k), -W_SAMPLE * (k + 0.5), W_SAMPLE) for k in range(N_LEFT)]
    end = W_SAMPLE * N_LEFT
    out += [(n, -(end + W_BOTTLE * (k + 0.5)), W_BOTTLE) for k, n in enumerate(("W", "B", "A"))]
    return out


def boxes() -> list:
    """[(group, (x, y, z) middle, yaw rad, (sx, sy, sz))] of the whole sampler."""
    out = []

    def box(group, lo, hi):
        out.append((group, tuple(0.5 * (a + b) for a, b in zip(lo, hi)), 0.0, tuple(b - a for a, b in zip(lo, hi))))

    def disc(group, r, z0, z1, n=8):                 # n long boxes through the axis: a round of radius 0.981 r .. r
        w = math.pi / (2 * n)
        for k in range(n):
            out.append((group, (AXIS[0], AXIS[1], 0.5 * (z0 + z1)), k * math.pi / n, (2 * r * math.cos(w), 2 * r * math.sin(w), z1 - z0)))

    disc("turret", R_OUT, Z_UNDER, Z_FLOOR)                              # the floor under the pockets
    disc("turret", R_CORE, Z_FLOOR, Z_TOP)                               # the core inside the pocket circle
    in1 = R_C - 0.5 * POCKET
    pos = positions()
    edges = sorted({round(a + s * 0.5 * w, 6) for _n, a, w in pos for s in (-1, 1)})
    t = 2.0 * R_C * math.sin(math.radians(0.5 * W_SAMPLE)) - POCKET       # a spoke: what is left between two pockets on the pocket circle
    r0 = R_CORE - 0.003
    for a in edges:                                                      # 20 spokes
        x, y = _at(a, 0.5 * (r0 + R_OUT))
        out.append(("turret", (x, y, 0.5 * (Z_FLOOR + Z_TOP)), _yaw(a), (R_OUT - r0, t, Z_TOP - Z_FLOOR)))
    rim0 = R_C + 0.5 * POCKET
    for name, a, w in pos:                                               # the outer and the inner wall of every position
        x, y = _at(a, 0.5 * (rim0 + R_OUT))
        out.append(("turret", (x, y, 0.5 * (Z_FLOOR + Z_TOP)), _yaw(a), (R_OUT - rim0, 2.0 * R_OUT * math.tan(math.radians(0.5 * w)), Z_TOP - Z_FLOOR)))
        x, y = _at(a, 0.5 * (r0 + in1))
        out.append(("turret", (x, y, 0.5 * (Z_FLOOR + Z_TOP)), _yaw(a), (in1 - r0, 2.0 * in1 * math.tan(math.radians(0.5 * w)), Z_TOP - Z_FLOOR)))
        if not name.isdigit():                                           # a bottle stands in it: two squares, an eight-cornered round of its radius
            x, y = _at(a, R_C)
            s = BOTTLE_R * math.sqrt(2.0)
            for q in (0.0, 0.25 * math.pi):
                out.append(("bottles", (x, y, Z_FLOOR + 0.5 * BOTTLE_H), q, (s, s, BOTTLE_H)))
    box("tower", *HUB)
    box("tower", *TOWER)
    box("post", *POST)
    return out


def seat() -> tuple:
    """The middle of the task's pocket floor."""
    x, y = _at(SEAT_DEG, R_C)
    return round(x, 6), round(y, 6), Z_FLOOR


def slot_row() -> dict:
    """The seat as a row of the build's slot table (the form of its own vial holes, e.g. sciex_pa800 BI_F1)."""
    p = list(seat())
    return {"name": "vial", "link": "base_link", "part": LINK, "pos": p, "rot": [1.0, 0.0, 0.0, 0.0], "pos_link": list(p), "rot_link": [1.0, 0.0, 0.0, 0.0],
            "radius_m": 0.5 * POCKET, "kind": "hole", "fits": ["vial"], "anchor": "base", "insert_axis": [0.0, 0.0, -1.0], "capture_m": 0.006, "access": [],
            "modelled_occupant": False}


def rows() -> list:
    """The boxes as rows of the parsed description: [(xyz, rpy, size)]."""
    return [(tuple(c), (0.0, 0.0, float(q)), tuple(s)) for _g, c, q, s in boxes()]


# ---------------------------------------------------------------- the build's tables of this process
def describe(iid=GC) -> bool:
    """The sampler in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(iid)
    if links is None:
        return False
    links[LINK] = rows()
    joints[LINK] = {"name": f"{LINK}_joint", "type": "fixed", "parent": "base_link", "origin": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), "axis": (1.0, 0.0, 0.0),
                    "lower": 0.0, "upper": 0.0}
    return True


def index() -> dict:
    """The seat in the build's slot tables of this process, before a scene is planned: the asset's slot list (both readers of it) and the rule for the world's
    slot name.  Idempotent; nothing on disk changes."""
    from matterix_assets.equipment import chemsim_slots as CS
    from matterix_tasks.chemlab_embodied import crosswalk as X
    from matterix_tasks.chemlab_embodied import scene_more as SM

    row, rel = slot_row(), "chemsim_articulated/slots_index.json"

    def put(table) -> bool:
        ent = table.get(ASSET)
        if not isinstance(ent, dict) or any(s.get("name") == row["name"] for s in ent.get("slots") or []):
            return False
        ent["slots"] = list(ent.get("slots") or []) + [dict(row)]
        return True

    out = {"slots": put(CS._load(CS.SLOTS_INDEX_PATH))}
    if not getattr(X._json, "_host2_gc_sampler", False):
        j0 = X._json

        def _json(r, _j0=j0):
            d = _j0(r)
            if r == rel:
                put(d)
            return d

        _json._host2_gc_sampler = True
        X._json = _json
        out["crosswalk"] = True
    was = (SM.SLOT_MORE.get(GC) or {}).get("vial")
    SM.SLOT_MORE.setdefault(GC, {})["vial"] = {"slot": "vial"}
    out["rule"] = f"{was} -> {SM.SLOT_MORE[GC]['vial']}"
    out["bench_pad"] = no_pad()
    return out


def no_pad(tables=None) -> str:
    """The flat pad the build stood beside the GC for the vial (stations_more.STANDS: a stand per world slot that the asset has no place for) is not built any
    more: the vial's place is the turret.  Only a table that names exactly that one stand is changed (this process's table, nothing on disk)."""
    if tables is None:
        from matterix_tasks.chemlab_embodied import stations_more as tables
    stands = getattr(tables, "STANDS", None)
    if isinstance(stands, dict) and tuple(stands.get(GC) or ()) == ("vial",):
        del stands[GC]
        return "taken out of the build's stand table"
    return "not in the build's stand table"


def mirror_cfg(cfg) -> int:
    """The lid's row out of the joint mirror of the GC (BridgedJointSyncCfg.mappings), before the mirror is made.  -> rows taken out."""
    n = 0
    for sem in list(getattr(cfg, "semantics", None) or []):
        if getattr(sem, "type", "") != "BridgedJointSync":
            continue
        keep = [m for m in (getattr(sem, "mappings", None) or []) if m.get("joint") != LID_JOINT]
        n += len(getattr(sem, "mappings", None) or []) - len(keep)
        sem.mappings = keep
    return n


# ---------------------------------------------------------------- on the stage
_FACES = ((0, 2, 6, 4), (1, 5, 7, 3), (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6))       # corner k = (x: k & 4, y: k & 2, z: k & 1); outward


def corners(c, q, s) -> list:
    """The eight corners of a box."""
    co, si = math.cos(q), math.sin(q)
    out = []
    for k in range(8):
        x, y, z = ((0.5 if k & b else -0.5) * s[i] for i, b in enumerate((4, 2, 1)))
        out.append((c[0] + co * x - si * y, c[1] + si * x + co * y, c[2] + z))
    return out


def build(stage, root) -> dict:
    """The colliders and the drawn meshes on the GC's base link.  A part of the asset that is not found raises: the build's own report names it."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    frame, px = stage.GetPrimAtPath(f"{root}/Geometry/base_link"), stage.GetPrimAtPath(f"{root}/Geometry/base_link/urdf_collision_proxies")
    if not frame.IsValid() or not px.IsValid():
        raise RuntimeError(f"gc sampler: {root}: no base link or no collision proxies under it")
    xc = UsdGeom.XformCache()
    back = (xc.GetLocalToWorldTransform(px) * xc.GetLocalToWorldTransform(frame).GetInverse()).GetInverse()        # base link -> the proxies' own frame
    all_ = boxes()
    for i, (_g, c, q, s) in enumerate(all_):
        p = UsdGeom.Cube.Define(stage, px.GetPath().AppendChild(f"{LINK}__collision_{i:04d}")).GetPrim()
        UsdPhysics.CollisionAPI.Apply(p)
        p.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
        UsdGeom.Cube(p).CreateSizeAttr().Set(1.0)
        UsdGeom.Imageable(p).CreateVisibilityAttr().Set("invisible")
        co, si = math.cos(q), math.sin(q)
        T = Gf.Matrix4d(s[0] * co, s[0] * si, 0, 0, -s[1] * si, s[1] * co, 0, 0, 0, 0, s[2], 0, float(c[0]), float(c[1]), float(c[2]), 1)
        x = UsdGeom.Xformable(p)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(T * back)
    top = UsdGeom.Xform.Define(stage, frame.GetPath().AppendChild(LINK))
    drawn = {}
    for group, (look, colour) in LOOKS.items():
        pts, n = [], 0
        for g, c, q, s in all_:
            if g != group:
                continue
            cs = corners(c, q, s)
            pts += [cs[k] for f in _FACES for k in f]
            n += 6
        m = UsdGeom.Mesh.Define(stage, top.GetPath().AppendChild(f"{GC}__{LINK}__{group}"))
        V = Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in p]) for p in pts])
        m.CreatePointsAttr().Set(V)
        m.CreateFaceVertexCountsAttr().Set(Vt.IntArray([4] * n))
        m.CreateFaceVertexIndicesAttr().Set(Vt.IntArray(list(range(4 * n))))
        m.CreateSubdivisionSchemeAttr().Set("none")
        m.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(V))
        m.CreateDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*colour)]))
        mat = stage.GetPrimAtPath(f"{root}/Looks/{look}") if look else None
        if mat is not None and mat.IsValid():
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(UsdShade.Material(mat))
        drawn[group] = n // 6
    return {"collision_boxes": len(all_), "drawn_boxes": drawn, "seat": seat()}


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart): before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def apply(built):
        """Once per scene build, before the env is made: the lid's row out of the GC's joint mirror."""
        n = {}
        for name, cfg in (getattr(built, "articulated_assets", None) or {}).items():
            if GC in str(name) or GC in str(getattr(getattr(cfg, "spawn", None), "usd_path", "")):
                n[str(name)] = mirror_cfg(cfg)
        print(f"[host2] gc sampler: lid rows taken out of the joint mirror: {n}", flush=True)
        return n

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils
        from pxr import Sdf

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            top = stage.GetPrimAtPath(str(root))
            if GC in str(root).rsplit("/", 1)[-1] and not top.GetAttribute("host2:gc_sampler").IsValid():       # (asked of the stage: it can be made anew)
                DONE[str(root)] = build(stage, str(root))
                top.CreateAttribute("host2:gc_sampler", Sdf.ValueTypeNames.Bool, True).Set(True)
                describe(GC)
                print(f"[host2] gc sampler: {GC}: {DONE[str(root)]}", flush=True)
