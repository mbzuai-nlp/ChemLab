"""The muffle furnace's bow tongs as a true pair: two halves, one rivet.  Setting HOST2_TONGS_HINGE=1; default 0 = the lab as before.

What was wrong: the build's MSE LS0174 tongs (assets/mse_ls0174_crucible_tongs.usda, tools_extra_specs.TONGS_MF) are ONE rigid body in the closed shape; bow, tips and
shanks have no collider.  A crucible "in the jaws" is a fixed joint hand <-> crucible that actuate 'draw' makes when the bow's centre is within 4 mm of the crucible's axis
18 mm over its base (tools_extra._tongs_joint_on).  No hand can open or close them, nothing is held by the jaws (point 9).

What this makes of them, at the spawn, before the physics starts (no file of the build changes):
  two bodies   half a = the build's own body (same prim, same frame: origin at the tip end, x toward the hand, y the closing direction), half b = a new body beside it
               (<name>_half_b).  144 g each (288 g published / 2), mass spread over each half's bars by volume, centre of mass and inertia written.
  one rivet    a revolute joint at the published 150.3 mm from the tips, axis z; stops at closed (tips together) and at OPEN_MAX; friction 0.03 N m (a velocity drive
               limited to that torque).  The halves do not collide with each other: the stops are the joint's.
  jaws         every bar collides: tips, necks, the bow (34.9 mm across the bars closed, published; 21.9 mm clear), shanks.  Opened, the bow goes round a crucible's body;
               closed on it the crucible hangs in the bow by its own taper and by friction.  Nothing else holds it.
  loops        each handle ends in a ring of four bars, hole 44.9 x 26 mm (the last link of the lab's fingers is 17.7 x 26 mm), centred on the handle's line; the
               two holes are 40 mm apart when the tongs are closed (ESTIMATED from the maker's photo).
  rules        'in the jaws' (the tool rule's own word, read by the judge of a furnace pick / place) is read from contact: both halves press on the vessel.  The fixed
               joint is never made.  actuate 'draw' / 'release' move nothing and say what is.  The tongs count as in the hand when the thumb and one finger press on
               them, whichever half each is on.  The judge's code (rua/isaac/tongs_rua.tongs_code) is untouched.
Every number with its source: PUBLISHED / BUILD / ESTIMATED below.  Offline proof of the mechanism (not the lab's physics): a record of the project.
Excludes HOST2_TONGS_RINGS (this brings its own loops and uses that setting's rack place)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_TONGS_HINGE"
B_SUFFIX = "_half_b"
OLD_PARTS = ("hinge", "handle_l", "handle_r", "loop_l", "loop_r", "tip_l", "neck_l", "bow_l", "bow_fl", "bow_bl", "shank_l", "tip_r", "neck_r", "bow_r", "bow_fr", "bow_br", "shank_r")
MARKS = ("loop_l", "loop_r", "bow_l", "bow_r", "hinge")      # the build's bow tongs are known by these parts
ONE_PIECE = "They are one rigid body: actuate closes / opens the jaws symbolically. "      # the build's sentence (rua/isaac/tongs_rua.py), inside whatever sentence a later rewrite left it
JAW_PRESS_N = 0.3            # ours, the body's own HOLD_FINGER_N: 'in the jaws' wants at least this force from each half on the vessel
FOLLOW_TOL_M = 0.004         # the two halves' rivet points further apart than this = half a was set somewhere by the lab (dock, reset): half b is set after it
STATE: dict = {"bodies": {}, "spawned": [], "installed": None}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


PUBLISHED = {"length_m": 0.450, "holder_length_m": 0.0579, "tip_length_m": 0.1503, "bow_width_closed_m": 0.0349, "mass_kg": 0.288}
BUILD = {"bar_m": 0.0065, "bow_x_m": 0.078, "bow_length_m": 0.040, "tip_m": 0.0275}
ESTIMATED = {
    "handles_apart_closed_m": 0.040,
    # the two handles' lines (= the two finger holes' centres), at the middle of the finger loops with the tips together.  Maker's photo (the drawing beside the
    # table, oblique view): the reading 34 mm where the loops begin, about 40 mm at their middle; the build's own note reads 'roughly
    # 50 mm'.  Taken as 40 mm (+-8 mm).  Was 6.5 mm (bars side by side) in the one-piece shape.
    "loop_width_m": 0.039,
    # outside width of a finger loop across the handle: a hole 26 x 44.9 mm.  Made ON PURPOSE for the lab's hand: the maker's photo shows about 21 mm (a slot about 8 mm
    # wide: a grip, not a finger ring), which no finger of the lab's hand passes (last link 17.7 x 26 mm, the vendor's mesh).  The build assumed 35 mm (hole 22 mm, as
    # HOST2_TONGS_RINGS made it): through two such holes thumb and index stand only 72 to 119 mm apart (a link turned more than 10 deg about itself does not pass 22 mm):
    # the hand could neither close the pair nor open it past 16.8 deg.  26 mm lets a link pass turned up to 20 deg: 26 to 149 mm, opening up to 23.5 deg (kinematics only: a record of the project).
    # The ring sits on the handle's line (hole centred on it): outside, the two loops are 79 mm across when closed (the photo: about 75 mm); the hole grew inward.
    "open_max_deg": 40.0,
    # widest opening between the halves (the stop).  Not published for LS0174.  40 deg = 71 mm clear in the bow, 103 mm between the tips.
    # Comparable bow tongs: Nickel-Electro 200 mm 'spanning area 25 - 75 mm'; Eisco CH0735B 'capacity 3.5 in' (89 mm); Ward's 12 in bow
    # tongs 'open 9 in wide' (search-engine extracts of the sellers' pages, 2026-12-23).
    "rivet_friction_nm": 0.03,
    # friction torque of the riveted joint.  Not published.  Chosen so that the tongs keep their opening while the jaws' plane is level and a
    # finger moves a loop with 0.11 N (0.03 N m / 0.271 m).
    "rivet_block_m": (0.020, 0.016, 0.0065),
    # the flattened joint: the build's 'hinge' box, kept (one per half, both at the rivet)
}
RIVET_X = PUBLISHED["tip_length_m"]
BAR = BUILD["bar_m"]
HALF_MASS_KG = PUBLISHED["mass_kg"] / 2.0
LOOP_X_MID = PUBLISHED["length_m"] - PUBLISHED["holder_length_m"] / 2.0            # 0.42105, as the build's loop boxes
HANDLE_YAW = math.atan2(ESTIMATED["handles_apart_closed_m"] / 2.0, LOOP_X_MID - RIVET_X)   # the line rivet -> a loop's hole from the tongs' axis, closed: 4.22 deg
OPEN_MAX = math.radians(ESTIMATED["open_max_deg"])
BOW_INNER_CLOSED = PUBLISHED["bow_width_closed_m"] - 2 * BAR                         # 21.9 mm clear, closed (D over the bars, BUILD bar)
BOW_ARM = RIVET_X - BUILD["bow_x_m"]                                                # rivet to the bow's middle: 72.3 mm
LOOP_ARM = (LOOP_X_MID - RIVET_X) / math.cos(HANDLE_YAW)                             # rivet to the middle of a loop's hole: 271.5 mm


def _rot(p, a):
    c, s = math.cos(a), math.sin(a)
    return (c * p[0] - s * p[1], s * p[0] + c * p[1])


def _seg(name, p0, p1, bar=BAR):
    """A bar from p0 to p1 (x, y in the tongs' frame, z 0): (name, centre xyz, size xyz, yaw rad)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    return (name, ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0, 0.0), (math.hypot(dx, dy), bar, bar), math.atan2(dy, dx))


def half(which: str) -> list:
    """The boxes of one half in the tongs' frame, closed: [(name, centre, size, yaw)].  which: 'a' (handle +y, jaw -y) or 'b' (mirror)."""
    s = 1.0 if which == "a" else -1.0
    j = -s
    b = BAR
    x0, half_bow = BUILD["bow_x_m"], BUILD["bow_length_m"] / 2.0
    yb = PUBLISHED["bow_width_closed_m"] / 2.0 - b / 2.0          # the bow's straight bar: its centre 14.2 mm from the axis, closed
    mid = 0.007                                                   # the bow's straight middle: 14 mm long (BUILD: the photo's bow is an oval; here an octagon's half)
    out = []
    # jaw (side j): tip, neck, front slope, bow, back slope, shank
    out.append(_seg("tip", (0.0, j * b / 2), (BUILD["tip_m"], j * b / 2)))
    out.append(_seg("neck", (BUILD["tip_m"], j * b / 2), (x0 - half_bow, j * b / 2)))
    out.append(_seg("slope_f", (x0 - half_bow, j * b / 2), (x0 - mid, j * yb)))
    out.append(_seg("bow", (x0 - mid, j * yb), (x0 + mid, j * yb)))
    out.append(_seg("slope_b", (x0 + mid, j * yb), (x0 + half_bow, j * b / 2)))
    out.append(_seg("shank", (x0 + half_bow, j * b / 2), (RIVET_X - 0.010, j * b / 2)))
    rb = ESTIMATED["rivet_block_m"]
    out.append(("rivet", (RIVET_X, 0.0, 0.0), (rb[0], rb[1] / 2.0, rb[2]), 0.0))
    # handle (side s): from the rivet to its loop; the loop: a ring of four bars at the handle's end, its hole's centre on the handle's line (as a ring on scissors),
    # its long bars along the tongs' axis when closed.  Outside, the two loops together are 75 mm across when closed: the photo's outline (40 mm + 2 x 17.75 mm);
    # the hole is widened INWARD from the photo's 8 mm slot to 26 mm (ESTIMATED loop_width_m)
    yh, w = ESTIMATED["handles_apart_closed_m"] / 2.0, ESTIMATED["loop_width_m"]
    x0l, x1l, off = PUBLISHED["length_m"] - PUBLISHED["holder_length_m"], PUBLISHED["length_m"], (w - b) / 2.0
    out.append(_seg("handle", (RIVET_X + 0.010, 0.0), (x0l, s * yh)))
    out.append(_seg("loop_front", (x0l + b / 2, s * (yh - (off - b / 2))), (x0l + b / 2, s * (yh + (off - b / 2)))))
    out.append(_seg("loop_end", (x1l - b / 2, s * (yh - (off - b / 2))), (x1l - b / 2, s * (yh + (off - b / 2)))))
    out.append(_seg("loop_out", (x0l, s * (yh + off)), (x1l, s * (yh + off))))
    out.append(_seg("loop_in", (x0l, s * (yh - off)), (x1l, s * (yh - off))))
    return [(f"{n}_{which}", c, z, y) for n, c, z, y in out]


def hole(which: str) -> dict:
    """The finger hole of a half's loop, closed: centre (x, y) in the tongs' frame and its size (along the tongs' axis, across)."""
    s = 1.0 if which == "a" else -1.0
    return {"centre": (LOOP_X_MID, s * ESTIMATED["handles_apart_closed_m"] / 2.0), "size": (PUBLISHED["holder_length_m"] - 2 * BAR, ESTIMATED["loop_width_m"] - 2 * BAR)}


def turned(boxes, t):
    """The boxes of a half after its turn by t (rad, about z at the rivet)."""
    out = []
    for n, c, z, y in boxes:
        p = _rot((c[0] - RIVET_X, c[1]), t)
        out.append((n, (RIVET_X + p[0], p[1], c[2]), z, y + t))
    return out


def bow_inner(t: float) -> float:
    """Clear width between the bow's straight bars at the bow's middle with the halves t apart."""
    return BOW_INNER_CLOSED + 2.0 * BOW_ARM * math.sin(t / 2.0)


def tip_gap(t: float) -> float:
    return 2.0 * RIVET_X * math.sin(t / 2.0)


def holes_apart(t: float) -> float:
    """Distance between the two finger holes' centres with the halves t apart."""
    h = hole("a")["centre"]
    r = math.hypot(h[0] - RIVET_X, h[1])
    return 2.0 * r * math.sin(math.atan2(h[1], h[0] - RIVET_X) + t / 2.0)


def angle_for_inner(w: float) -> float:
    return 2.0 * math.asin(max(0.0, min(1.0, (w - BOW_INNER_CLOSED) / (2.0 * BOW_ARM))))


def mass_props(boxes, mass=HALF_MASS_KG):
    """(mass, com xyz, inertia 3x3 about the com, tongs' axes) of a half: its mass spread over the boxes by volume (uniform steel)."""
    vols = [z[0] * z[1] * z[2] for _n, _c, z, _y in boxes]
    V = sum(vols)
    com = [sum(v * c[i] for v, (_n, c, _z, _y) in zip(vols, boxes)) / V for i in range(3)]
    I = [[0.0] * 3 for _ in range(3)]
    for v, (_n, c, z, y) in zip(vols, boxes):
        m = mass * v / V
        ixx, iyy, izz = m * (z[1] ** 2 + z[2] ** 2) / 12, m * (z[0] ** 2 + z[2] ** 2) / 12, m * (z[0] ** 2 + z[1] ** 2) / 12
        cy, sy = math.cos(y), math.sin(y)
        loc = [[cy * cy * ixx + sy * sy * iyy, cy * sy * (ixx - iyy), 0.0], [cy * sy * (ixx - iyy), sy * sy * ixx + cy * cy * iyy, 0.0], [0.0, 0.0, izz]]
        d = [c[i] - com[i] for i in range(3)]
        d2 = sum(x * x for x in d)
        for i in range(3):
            for k in range(3):
                I[i][k] += loc[i][k] + m * ((d2 if i == k else 0.0) - d[i] * d[k])
    return mass, com, I


def table() -> dict:
    """The numbers a reader asks for, in mm / deg.  on_79mf6_half_height is the bow's flat part alone; round the crucible the bow's slopes touch first:
    the stand-alone physics test closed on it at 17.0 to 17.6 deg (holes 121 to 122 mm apart)."""
    t_half = angle_for_inner(0.0375)
    return {"bow_inner_closed_mm": round(BOW_INNER_CLOSED * 1e3, 2), "bow_inner_open_mm": round(bow_inner(OPEN_MAX) * 1e3, 1),
            "tip_gap_open_mm": round(tip_gap(OPEN_MAX) * 1e3, 1), "handle_yaw_deg": round(math.degrees(HANDLE_YAW), 2),
            "holes_apart_closed_mm": round(holes_apart(0.0) * 1e3, 1), "holes_apart_open_mm": round(holes_apart(OPEN_MAX) * 1e3, 1),
            "hole_mm": [round(v * 1e3, 1) for v in hole("a")["size"]],
            "on_79mf6_half_height": {"bow_inner_mm": 37.5, "angle_deg": round(math.degrees(t_half), 2), "holes_apart_mm": round(holes_apart(t_half) * 1e3, 1),
                                     "tip_gap_mm": round(tip_gap(t_half) * 1e3, 1)},
            "lever_loop_to_bow": round(LOOP_ARM / BOW_ARM, 2)}


def principal(I) -> tuple:
    """((i1, i2, i3), quat w x y z) of a planar inertia tensor (z principal): the diagonal and the turn about z of its axes."""
    a, b, c = I[0][0], I[1][1], I[0][1]
    th = 0.5 * math.atan2(2.0 * c, a - b)
    cs, sn = math.cos(th), math.sin(th)
    return (a * cs * cs + 2 * c * cs * sn + b * sn * sn, a * sn * sn - 2 * c * cs * sn + b * cs * cs, I[2][2]), (math.cos(th / 2), 0.0, 0.0, math.sin(th / 2))


# ---------------------------------------------------------------------------------------------------------------- the two bodies, written into the stage at the spawn
def index() -> dict:
    """The rack's place, before a scene is planned: the same 49 mm toward the tips as HOST2_TONGS_RINGS (90 mm of the handles free in front of the rack; the pair's
    centre of mass, 257 mm from the tips, lies 45 mm inside the rack's front edge then).  Once per process."""
    from rua.host2 import tongs_rings as TR

    return TR.index()


def is_tongs(prim) -> bool:
    names = {c.GetName() for c in prim.GetChildren()}
    return all(m in names for m in MARKS)


def _schema(prim, name, attrs):
    """A PhysX schema by its name (PhysxSchema is not importable outside the simulator: the same attributes written plainly)."""
    from pxr import Sdf

    if name not in prim.GetAppliedSchemas():
        prim.AddAppliedSchema(name)
    for k, (typ, v) in attrs.items():
        prim.CreateAttribute(k, getattr(Sdf.ValueTypeNames, typ), custom=False).Set(v)


def _box(stage, path, c, z, yaw, colour, mat):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    if stage.GetPrimAtPath(path).IsValid():
        stage.RemovePrim(path)
    b = UsdGeom.Cube.Define(stage, path)
    b.CreateSizeAttr(1.0)
    b.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in c]))
    b.AddRotateZOp().Set(float(math.degrees(yaw)))
    b.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in z]))
    if colour:
        b.CreateDisplayColorAttr(colour)
    UsdPhysics.CollisionAPI.Apply(b.GetPrim())
    _schema(b.GetPrim(), "PhysxCollisionAPI", {"physxCollision:contactOffset": ("Float", 0.002), "physxCollision:restOffset": ("Float", 0.0)})   # the build's own offsets for this tool
    if mat:
        UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _mass(prim, boxes):
    from pxr import Gf, UsdPhysics

    m, com, I = mass_props(boxes)
    d, q = principal(I)
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr().Set(float(m))
    api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(v) for v in com]))
    api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(v) for v in d]))
    api.CreatePrincipalAxesAttr().Set(Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    return m, com, d


def author(stage, root) -> dict:
    """The build's one-piece tongs at ``root`` become the pair.  Before the physics starts.  -> what was written."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    rp = stage.GetPrimAtPath(root)
    bpath = Sdf.Path(str(root)).GetParentPath().AppendChild(Sdf.Path(str(root)).name + B_SUFFIX)
    if stage.GetPrimAtPath(bpath).IsValid():
        return {"skipped": "there already", "half_b": str(bpath)}
    ref = rp.GetChild("hinge")
    mat = UsdShade.MaterialBindingAPI(ref).GetDirectBinding("physics").GetMaterial()
    colour = UsdGeom.Gprim(ref).GetDisplayColorAttr().Get()
    off = 0
    for c in list(rp.GetChildren()):                                   # the one-piece shape: no collider, not drawn (the rings of HOST2_TONGS_RINGS too, if they were made)
        if c.GetName() in OLD_PARTS or c.GetName().startswith(("loop_l_", "loop_r_")):
            if c.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
            UsdGeom.Imageable(c).MakeInvisible()
            off += 1
    A, B = half("a"), half("b")
    for n, c, z, y in A:
        _box(stage, f"{root}/h_{n}", c, z, y, colour, mat)
    ma, coma, da = _mass(rp, A)
    bx = UsdGeom.Xform.Define(stage, bpath)                            # half b: beside half a, at the same place (the same frame, closed)
    for op in UsdGeom.Xformable(rp).GetOrderedXformOps():
        v = op.Get()
        if v is not None:
            bx.AddXformOp(op.GetOpType(), op.GetPrecision(), op.GetName().split(":", 2)[2] if op.GetName().count(":") >= 2 else "").Set(v)
    bp = bx.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(bp)
    for name in rp.GetAppliedSchemas():                                # what the build gave its tool's body (solver counts, gravity, contact reporting) half b has too
        if name.startswith("Physx") and name not in bp.GetAppliedSchemas():
            bp.AddAppliedSchema(name)
    for a in rp.GetAttributes():
        if a.GetName().startswith(("physxRigidBody:", "physxContactReport:")) or a.GetName() in ("physics:rigidBodyEnabled", "physics:kinematicEnabled"):
            v = a.Get()
            if v is not None:
                bp.CreateAttribute(a.GetName(), a.GetTypeName(), custom=False).Set(v)
    _schema(bp, "PhysxContactReportAPI", {"physxContactReport:threshold": ("Float", 0.0)})
    for p in (rp, bp):
        _schema(p, "PhysxRigidBodyAPI", {"physxRigidBody:solverPositionIterationCount": ("Int", 16), "physxRigidBody:solverVelocityIterationCount": ("Int", 2),
                                         "physxRigidBody:maxDepenetrationVelocity": ("Float", 1.0), "physxRigidBody:sleepThreshold": ("Float", 0.0)})
    for n, c, z, y in B:
        _box(stage, f"{bpath}/h_{n}", c, z, y, colour, mat)
    mb, comb, db = _mass(bp, B)
    jp = f"{root}/rivet_joint"
    if stage.GetPrimAtPath(jp).IsValid():
        stage.RemovePrim(jp)
    j = UsdPhysics.RevoluteJoint.Define(stage, jp)
    j.CreateBody0Rel().SetTargets([Sdf.Path(str(root))])
    j.CreateBody1Rel().SetTargets([bpath])
    j.CreateAxisAttr("Z")
    for f in (j.CreateLocalPos0Attr, j.CreateLocalPos1Attr):
        f(Gf.Vec3f(float(RIVET_X), 0.0, 0.0))
    for f in (j.CreateLocalRot0Attr, j.CreateLocalRot1Attr):
        f(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    j.CreateLowerLimitAttr(-float(ESTIMATED["open_max_deg"]))          # half b turns -t about z against half a when the tongs open by t: 0 = tips together
    j.CreateUpperLimitAttr(0.0)
    j.CreateCollisionEnabledAttr(False)
    j.CreateExcludeFromArticulationAttr(True)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")              # the rivet's friction: a brake toward standstill that gives at most the friction torque
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(0.0)
    d.CreateDampingAttr(1.0)
    d.CreateTargetVelocityAttr(0.0)
    d.CreateMaxForceAttr(float(ESTIMATED["rivet_friction_nm"]))
    return {"name": Sdf.Path(str(root)).name, "half_a": str(root), "half_b": str(bpath), "joint": jp, "bars": [len(A), len(B)], "old_parts_off": off,
            "mass_kg": [round(ma, 4), round(mb, 4)], "com_m": [[round(v, 4) for v in coma], [round(v, 4) for v in comb]], "open_max_deg": ESTIMATED["open_max_deg"],
            "rivet_friction_nm": ESTIMATED["rivet_friction_nm"], "hole_mm": [round(1e3 * v, 1) for v in hole("a")["size"]], "holes_apart_closed_mm": round(1e3 * holes_apart(0.0), 1)}


class HingePart:
    """host2's entry in the build's part list (as tongs_rings.RingPart)."""
    ON_SPAWN_KINDS = ("objects",)
    ON_SPAWN_LAST = True

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            p = stage.GetPrimAtPath(root)
            if not p.IsValid() or not is_tongs(p):
                continue
            try:
                r = author(stage, str(root))
            except Exception as exc:  # noqa: BLE001 - said in the log; the tongs stay the build's one piece
                r = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            STATE["spawned"].append(r)
            print(f"[host2] tongs hinge: {r}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- reading the pair (pure)
def quat_mat(q):
    """3x3 (lists) of a quaternion x y z w."""
    x, y, z, w = (float(c) for c in q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def _mv(R, v):
    return [sum(R[i][k] * v[k] for k in range(3)) for i in range(3)]


def pair(pa, qa, pb, qb) -> dict:
    """What the two halves' poses say (positions m, quaternions x y z w, any one frame): the opening t (rad; 0 = closed), how far apart their rivet points are,
    the bow's middle (between the two bows' middles), the two loop holes' centres, the middle line's direction (tips -> hand)."""
    Ra, Rb = quat_mat(qa), quat_mat(qb)
    rel = [[sum(Ra[k][i] * Rb[k][j] for k in range(3)) for j in range(3)] for i in range(3)]          # Ra^T Rb
    t = -math.atan2(rel[1][0], rel[0][0])
    ra, rb = [pa[i] + _mv(Ra, (RIVET_X, 0.0, 0.0))[i] for i in range(3)], [pb[i] + _mv(Rb, (RIVET_X, 0.0, 0.0))[i] for i in range(3)]
    bow = [(pa[i] + _mv(Ra, (BUILD["bow_x_m"], 0.0, 0.0))[i] + pb[i] + _mv(Rb, (BUILD["bow_x_m"], 0.0, 0.0))[i]) / 2.0 for i in range(3)]
    ha, hb = hole("a")["centre"], hole("b")["centre"]
    la, lb = [pa[i] + _mv(Ra, (ha[0], ha[1], 0.0))[i] for i in range(3)], [pb[i] + _mv(Rb, (hb[0], hb[1], 0.0))[i] for i in range(3)]
    ax = [_mv(Ra, (1.0, 0.0, 0.0))[i] + _mv(Rb, (1.0, 0.0, 0.0))[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in ax)) or 1.0
    return {"opening_rad": t, "rivet_gap_m": math.dist(ra, rb), "rivet": ra, "bow": bow, "loop_a": la, "loop_b": lb, "axis": [c / n for c in ax],
            "bow_clear_m": bow_inner(max(0.0, t)), "tip_gap_m": tip_gap(max(0.0, t)), "holes_apart_m": math.dist(la, lb)}


def follow_pose(pa, qa, t) -> tuple:
    """Half b's pose (p, q x y z w) on half a's rivet with the tongs open by t (rad)."""
    t = min(max(float(t), 0.0), OPEN_MAX)
    x, y, z, w = (float(c) for c in qa)
    s, c = math.sin(-t / 2.0), math.cos(-t / 2.0)                       # q_b = q_a * rot_z(-t)
    qb = (x * c + y * s, y * c - x * s, z * c + w * s, w * c - z * s)
    Ra, Rb = quat_mat(qa), quat_mat(qb)
    r = (RIVET_X, 0.0, 0.0)
    return [pa[i] + _mv(Ra, r)[i] - _mv(Rb, r)[i] for i in range(3)], qb


def in_jaws(press, held) -> bool:
    """'In the jaws': the tongs are in a hand and each half presses on the vessel with at least JAW_PRESS_N (mean of the last readings)."""
    return bool(held) and len(press) == 2 and min(press) >= JAW_PRESS_N


def gripped_by(forces: dict, level=JAW_PRESS_N) -> bool:
    """forces: {finger: N on the pair, both halves together} of one hand.  The body's own grip rule (thumb and one more finger press), asked of the pair as one thing."""
    f = {k: float(v) for k, v in forces.items() if k != "palm"}
    return f.get("thumb", 0.0) >= level and max([v for k, v in f.items() if k != "thumb"] or [0.0]) >= level


# ---------------------------------------------------------------------------------------------------------------- in a running room (main thread)
def _np(v):
    import numpy as np

    if hasattr(v, "torch"):
        v = v.torch
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    if hasattr(v, "numpy"):
        return np.asarray(v.numpy())
    return np.asarray(v)


def _like(t, a, kind):
    if hasattr(t, "cpu"):
        import torch

        return torch.tensor(a, device=t.device)
    if type(t).__module__.startswith("warp"):
        import warp as wp

        return wp.array(a, dtype=kind(wp), device=t.device)
    return a


def _sim_view():
    from isaaclab_physx.physics import PhysxManager

    return PhysxManager.get_physics_sim_view()


def _poses(b) -> tuple:
    """(pa, qa, pb, qb) of a pair's two halves, the simulator's world frame, quaternions x y z w."""
    out = []
    for k in ("va", "vb"):
        x = _np(b[k].get_transforms()).reshape(-1)[:7].astype(float)
        out += [[float(c) for c in x[:3]], tuple(float(c) for c in x[3:7])]
    return tuple(out)


def now(name) -> dict | None:
    """pair() of the named tongs now (the simulator's world frame); None when they are not a pair in this room."""
    b = STATE["bodies"].get(name)
    return None if b is None else pair(*_poses(b))


def follow(name) -> bool:
    """Half b set on half a's rivet when the lab has set half a somewhere (its dock, a reset): the opening kept.  True when it was set."""
    import numpy as np

    b = STATE["bodies"].get(name)
    if b is None:
        return False
    pa, qa, pb, qb = _poses(b)
    d = pair(pa, qa, pb, qb)
    if d["rivet_gap_m"] <= FOLLOW_TOL_M:
        return False
    p, q = follow_pose(pa, qa, d["opening_rad"] if abs(d["opening_rad"]) <= OPEN_MAX + 0.2 else 0.0)
    t = b["vb"].get_transforms()
    i = _like(t, np.array([0], np.int32), lambda wp: wp.int32)
    b["vb"].set_transforms(_like(t, np.array([[*p, *q]], np.float32), lambda wp: wp.float32), i)
    b["vb"].set_velocities(_like(t, np.zeros((1, 6), np.float32), lambda wp: wp.float32), i)
    b["followed"] = b.get("followed", 0) + 1
    return True


def press(name, vessel_path, dt) -> list | None:
    """[N, N]: the force of each half on the vessel now (a contact view of the two halves filtered by the vessel, made once per vessel); None when it cannot be read."""
    import numpy as np

    b = STATE["bodies"].get(name)
    if b is None:
        return None
    cv = b.setdefault("cv", {}).get(vessel_path)
    if cv is None:
        try:
            v = _sim_view().create_rigid_contact_view([b["a"], b["b"]], filter_patterns=[[vessel_path], [vessel_path]], max_contact_data_count=0)
            sp = [str(x) for x in v.sensor_paths]
            cv = b["cv"][vessel_path] = (v, [sp.index(b["a"]), sp.index(b["b"])])
        except Exception as exc:  # noqa: BLE001
            b["cv"][vessel_path] = cv = (None, f"{type(exc).__name__}: {exc}"[:200])
    if cv[0] is None:
        return None
    m = _np(cv[0].get_contact_force_matrix(float(dt))).reshape(2, -1, 3).astype(float)[cv[1]]
    return [float(np.linalg.norm(m[0].sum(0))), float(np.linalg.norm(m[1].sum(0)))]


def second_halves(objects: dict) -> dict:
    """rua/host2/bodies.py rewatch ({name: body path} of what the body's hands are to feel): a pair's second half is felt with its first ({its name: its path}),
    so the fingers' forces on it are read as on any thing.  {} without a pair; never raises."""
    try:
        return {n + B_SUFFIX: b["b"] for n, b in STATE["bodies"].items() if n in objects and n + B_SUFFIX not in objects}
    except Exception:  # noqa: BLE001
        return {}


def grips_of(ad, bs) -> set:
    """rua/host2/session.py _body_grips: the pairs a hand grips now, by the body's own rule asked of the pair as one thing: the thumb and one more finger press on it,
    whichever half each is on (the hand interface's part_forces_w)."""
    import numpy as np

    out = set()
    for n in STATE["bodies"]:
        for h in ad.hands(bs):
            tot = {}
            for nm in (n, n + B_SUFFIX):
                f = ad.part_forces_w(bs, h, nm)
                for k, v in (f or {}).items():
                    tot[k] = tot.get(k, 0.0) + float(np.linalg.norm(v))
            if tot and gripped_by(tot):
                out.add(n)
                break
    return out


WATCH_EVERY = 12             # ours: physics steps between two looks at a hold by contact outside a furnace step (0.1 s of the lab's time)


def let_go_lost(inner) -> list:
    """Every hold by contact asked again, from the step hook (an earlier check, read not played: only a furnace step asked, so a vessel that left the jaws during
    another verb stayed 'held by the tongs' for the build, its slots without their capture, also when it lay on the floor).  A hold ends when the mean of the last three
    looks is no longer 'in the jaws' (each half at least JAW_PRESS_N on the vessel, the tongs in a hand).  -> the vessels let go.  Never raises."""
    out = []
    dt = float(getattr(getattr(inner, "env", None), "physics_dt", 1.0 / 120.0))
    for obj, j in list((inner.__dict__.get("tongs_hold") or {}).items()):
        if j.get("by") != "contact":
            continue
        try:
            p = press(j["tongs"], str(inner._tool_body_path(obj)), dt)
            if p is None:
                continue
            h = j.setdefault("looks", [])
            h.append(p)
            del h[:-3]
            if len(h) == 3 and not in_jaws([sum(x[i] for x in h) / 3.0 for i in (0, 1)], inner.held(j["tongs"])):
                inner._tongs_joint_off(obj)
                out.append(obj)
        except Exception:  # noqa: BLE001
            pass
    return out


def chain(cls) -> list:
    """The body's two questions about what goes with a named thing, answered for a pair too: `fitted` (whose finger forces count for the grip) and `screwed` (whose contact
    with the arm is no meeting with the world: seen 12-23 20:39 to 20:45, a turn of the hand that held the pair stopped at "the right arm met ..._half_b").  The room's own
    answers (room/fitted.py, set again at every opening) stay underneath.  And the body's name for what a hand grips / holds: the pair, also when the fingers are on its second
    half alone.  -> the names chained.  The way finder's own list of what a hand holds is NOT changed here."""
    done = []
    for k in ("fitted", "screwed"):
        if k not in cls.__dict__:
            continue
        f0 = cls.__dict__[k].__func__
        f0 = getattr(f0, "_tongs7_base", f0)

        def more(name, _f=f0):
            return (*_f(name), *((name + B_SUFFIX,) if name in STATE["bodies"] else ()))

        more._tongs7_base = f0
        setattr(cls, k, staticmethod(more))
        done.append(k)
    for k in ("_gripped_now", "_holding_now"):                         # a hand on the second half alone has the PAIR (an earlier check: it was named "<tongs>_half_b", a name no text knows;
        if k not in cls.__dict__:                                      # with both hands on, one ring each, the left hand's thing would have been that)
            continue
        f0 = cls.__dict__[k]
        f0 = getattr(f0, "_tongs7_base", f0)

        def one(self, side, _f=f0):
            return pair_name(_f(self, side))

        one._tongs7_base = f0
        setattr(cls, k, one)
        done.append(k)
    return done


def pair_name(n):
    """A pair's second half by the pair's own name; any other name as it is."""
    return n[:-len(B_SUFFIX)] if isinstance(n, str) and n.endswith(B_SUFFIX) and n[:-len(B_SUFFIX)] in STATE["bodies"] else n


def install(inner, bs=None) -> dict:
    """At a task's opening (rua/host2/room/port.py; bs = the body's session): the room's pairs found, the lab's readers told.  {} with the setting off; never raises."""
    if not on():
        return {}
    try:
        return _install(inner, bs)
    except Exception as exc:  # noqa: BLE001 - said in the room's log, the room opens
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def _install(inner, bs=None) -> dict:
    import isaaclab.sim as sim_utils

    stage, view = sim_utils.get_current_stage(), _sim_view()
    STATE["bodies"] = {}
    for n in list(getattr(inner, "tool_list", None) or []):
        try:
            a = str(inner._tool_body_path(n))
        except Exception:  # noqa: BLE001
            continue
        if stage.GetPrimAtPath(a + B_SUFFIX).IsValid():
            STATE["bodies"][n] = {"a": a, "b": a + B_SUFFIX, "va": view.create_rigid_body_view(a), "vb": view.create_rigid_body_view(a + B_SUFFIX)}
    if not STATE["bodies"]:
        return {"pairs": 0, "note": "no tongs of this room were made a pair at the spawn"}
    out = {"pairs": sorted(STATE["bodies"])}
    if not inner.__dict__.get("_tongs7"):
        on0, off0, hook0 = inner._tongs_joint_on, inner._tongs_joint_off, getattr(inner, "step_hook", None)

        def joint_on(tg, obj):                                          # the tool rule's "the jaws have it": no joint for a pair, the vessel's own seat lets it go as before
            if tg not in STATE["bodies"]:
                return on0(tg, obj)
            inner.__dict__.setdefault("tongs_hold", {})[obj] = {"tongs": tg, "path": None, "k": -1, "by": "contact"}
            for f in ("_tongs_slot_held", "_slots_let_go"):
                try:
                    getattr(inner, f)(obj)
                except Exception:  # noqa: BLE001
                    pass

        def joint_off(obj):
            j = (inner.__dict__.get("tongs_hold") or {}).get(obj)
            if j is None or j.get("by") != "contact":
                return off0(obj)
            inner.tongs_hold.pop(obj, None)
            try:
                inner._slots_restore(obj)
            except Exception:  # noqa: BLE001
                pass

        def hook(ex):
            if hook0 is not None:
                hook0(ex)
            STATE["steps"] = STATE.get("steps", 0) + 1
            if STATE["steps"] % WATCH_EVERY == 0 and inner.__dict__.get("tongs_hold"):
                gone = let_go_lost(inner)
                if gone:
                    STATE["let_go"] = (STATE.get("let_go", []) + [{"step": STATE["steps"], "vessels": gone}])[-20:]
            for n in list(STATE["bodies"]):
                try:
                    follow(n)
                except Exception as exc:  # noqa: BLE001 - views of a room that is gone: the pair is no longer read (said once)
                    STATE["dropped"] = {n: f"{type(exc).__name__}: {exc}"[:200]}
                    STATE["bodies"].pop(n, None)

        inner._tongs_joint_on, inner._tongs_joint_off, inner.step_hook = joint_on, joint_off, hook
        inner.__dict__["_tongs7"] = True
    cls = next((c for c in type(bs).__mro__ if "fitted" in c.__dict__), None) if bs is not None else None
    if cls is not None:                                                 # the body's contact rule: a pair's second half is part of the pair (as a cap is of its bottle)
        out["body"], out["part_of_the_pair"] = cls.__name__, chain(cls)
    out["set_after_half_a"] = [n for n in STATE["bodies"] if follow(n)]
    try:                                                                # the body's hands feel a pair's second half from the task's opening on (rewatch adds it: second_halves)
        from rua.host2 import scene as SC

        ad, objs = SC.STATE.get("adapter"), getattr(bs, "objects", None)
        if ad is not None and isinstance(objs, dict) and second_halves(objs):
            ad.rewatch(bs, {n: (None, p[-1] if isinstance(p, tuple) else p) for n, p in objs.items()})
            out["felt"] = sorted(n for n in getattr(bs, "objects", {}) if n.endswith(B_SUFFIX))
    except Exception as exc:  # noqa: BLE001
        out["felt_error"] = f"{type(exc).__name__}: {exc}"[:200]
    out["now"] = {n: {k: (round(v, 4) if isinstance(v, float) else [round(c, 4) for c in v]) for k, v in now(n).items() if k in ("opening_rad", "rivet_gap_m", "bow", "holes_apart_m")}
                  for n in STATE["bodies"]}
    STATE["installed"] = out
    return out


# ---------------------------------------------------------------------------------------------------------------- the furnace step with a pair
def without_one_piece(L) -> list:
    """The build's sentences without its statement that the tongs are one rigid body (seen in the lab 12-23 20:08: the step's text carried it beside the pair's
    sentences, in a sentence that no longer began with 'Tongs geometry:')."""
    return [s.replace(ONE_PIECE, "") for s in L]


def sentences(cid, tg, d, frames, held_now, jaws, zg_mm) -> list:
    """What a step's text says of the pair in place of the one-piece sentences (facts only; d = pair() in the lab's frame)."""
    def at(p):
        w, a = frames(tuple(p))[:2]
        return f"world {w}, action frame {a}"
    t = max(0.0, d["opening_rad"])
    h = hole("a")["size"]
    L = [f"Tongs {tg} are a true pair: two halves on one rivet {RIVET_X * 1e3:.0f} mm from the tips (rivet now at {at(d['rivet'])}), each half a jaw with a bow and a "
         f"handle that ends in a loop, hole {h[0] * 1e3:.0f} x {h[1] * 1e3:.0f} mm. Moving the two loops apart opens the jaws, moving them together closes them; the rivet "
         f"holds an opening against {ESTIMATED['rivet_friction_nm']:.2f} N m. Loop travel : bow travel = {LOOP_ARM / BOW_ARM:.1f} : 1. Stops: tips together; "
         f"{ESTIMATED['open_max_deg']:.0f} deg between the halves ({bow_inner(OPEN_MAX) * 1e3:.0f} mm clear in the bow).",
         f"Now: {math.degrees(t):.1f} deg open, the bow {d['bow_clear_m'] * 1e3:.1f} mm clear between its bars ({BOW_INNER_CLOSED * 1e3:.1f} mm when closed), the tips "
         f"{d['tip_gap_m'] * 1e3:.1f} mm apart; the bow's middle at {at(d['bow'])}; the loops' holes at {at(d['loop_a'])} and {at(d['loop_b'])}, "
         f"{d['holes_apart_m'] * 1e3:.0f} mm apart ({holes_apart(0.0) * 1e3:.0f} mm when closed). The truth point '{tg}:work' is fixed to one half: it is the bow's "
         "middle only while the tongs are closed.",
         f"{cid} is held by the jaws alone (contact and friction; nothing else holds it): it counts as in the jaws while the tongs are in a hand and each half presses on it "
         f"with at least {JAW_PRESS_N:.1f} N" + ("" if jaws is None else f" (now: {jaws[0]:.1f} N and {jaws[1]:.1f} N)") + ". actuate() moves nothing on these tongs; it "
         f"answers with their opening and those two forces. The tongs count as in the hand while the thumb and one more finger press on them (either half)"
         + (": so now." if held_now else ": not so now.")]
    if zg_mm is not None:
        L.append(f"A crucible is wider toward its rim: with the bow's bars {zg_mm:.0f} mm over its base it hangs in the closed bow.")
    return L


def wrap(sess, tongs, cls=None, plan=None):
    """rua/skills/pick/scene.py and place/scene.py, after the step's tongs episode is made: with a pair, 'in the jaws' is read from contact, actuate moves nothing, the
    text says what the pair is.  Returns the episode; unchanged with the setting off or other tongs.  Never raises."""
    if tongs is None or not on() or getattr(tongs, "error", None) or getattr(tongs, "tg", None) not in STATE["bodies"]:
        return tongs
    try:
        inner, tg, obj = tongs.inner, tongs.tg, tongs.obj
        vpath = str(inner._tool_body_path(obj))
        hist: list = []
        sample0, readout0, facts0 = tongs.sample, tongs.readout, tongs.facts
        dt = float(getattr(getattr(inner, "env", None), "physics_dt", 1.0 / 120.0))

        def read():
            p = press(tg, vpath, dt)
            if p is not None:
                hist.append(p)
                del hist[:-3]
            return [sum(h[i] for h in hist) / len(hist) for i in (0, 1)] if hist else None

        def refresh():
            p = read()
            if p is None:
                return None
            have = obj in (inner.__dict__.get("tongs_hold") or {})
            want = in_jaws(p, inner.held(tg))
            if want and not have:
                inner._tongs_joint_on(tg, obj)
                tongs.events.append({"event": "in the jaws", "press_n": [round(v, 2) for v in p], "env_step": sess.env_steps})
            elif have and not want:
                inner._tongs_joint_off(obj)
                tongs.events.append({"event": "out of the jaws", "press_n": [round(v, 2) for v in p], "env_step": sess.env_steps})
            return p

        def sample():
            if not tongs.error:
                refresh()
            sample0()

        def state():
            d = now(tg)
            p = hist[-1] if hist else None
            return {"opening_deg": round(math.degrees(max(0.0, d["opening_rad"])), 1), "bow_clear_mm": round(d["bow_clear_m"] * 1e3, 1), "tip_gap_mm": round(d["tip_gap_m"] * 1e3, 1),
                    "loops_apart_mm": round(d["holes_apart_m"] * 1e3, 1), "press_n": None if p is None else [round(v, 2) for v in p]}

        def actuate(tool, action):
            if tool != tg:
                return {"status": "refused", "reason": "NOT_THE_TOOL", "message": f"{tool!r} is not a tool of this step (the tongs: {tg})"}
            if action not in ("draw", "release"):
                return {"status": "refused", "reason": "BAD_ACTION", "message": "tongs: 'draw' and 'release' are the actions the tool knows"}
            if not inner.held(tg):
                return {"status": "refused", "reason": "TOOL_NOT_HELD", "message": f"{tg} is not in the hand"}
            refresh()
            st = state()
            inj = obj in (inner.__dict__.get("tongs_hold") or {})
            tongs.events.append({"event": action, "moved": False, "jaws": st, "in_jaws": inj, "env_step": sess.env_steps})
            return {"status": "done", "actuated": False, "in_jaws": inj, "jaws": st,
                    "message": f"these tongs are a true pair: the fingers on the two loops open and close the jaws, actuate moves nothing. Now {st['opening_deg']} deg open, "
                               f"the bow {st['bow_clear_mm']} mm clear; {tongs.cid} is " + ("in the jaws" if inj else "not in the jaws") + "."}

        def readout(r):
            refresh()
            r = readout0(r)
            try:
                r["tongs_pair"] = state()
            except Exception:  # noqa: BLE001
                pass
            return r

        def facts(frames):
            L = list(facts0(frames))
            try:
                d = now(tg)
                o = [float(c) for c in inner.env.scene.env_origins[int(getattr(inner, "env_index", 0))]]
                for k in ("rivet", "bow", "loop_a", "loop_b"):
                    d[k] = [d[k][i] - o[i] for i in range(3)]
                new = sentences(tongs.cid, tg, d, frames, bool(inner.held(tg)), hist[-1] if hist else None, float(tongs.zg) * 1e3)
                L = without_one_piece(L)
                keep = [s for s in L if not s.startswith(("Tongs geometry:", f"actuate(tool '{tg}'"))]
                i = next((k for k, s in enumerate(L) if s.startswith("Tongs geometry:")), len(keep))
                L = keep[:i] + new + keep[i:]
            except Exception as exc:  # noqa: BLE001 - the build's sentences stay, the fault is kept for the record
                sess.__dict__["tongs_hinge_error"] = f"facts: {type(exc).__name__}: {exc}"[:300]
            return L

        tongs.sample, tongs.readout, tongs.facts, tongs.actuate, tongs.no_stroke, tongs.pair_state = sample, readout, facts, actuate, True, state
    except Exception as exc:  # noqa: BLE001
        sess.__dict__["tongs_hinge_error"] = f"{type(exc).__name__}: {exc}"[:300]
    return tongs
