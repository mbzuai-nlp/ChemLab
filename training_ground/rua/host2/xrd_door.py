"""The benchtop diffractometer's door handle with room for a finger behind it.  Setting HOST2_XRD_DOOR=1; default 0 = the asset as shipped;
2 = the same handle, and the door is the hand's: its openings and shuttings are verbs (labtask/expand.py HAND_PARTS_WAIT), opened 3 of 3 and shut 3 of 3 by hand on 12-23.

rigaku_miniflex600 (in the lab: rigaku_miniflex600_external_cooling).  What the asset has right: the door is a hinged leaf, hinge on the right, a vertical bar handle on
its left (the photographs in the saved operating guides: the open leaf stands out to the right of the opening, the handle is the bar at the leaf's left edge; the
guides say "pulling on the handle").  What it has wrong: the bar (16 mm thick, 120 mm long) stands with its axis 43 mm off the hinge plane, the leaf's face 16 mm,
so 19 mm of room are left behind it.  A finger does not go behind it: this body's finger is 17.7 mm thick (rua/bodies/unitree_g1d_dex3/finger_ends.json), a gloved
person's first finger about 20 mm; three tries by hand on 12-22 ended at 9 of 69 degrees.  The maker publishes no size of the handle.

Here: the bar 13 mm further off the leaf, its two posts that much longer, so that 32 mm are free behind it.  32 mm is the low end of what handle guides ask
for (30 to 50 mm of clearance all round a handle: the 1983 review of handle design in Human Factors, after a U.S. Army design guide); the lab's other door bars,
which a hand of this body opens, leave 27 mm.  TO CHECK AGAINST THE REAL INSTRUMENT: the handle's stand-off.

The collision boxes, what is drawn and the parsed description (gestures._urdf: the step's facts, the judge's grip, the reward) all get the same change.  Written
before the physics starts; masses, joints and no file of the build change.  Everything in the door's own frame (origin on the hinge, -y out of the leaf), m."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_XRD_DOOR"
IID = "rigaku_miniflex600"
LINK = "door"
ROOM_WAS_M, ROOM_M = 0.019, 0.032
SHIFT_M = round(ROOM_M - ROOM_WAS_M, 4)
BAR = ((-0.505, -0.043, 0.025), (0.016, 0.016, 0.120))                 # centre, size as a box: the bar the hand pulls at
POSTS = (((-0.505, -0.0285, -0.035), (0.012, 0.029, 0.012)), ((-0.505, -0.0285, 0.085), (0.012, 0.029, 0.012)))   # the two posts between leaf and bar
NEAR_M = 0.004
MESH_BOX = ((-0.520, -0.060, -0.048), (-0.490, -0.030, 0.098))         # drawn points of the bar and of the posts' outer ends: they go with the bar
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def hands() -> bool:
    """2: the door is asked of the hand."""
    return os.environ.get(ENV, "0") == "2"


WORD = "rigaku_miniflex600:door"                                       # said among the simulator's covers (host.r_health), as the Parr's vent handle


def which(centre) -> str | None:
    """'bar', 'post' or None for a box by its centre in the door's frame."""
    c = np.array(centre, float)
    if float(np.abs(c - np.array(BAR[0])).max()) <= NEAR_M:
        return "bar"
    if any(float(np.abs(c - np.array(p[0])).max()) <= NEAR_M for p in POSTS):
        return "post"
    return None


def moved(lo, hi, what):
    """The box lo..hi of the bar (all of it SHIFT_M further out) or of a post (its outer end that much further out); what repair() does to a shape, as numbers."""
    lo, hi = np.array(lo, float).copy(), np.array(hi, float).copy()
    lo[1] -= SHIFT_M
    if what == "bar":
        hi[1] -= SHIFT_M
    return lo, hi


def moved_rows(rows) -> tuple:
    """The parsed description's rows ((xyz, rpy, size)) of the door with the handle moved: (rows, how many changed).  A post's row is a
    cylinder along its own z turned onto y (rpy 90 deg about x): its length is size[2]."""
    out, n = [], 0
    for xyz, rpy, size in rows:
        w = which(xyz)
        if w == "bar":
            out.append(((xyz[0], xyz[1] - SHIFT_M, xyz[2]), rpy, size))
            n += 1
        elif w == "post":
            k = 2 if abs(abs(float(rpy[0])) - np.pi / 2) < 0.01 else 1
            s = list(size)
            s[k] = float(s[k]) + SHIFT_M
            out.append(((xyz[0], xyz[1] - SHIFT_M / 2, xyz[2]), rpy, tuple(s)))
            n += 1
        else:
            out.append((xyz, rpy, size))
    return out, n


def describe() -> int:
    """The change in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike); once."""
    from matterix_tasks.chemlab_embodied import gestures as G

    _joints, links = G._urdf(IID + "_external_cooling")
    if links is None:
        _joints, links = G._urdf(IID)
    if links is None or LINK not in links:
        return 0
    rows, n = moved_rows(links[LINK])
    links[LINK] = rows
    return n


def room_behind(rows) -> float:
    """m between the leaf's face and the bar's back, from the description's rows of the door (the leaf: the wide box; the bar: the long thin one off the leaf)."""
    face = min(float(xyz[1]) - float(size[1]) / 2 for xyz, _r, size in rows if float(size[0]) > 0.3)
    bar = max(float(xyz[1]) + float(size[1]) / 2 for xyz, _r, size in rows if abs(float(xyz[0]) - BAR[0][0]) <= NEAR_M and float(size[2]) >= 0.1)
    return round(face - bar, 4)


# ---------------------------------------------------------------- on the stage
def repair(stage, root) -> dict:
    """The handle on the stage: {'shapes': collision shapes moved, 'points': drawn points moved}.  A collision shape of any kind (the build's proxy cube, a
    cylinder) is moved as a whole in the door's frame: the bar SHIFT_M out, a post stretched from its foot on the leaf.  A part that is not found raises: the
    build's own report names it."""
    from pxr import Gf, Usd, UsdGeom, Vt

    frame = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == LINK and p.IsA(UsdGeom.Xformable) and not p.IsA(UsdGeom.Gprim)), None)
    if frame is None:
        raise RuntimeError(f"xrd door: no part '{LINK}' under {root}")
    shapes = points = moved_before = 0
    foot, ln = POSTS[0][0][1] + POSTS[0][1][1] / 2, POSTS[0][1][1]
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if p.IsA(UsdGeom.Gprim) and p.GetName().startswith(LINK + "__collision_"):
            xc = UsdGeom.XformCache()
            F = xc.GetLocalToWorldTransform(frame).GetInverse()
            M, par = xc.GetLocalToWorldTransform(p) * F, xc.GetLocalToWorldTransform(p.GetParent()) * F
            c = np.array(M.ExtractTranslation())
            w = which(c)
            moved_before += int(which(c + np.array([0.0, SHIFT_M, 0.0])) == "bar")
            if w == "bar":
                M = M * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.0, -SHIFT_M, 0.0))
            elif w == "post":
                M = M * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.0, -foot, 0.0)) * Gf.Matrix4d().SetScale(Gf.Vec3d(1.0, (ln + SHIFT_M) / ln, 1.0)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.0, foot, 0.0))
            if w:
                x = UsdGeom.Xformable(p)
                x.ClearXformOpOrder()
                x.AddTransformOp().Set(M * par.GetInverse())
                shapes += 1
    if not shapes and moved_before == 1:
        return {"shapes": 0, "points": 0, "already": True}          # (asked of the stage: it can be made anew)
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if p.IsA(UsdGeom.Mesh) and p.GetName().endswith("__" + LINK):
            xc = UsdGeom.XformCache()
            M = xc.GetLocalToWorldTransform(p) * xc.GetLocalToWorldTransform(frame).GetInverse()
            back, m = M.GetInverse(), UsdGeom.Mesh(p)
            lo, hi = (np.array(v) for v in MESH_BOX)
            V = []
            for q in m.GetPointsAttr().Get():
                v = np.array(M.Transform(Gf.Vec3d(*[float(c) for c in q])))
                if bool(np.all(v >= lo) and np.all(v <= hi)):
                    v = v - np.array([0.0, SHIFT_M, 0.0])
                    points += 1
                V.append(Gf.Vec3f(*[float(c) for c in back.Transform(Gf.Vec3d(*[float(c) for c in v]))]))
            m.GetPointsAttr().Set(Vt.Vec3fArray(V))
            m.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(V)))
    if shapes != 1 + len(POSTS) or not points:
        raise RuntimeError(f"xrd door: {root}: {shapes} of {1 + len(POSTS)} handle shapes, {points} drawn points")
    return {"shapes": shapes, "points": points}


class DoorPart:
    """host2's entry in the build's part list: before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1]:
                DONE[str(root)] = repair(stage, str(root))
                n = describe()
                print(f"[host2] xrd door: {root}: handle {int(SHIFT_M * 1e3)} mm further out, {int(ROOM_M * 1e3)} mm behind the bar: {DONE[str(root)]}, description rows {n}", flush=True)
