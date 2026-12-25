"""The muffle furnace's flap door with the maker's slim bar.  Setting HOST2_L9_BAR=1; default 0 = the asset as shipped.

nabertherm_l9 (Nabertherm L 9/11/SKM, lab 3).  What the asset has right: the flap is hinged at its lower edge and is pulled down at a round bar on two posts near
its free edge.  What it has wrong: the bar is a tube 32 mm thick and 292 mm long whose back stands 11 mm off the leaf (the asset's own list calls the handle a
"geometry_assumption").  The last links of this body's fingers are 16 to 17.7 mm thick (rua/bodies/unitree_g1d_dex3/finger_ends.json): no finger goes behind the
bar, and it slipped out of the hand in 10 of 16 pulls.

The maker publishes no size of the handle.  MEASURED 12-23 in the photographs of the saved catalogue (Chemistry-Sim/references/manuals/nabertherm_l9/
datasheet__laboratory_catalogue.pdf, pages rendered at 600 dpi; scale = the housing's front over the outer width W of the catalogue's tables, the open flaps by
the door's width so found):
  p. 7  L 3/12, shut, from the front (W 385 mm = 1500 px): door 1186 px = 304 mm wide; bar 588 px = 151 mm long (0.50 of the door), 32 to 34 px = 8.3 to 8.7 mm
        thick; its middle 200 px = 51 mm under the free edge (0.18 of the door's height).
  p. 11 L 9/11/SKM, OUR MODEL, shut, from the front (W 490 mm = 673 px, a small picture): door 512 px = 373 mm wide, 478 px = 348 mm high; bar 257 px = 187 mm
        long (0.50), about 16 px = 11.6 mm thick; its middle 87 px = 63 mm under the free edge (0.18).
  p. 11 L 9/11/SKM, flap open: bar 570 px of the free edge's 1140 px (0.50), about 30 px = 10 mm thick; 35 to 40 px = 11 to 13 mm seen between rim and bar.
  p. 7  L 3/11, flap open: bar 720 px of 1487 px (0.48), 43 px = 8.8 mm thick; 93 px = 19 mm seen between the leaf's front rim and the bar; a post 9 mm thick.
  p. 6  L 3/11, flap open: bar 612 px of about 1017 px (0.60; the one picture that disagrees), 40 px = 12 mm thick; 40 to 45 px = 12 to 13 mm seen; a post 13 mm.
  p. 9  L 9/13, flap open (the reading, mine agrees within the blur): bar 545 px of 1093 px (0.50), 24 to 36 px = 9 to 13 mm thick, 36 px = 13 mm seen.
  The operating manual's figures 1 and 12 show the same slim bar, without a number.  Agent an earlier check measured three of these pictures before (10 to 13 mm thick,
  160 to 215 mm long, 17 to 23 mm free): a record of the project.

Here (every number of the new bar is ESTIMATED from those photographs, +-10 % at best; TO CHECK AGAINST THE REAL FURNACE):
  tube     12 mm thick (read: 8.3 to 12 mm, 10 and 11.6 mm on our model), 190 mm long (read: 187 mm on our model; 0.48 to 0.50 of the door in five of six pictures)
  posts    12 mm thick (read: 9 and 13 mm), their axes 15 mm in from the tube's ends (read: 7 to 19 mm), from inside the leaf to the tube's axis
  behind   22 mm between the leaf's sheet and the tube's back (was 11).  The photographs show 11 to 19 mm between the leaf's front RIM and the tube, seen from
           above: the posts' feet stand further back and are hidden by the rim, so what is seen is the least.  22 mm is the proposal and the one number here
           that leans on the hand: 4 mm more than this body's finger.  The tube's front stands 34 mm out of the leaf (was 43): nothing reaches further out than before.
  NOT changed: the bar's axis stays 260 mm from the hinge line.  The maker's photographs give 0.82 of the door's height (242 mm on our 295 mm leaf; 285 mm on the
           real one, which is 348 mm high by the same pictures); ours lies between.  The leaf itself, the hinge, its axis and limits, the air inlet, the masses
           and the crucibles' seats are not touched.

The collision cylinders, the drawn meshes (which collide too) and the parsed description (gestures._urdf: the step's facts, the judge's grip, the reward) all get
the same shape.  Written before the physics starts; no file of the build or of the asset library changes.  Everything in the door's own frame (origin on the hinge
line, -y out of the leaf, z toward the free edge), m."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_L9_BAR"
IID = "nabertherm_l9"
LINK = "door"
FACE_Y = -0.002                                                        # the leaf's outer sheet (asset: box centre y 0.018, 40 mm thick)
ROOM_WAS_M, ROOM_M = 0.011, 0.022
# name: (centre, radius, length, axis) as shipped -> here
PARTS = {
    "bar": (((0.0, -0.029, 0.26), 0.016, 0.292, 0), ((0.0, -0.030, 0.26), 0.006, 0.190, 0)),
    "post_l": (((-0.128, -0.014, 0.26), 0.009, 0.036, 1), ((-0.080, -0.013, 0.26), 0.006, 0.034, 1)),
    "post_r": (((0.128, -0.014, 0.26), 0.009, 0.036, 1), ((0.080, -0.013, 0.26), 0.006, 0.034, 1)),
}
MESHES = {"bar": "__door_handle", "post_l": "door_handle_mount", "post_r": "door_handle_mount"}      # the drawn part's name has this in it
NEAR_M = 0.004
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def which(centre, new: bool = False) -> str | None:
    """The part's name for a shape by its centre in the door's frame (new: by the centre it has here), None for every other shape of the door."""
    c = np.array(centre, float)
    for n, pair in PARTS.items():
        if float(np.abs(c - np.array(pair[1 if new else 0][0])).max()) <= NEAR_M:
            return n
    return None


def box(part: str, new: bool = True):
    """(lo, hi) of the part's cylinder in the door's frame."""
    c, r, ln, ax = PARTS[part][1 if new else 0]
    h = np.array([r, r, r])
    h[ax] = ln / 2
    return np.array(c) - h, np.array(c) + h


def affine(part: str):
    """(a, b) with new = a * old + b per coordinate: the shipped cylinder's points onto this one's (a round tube stays round: the two cross axes get the same a)."""
    (l0, h0), (l1, h1) = box(part, False), box(part, True)
    a = (h1 - l1) / (h0 - l0)
    return a, l1 - a * l0


def moved_rows(rows) -> tuple:
    """The parsed description's rows ((xyz, rpy, size), a cylinder as (2r, 2r, length) along its own z) of the door with the maker's bar: (rows, how many changed)."""
    out, n = [], 0
    for xyz, rpy, size in rows:
        w = which(xyz)
        if w and abs(float(size[0]) - 2 * PARTS[w][0][1]) < 1e-4:
            c, r, ln, _ax = PARTS[w][1]
            out.append((tuple(c), rpy, (2 * r, 2 * r, ln)))
            n += 1
        else:
            out.append((xyz, rpy, size))
    return out, n


def room_behind(rows) -> float:
    """m between the leaf's sheet and the tube's back, from the description's rows of the door (the tube: the long cylinder laid along x)."""
    back = max(float(xyz[1]) + float(size[0]) / 2 for xyz, rpy, size in rows if abs(abs(float(rpy[1])) - np.pi / 2) < 0.01 and float(size[2]) >= 0.1)
    return round(FACE_Y - back, 4)


def describe() -> int:
    """The change in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike); once."""
    from matterix_tasks.chemlab_embodied import gestures as G

    _joints, links = G._urdf(IID)
    if links is None or LINK not in links:
        return 0
    rows, n = moved_rows(links[LINK])
    links[LINK] = rows
    return n


# ---------------------------------------------------------------- on the stage
def repair(stage, root) -> dict:
    """The bar on the stage: {'shapes': collision shapes set, 'meshes': drawn parts set, 'points': their points}.  A part that is not found raises: the build's
    own report names it.  A second call finds the new shapes and changes nothing ('already')."""
    from pxr import Gf, Usd, UsdGeom, Vt

    frame = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == LINK and p.IsA(UsdGeom.Xformable) and not p.IsA(UsdGeom.Gprim)), None)
    if frame is None:
        raise RuntimeError(f"l9 bar: no part '{LINK}' under {root}")
    shapes, already, meshes, points = 0, 0, 0, 0
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if p.IsA(UsdGeom.Gprim) and p.GetName().startswith(LINK + "__collision_"):
            xc = UsdGeom.XformCache()
            F = xc.GetLocalToWorldTransform(frame).GetInverse()
            M, par = xc.GetLocalToWorldTransform(p) * F, xc.GetLocalToWorldTransform(p.GetParent()) * F
            c = np.array(M.ExtractTranslation())
            w = which(c) or which(c, new=True)
            if w is None:
                continue
            if which(c, new=True) == w and abs(_radius(p, M) - PARTS[w][1][1]) < 0.001:
                already += 1
                continue
            if which(c) != w:
                raise RuntimeError(f"l9 bar: {p.GetPath()}: neither the shipped {w} nor this one")
            c1, r1, ln1, _ax = PARTS[w][1]
            R = Gf.Matrix4d(M.ExtractRotationMatrix().GetOrthonormalized(), Gf.Vec3d(0.0))
            if p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule):
                g = UsdGeom.Cylinder(p) if p.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(p)
                k = "XYZ".index(str(g.GetAxisAttr().Get() or "Z"))
                g.GetRadiusAttr().Set(float(r1))
                g.GetHeightAttr().Set(float(ln1))
                e = [r1, r1, r1]
                e[k] = ln1 / 2
                g.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*[-v for v in e]), Gf.Vec3f(*e)]))
                new = R * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*c1))
            elif p.IsA(UsdGeom.Cube):                                   # a build that made the cylinder a box: the same box round the new tube (its own z along the tube)
                s = float(UsdGeom.Cube(p).GetSizeAttr().Get() or 1.0)
                new = Gf.Matrix4d().SetScale(Gf.Vec3d(2 * r1 / s, 2 * r1 / s, ln1 / s)) * R * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*c1))
            else:
                raise RuntimeError(f"l9 bar: {p.GetPath()}: a {p.GetTypeName()} for the {w}")
            x = UsdGeom.Xformable(p)
            x.ClearXformOpOrder()
            x.AddTransformOp().Set(new * par.GetInverse())
            shapes += 1
    if not shapes and already == len(PARTS):
        return {"shapes": 0, "meshes": 0, "points": 0, "already": True}          # (asked of the stage: it can be made anew)
    for p in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
        if not p.IsA(UsdGeom.Mesh) or "door_handle" not in p.GetName():
            continue
        xc = UsdGeom.XformCache()
        M = xc.GetLocalToWorldTransform(p) * xc.GetLocalToWorldTransform(frame).GetInverse()
        back, m = M.GetInverse(), UsdGeom.Mesh(p)
        P0 = np.array([list(M.Transform(Gf.Vec3d(*[float(c) for c in q]))) for q in m.GetPointsAttr().Get()])
        w = which((P0.min(0) + P0.max(0)) / 2)
        if w is None or MESHES[w] not in p.GetName():
            continue
        a, b = affine(w)
        V = Vt.Vec3fArray([Gf.Vec3f(*[float(c) for c in back.Transform(Gf.Vec3d(*[float(c) for c in a * v + b]))]) for v in P0])
        m.GetPointsAttr().Set(V)
        m.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(V))
        meshes += 1
        points += len(V)
    if shapes != len(PARTS) or meshes != len(PARTS):
        raise RuntimeError(f"l9 bar: {root}: {shapes} of {len(PARTS)} collision shapes, {meshes} of {len(PARTS)} drawn parts")
    return {"shapes": shapes, "meshes": meshes, "points": points}


def _radius(p, M) -> float:
    """The shape's half thickness across its own x, in the door's frame."""
    from pxr import UsdGeom

    sx = float(np.linalg.norm(np.array(M.GetRow3(0))))
    if p.IsA(UsdGeom.Cylinder):
        return float(UsdGeom.Cylinder(p).GetRadiusAttr().Get()) * sx
    if p.IsA(UsdGeom.Capsule):
        return float(UsdGeom.Capsule(p).GetRadiusAttr().Get()) * sx
    if p.IsA(UsdGeom.Cube):
        return float(UsdGeom.Cube(p).GetSizeAttr().Get() or 1.0) * sx / 2
    return 1.0


class BarPart:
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
                print(f"[host2] l9 bar: {root}: tube {int(PARTS['bar'][1][1] * 2e3)} mm thick, {int(PARTS['bar'][1][2] * 1e3)} mm long, {int(ROOM_M * 1e3)} mm behind it: {DONE[str(root)]}, description rows {n}", flush=True)
