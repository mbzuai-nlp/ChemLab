"""Covers of instruments made as the real ones are, as the lab is built.  Setting HOST2_COVER_REPAIR: "0" (default) = the assets as shipped, "1" = every one
below, or the instruments' names with commas.

Milestone DMA-80 evo, the clear dust cover over the sample carousel.  The asset has it as a 2 mm pane sunk flush into the hood's front, hinged at the FRONT edge of the hood's curve, with
a 1 mm strip along its lower edge: there is nothing to take hold of or to push at.  The real one (the maker's film go-direct.mp4, 6.6 .. 8.6 s, and the product photograph of the DMA-80 evo;
both kept with the asset's sources) is a sheet bent over the hood's curve that lies ON the hood, laps the opening on three sides and turns about a bar on top of the hood, behind the curve; a
person drags it up with the fingers on its curved corner.  Measured on the photograph (hood 995 px = 0.792 m): it laps the opening by 13 mm below, 6 mm on the left, 10 mm on the right.
Estimated from the film: the hinge 20 mm behind the curve, the sheet 4 mm thick.  Taken away, not on the real one: the two rims beside the opening and the strip.

Parr 4591 (the build's fixed-head form, asset1_variants row 379): opening it lowers the cylinder 0.2 m down and to the front from under the head, but the heater round the cylinder is fixed to
the stand: the cylinder goes through its wall, and shut only 13 mm of it show between the heater and the split ring, so no hand can work it.  The maker's manual (399M, "Fixed Head Vessels"): "Before
opening the vessel lower the heater and swing it well to the side"; the heater rides on a collar of the support rod (drawing on page 21, its lowered place dashed).  Here: the heater, its
element and its bracket go down and to the front with the cylinder that stands in it; a hand works them at the heater's rim.  One motion instead of the manual's two (heater, then cylinder).

Anton Paar Autosorb 6100, the clear screen before the analysis station.  The asset has a framed door 0.31 x 0.53 m that turns INTO the instrument, through its own dewar
(parts of one instrument do not meet each other here); on 12-22 it stopped at 44.5 of 86 deg, pushed by a hand and by the simulator alike.  The real one (the maker's brochure XPAIP031EN, pages 1, 4 and 6) has no such door: a frameless clear shield, a front and two sides
in one piece, hangs under the upper housing round the tubes and ends above the dewar's mouth; it is held by two black brackets and can be taken off (page 6 shows it off).  Here: that shield, 0.31 m
wide, sides 0.12 m deep, from 0.435 to 0.800 m.  12-23 (an earlier check handed the part over): it hangs by its TOP edge and tilts up to the front.  Read from the same brochure: page 4 shows the
two black brackets on one level, left and right under the housing's front edge, and twice the shield hanging from them tilted, its lower edge out to the front, with nothing under it (large picture;
"90+ hour analysis Dewar" detail); page 6 shows it hanging plumb (left unit) and off (right unit).  Two holders on one level leave no upright hinge line; a line through them is level.  So: the hinge
line is the shield's top front edge (z 0.800), the lower edge goes to the front and up, 0 = hanging shut, 1.5 rad = lifted level.  ASSUMED, on no paper we have: that the brackets hold it at every
angle (the pictures show it held at about 15 deg) - taken as the build's own rule for hand-moved parts on a level hinge (phys1214_gravity 'friction': weight on, Coulomb friction 1.25 x the
weight's largest torque) - and that it goes as far as level.  The first form here (turning about its left edge, no hand tried it) is gone.

The collision boxes, what is drawn, the hinge and the parsed description (gestures._urdf: facts, judge, reward) change together.  Written before the physics starts; no file of the build
changes.  Boxes: (middle, turn about x, size) in the frame of the link, m and rad."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_COVER_REPAIR"
DMA = "milestone_dma80"
PARR = "parr_4591"
HEAD_FIXED_M = 0.0002            # HOST2_PARR_HEAD: what is left of the head's way (0 .. 0: a joint of no way is refused by some solvers)
AUTO = "antonpaar_autosorb6100"
KNOWN = (DMA, PARR, AUTO)
DONE: dict = {}                      # prim path of the asset -> what was written

# --- the DMA-80's hood (link main_cover) ------------------------------------------------------------------------------------------------
OPEN_X = (0.058, 0.372)              # the asset's opening, left and right
CURVE = (-0.355, -0.051, 0.057)      # the hood's curve: middle (y, z) and outer radius
BEHIND_M = 0.020                     # the opening and the hinge begin this far behind the curve
THICK_M, GAP_M = 0.004, 0.0005       # the sheet, and the air under it
LAP = (0.006, 0.010, 0.013)          # over the hood: left, right, below
SILL_Z = -0.161                      # lower edge of the opening
SEGMENTS = 9
TOP_M = 0.006                        # the crown of the curve (the flat top behind it lies 2 mm lower)
PMMA = 1180.0                        # kg / m3
HINGE = (0.5 * sum(OPEN_X), CURVE[0] + BEHIND_M, TOP_M + GAP_M + 0.5 * THICK_M)


def on(iid=None, value=None) -> bool:
    """One instrument's repair; without a name: any.  value: what the simulator of this run was started with (its /rua/health "covers", see setting()); None = this process's own setting."""
    if value is not None:
        return bool(str(value)) if iid is None else str(iid) in str(value).split(",")
    v = os.environ.get(ENV, "0").strip()
    if v in ("", "0"):
        return False
    return v == "1" or iid is None or iid in v.split(",")


def setting() -> str:
    """The repairs that are on in this process, as the simulator tells its driver (the driver expands the task the same way)."""
    return ",".join(sorted(k for k in REPAIRS if on(k)))


def sheet() -> list:
    """The cover's boxes in its own frame (origin on the hinge line, middle of the opening)."""
    x0, x1 = OPEN_X[0] - LAP[0] - HINGE[0], OPEN_X[1] + LAP[1] - HINGE[0]
    cx, wx = 0.5 * (x0 + x1), x1 - x0
    cy, cz, r = CURVE[0] - HINGE[1], CURVE[1] - HINGE[2], CURVE[2] + GAP_M + 0.5 * THICK_M
    low = SILL_Z - LAP[2] - HINGE[2]
    out = [((cx, 0.5 * cy, 0.0), 0.0, (wx, -cy, THICK_M))]
    for k in range(SEGMENTS):
        a = (k + 0.5) * 0.5 * math.pi / SEGMENTS            # 0 = the front face, a quarter turn = the top
        out.append(((cx, cy - r * math.cos(a), cz + r * math.sin(a)), -a, (wx, THICK_M, 2.0 * r * math.tan(0.25 * math.pi / SEGMENTS))))
    out.append(((cx, cy - r, 0.5 * (cz + low)), 0.0, (wx, THICK_M, cz - low)))
    return out


def hood(rows) -> list:
    """The hood's boxes with the opening carried on over the curve to the hinge: the full-width ones of the curve become a left and a right one, the top loses its front."""
    from rua.host2.door_repairs import left_over

    out = []
    for c, a, s in rows:
        full = s[0] > OPEN_X[1] - OPEN_X[0] and c[0] - 0.5 * s[0] < OPEN_X[0] and c[0] + 0.5 * s[0] > OPEN_X[1]
        if not full or c[2] < SILL_Z:
            out.append((c, a, s))
        elif abs(a) > 1e-6:
            for lo, hi in ((c[0] - 0.5 * s[0], OPEN_X[0]), (OPEN_X[1], c[0] + 0.5 * s[0])):
                out.append(((0.5 * (lo + hi), c[1], c[2]), a, (hi - lo, s[1], s[2])))
        else:
            c_, h = np.array(c, float), 0.5 * np.array(s, float)
            cut = left_over(c_ - h, c_ + h, (OPEN_X[0], -1.0, -1.0), (OPEN_X[1], HINGE[1], 1.0))
            out += [(tuple(0.5 * (p + q)), 0.0, tuple(q - p)) for p, q in cut]
    return out


LIP = ((0.0, 0.0015, 0.0), 0.0, (0.318, 0.009, 0.006))                         # the opening's lower lip ends with the hood's face (it stood 3 mm out of it, under the sheet)
# under the cover's edge the real hood runs on for 34 mm in one flat face, the white base flush with it (the maker's product photograph); the asset's base panel stands 5 mm proud 8 mm below that edge:
FLUSH = ((-0.5, -0.25, 0.088), (0.5, -0.205, 0.1142))                          # taken out of the base, in the frame of base_link (the hood's face lies at y -0.205, the cover's edge at z 0.122)
PROUD = ("front_base_panel", "base_top_seam")
GONE = ("window_rim_0", "window_rim_1", "dust_handle")
HINGES = {"dust_hinge_0": (0.08, HINGE[1] + 0.003, HINGE[2]), "dust_hinge_1": (0.35, HINGE[1] + 0.003, HINGE[2])}      # on top of the hood, at the sheet's rear edge


# --- the Autosorb's shield (link guard, its origin on the hinge line = the shield's top front edge under the two brackets: x -0.37, y -0.32, z 0.800 of the instrument;
#     the asset's guard_joint stands 0.265 m lower with an upright axis) -----------------------------------------------------------------------
SHIELD_Z, SHIELD_W, SHIELD_D, SHIELD_T = (-0.365, 0.0), 0.310, 0.120, 0.003
SHIELD_UP = 0.265                         # the link's origin goes up by this, to the top edge
SHIELD_AXIS = (-1.0, 0.0, 0.0)            # about this the lower edge goes to the front (-y) and up
SHIELD_HOLD = 1.25                        # friction of the holders / the weight's largest torque: the build's rule for a hand-moved part on a level hinge
FRAME = ("guard_top", "guard_bottom", "guard_side", "guard_handle")


def shield() -> list:
    z, h = 0.5 * sum(SHIELD_Z), SHIELD_Z[1] - SHIELD_Z[0]
    return [((0.5 * SHIELD_W, 0.0, z), 0.0, (SHIELD_W, SHIELD_T, h))] + [((x, 0.5 * SHIELD_D, z), 0.0, (SHIELD_T, SHIELD_D, h)) for x in (0.5 * SHIELD_T, SHIELD_W - 0.5 * SHIELD_T)]


# --- the Parr's heater --------------------------------------------------------------------------------------------------------------------
RIDES = ("heater", "heater_element", "heater_support")                         # links fixed to the stand that go with the cylinder


def flush(rows, at=(0.0, 0.0, 0.0)) -> list:
    """The boxes of a part that stands at `at` in base_link without FLUSH."""
    from rua.host2.door_repairs import left_over

    out = []
    for c, a, s in rows:
        if abs(a) > 1e-6:
            raise ValueError("a turned box in the base's front")
        c = [x + d for x, d in zip(c, at)]
        for lo, hi in left_over([x - 0.5 * h for x, h in zip(c, s)], [x + 0.5 * h for x, h in zip(c, s)], *FLUSH):
            out.append((tuple(0.5 * (x + y) - d for x, y, d in zip(lo, hi, at)), 0.0, tuple(float(y - x) for x, y in zip(lo, hi))))
    return out


def mass_of(rows):
    """(kg, middle of mass, inertia about it on the frame's axes) of the sheet's boxes."""
    m = np.array([PMMA * float(np.prod(s)) for _c, _a, s in rows])
    c = np.array([c for c, _a, _s in rows], float)
    mid = (m[:, None] * c).sum(0) / m.sum()
    J = np.zeros((3, 3))
    for mi, (ci, a, s) in zip(m, rows):
        R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        s2, d = np.square(np.array(s, float)), np.array(ci, float) - mid
        J += R @ np.diag(mi / 12.0 * (s2.sum() - s2)) @ R.T + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return float(m.sum()), mid, J


# ---------------------------------------------------------------- the parsed description
def describe(iid=DMA) -> bool:
    """The repair in the parsed description of the asset (read once per process); once."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(iid)
    if links is None:
        return False
    if iid == DMA and joints["dust_cover"]["origin"][0] != HINGE:
        joints["dust_cover"]["origin"] = (HINGE, (0.0, 0.0, 0.0))
        links["dust_cover"] = _rows(sheet())
        links["main_cover"] = _rows(hood([(c, r[0], s) for c, r, s in links["main_cover"]]))
        links["window_lower_lip"] = _rows([LIP])
        for n in PROUD:
            at, up = [0.0, 0.0, 0.0], n
            while up in joints:                                # where the part stands in base_link
                at, up = [a + b for a, b in zip(at, joints[up]["origin"][0])], joints[up]["parent"]
            links[n] = _rows(flush([(c, r[0], s) for c, r, s in links[n]], at))
        for n in GONE:
            links[n] = []
        for n, at in HINGES.items():
            joints[n]["origin"] = (at, (0.0, 0.0, 0.0))
    if iid == AUTO and tuple(joints["guard"]["axis"]) != SHIELD_AXIS:
        xyz, rpy = joints["guard"]["origin"]
        joints["guard"]["origin"] = ((xyz[0], xyz[1], xyz[2] + SHIELD_UP), rpy)
        joints["guard"]["axis"] = SHIELD_AXIS
        links["guard"] = _rows(shield())
        for n in FRAME:
            links[n] = []
    if iid == PARR:
        at = joints["vessel"]["origin"][0]
        for n in RIDES:
            if joints[n]["parent"] != "vessel":
                xyz, rpy = joints[n]["origin"]
                joints[n].update(parent="vessel", origin=(tuple(a - b for a, b in zip(xyz, at)), rpy))
    return True


def _rows(rows) -> list:
    return [(tuple(float(v) for v in c), (float(a), 0.0, 0.0), tuple(float(v) for v in s)) for c, a, s in rows]


# ---------------------------------------------------------------- on the stage
def _matrix(c, a, s, size=1.0):
    from pxr import Gf

    ca, sa = math.cos(a), math.sin(a)
    d = [float(v) / size for v in s]
    return Gf.Matrix4d(d[0], 0, 0, 0, 0, d[1] * ca, d[1] * sa, 0, 0, -d[2] * sa, d[2] * ca, 0, float(c[0]), float(c[1]), float(c[2]), 1)


def _row_of(prim) -> tuple:
    """(middle, turn about x, size) of a collision cube in its link's frame."""
    from pxr import UsdGeom

    m = np.array(UsdGeom.Xformable(prim).GetLocalTransformation()) * 1.0
    s = np.linalg.norm(m[:3, :3], axis=1) * float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0)
    return tuple(m[3, :3]), math.atan2(m[1, 2], m[1, 1]), tuple(s)


def _cubes(stage, link_prim, name) -> list:
    from pxr import UsdGeom

    h = stage.GetPrimAtPath(link_prim.GetPath().AppendChild("urdf_collision_proxies"))
    return [p for p in h.GetChildren() if p.IsA(UsdGeom.Cube) and p.GetName().startswith(name + "__collision_")]


def write_cubes(stage, link_prim, name, rows) -> int:
    """The link's collision cubes `name` become exactly these boxes: the first ones moved, more made beside them with everything a cube of the asset has, the rest taken away."""
    from pxr import UsdGeom

    old = _cubes(stage, link_prim, name)
    if not old:
        raise RuntimeError(f"cover repair: no collision boxes of {name} under {link_prim.GetPath()}")
    size = float(UsdGeom.Cube(old[0]).GetSizeAttr().Get() or 1.0)
    for i, row in enumerate(rows):
        if i < len(old):
            q = old[i]
        else:
            q = UsdGeom.Cube.Define(stage, old[0].GetParent().GetPath().AppendChild(f"{name}__collision_{i:04d}")).GetPrim()
            for s in old[0].GetAppliedSchemas():
                q.AddAppliedSchema(s)
            for t in old[0].GetAttributes():
                if t.HasAuthoredValue() and not t.GetName().startswith("xformOp"):
                    q.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom()).Set(t.Get())
            for r in old[0].GetRelationships():
                if r.HasAuthoredTargets():
                    q.CreateRelationship(r.GetName()).SetTargets(r.GetTargets())
        x = UsdGeom.Xformable(q)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(_matrix(*row, size))
    for q in old[len(rows):]:
        q.SetActive(False)
    return len(rows)


def write_mesh(stage, link_prim, iid, name, rows) -> int:
    """What is drawn of `name` becomes these boxes (flat faces, the material stays)."""
    from pxr import Gf, UsdGeom, Vt

    for x in link_prim.GetChildren():
        if x.GetName() != f"{iid}__{name}":
            continue
        for p in x.GetChildren():
            if not p.IsA(UsdGeom.Mesh):
                continue
            if not rows:
                x.SetActive(False)
                return 1
            xc, V, F = UsdGeom.XformCache(), [], []
            back = (xc.GetLocalToWorldTransform(p) * xc.GetLocalToWorldTransform(link_prim).GetInverse()).GetInverse()
            for row in rows:
                M = _matrix(*row) * back
                n = len(V)
                V += [Gf.Vec3f(M.Transform(Gf.Vec3d(i - .5, j - .5, k - .5))) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
                F += [n + q for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)) for q in f]
            m = UsdGeom.Mesh(p)
            m.GetPointsAttr().Set(Vt.Vec3fArray(V))
            m.GetFaceVertexCountsAttr().Set(Vt.IntArray([4] * (6 * len(rows))))
            m.GetFaceVertexIndicesAttr().Set(Vt.IntArray(F))
            m.CreateExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(V)))
            m.CreateSubdivisionSchemeAttr().Set("none")
            for a in p.GetAttributes():                    # one normal / picture point per old corner: of no use now
                if a.GetName() == "normals" or a.GetName().startswith("primvars:") and a.GetName() not in ("primvars:displayColor", "primvars:displayOpacity"):
                    a.Block()
            return 1
    raise RuntimeError(f"cover repair: nothing drawn of {name} under {link_prim.GetPath()}")


def _shift(stage, link_prim, iid, name, d):
    """A small part (its boxes and what is drawn) moved by d in its link's frame."""
    from pxr import Gf, UsdGeom

    h = stage.GetPrimAtPath(link_prim.GetPath().AppendChild("urdf_collision_proxies"))
    n = 0
    for p in [q for q in h.GetChildren() if q.GetName().startswith(name + "__collision_")] + [q for q in link_prim.GetChildren() if q.GetName() == f"{iid}__{name}"]:
        x = UsdGeom.Xformable(p)
        M = x.GetLocalTransformation()
        M.SetTranslateOnly(M.ExtractTranslation() + Gf.Vec3d(*[float(v) for v in d]))
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(M)
        n += 1
    return n


def repair_dma(stage, root) -> dict:
    from pxr import Gf, UsdGeom, UsdPhysics

    main = stage.GetPrimAtPath(f"{root}/Geometry/base_link/main_cover")
    dust, joint = stage.GetPrimAtPath(f"{main.GetPath()}/dust_cover"), UsdPhysics.Joint(stage.GetPrimAtPath(f"{root}/Physics/dust_cover_joint"))
    if not main or not dust or not joint:
        raise RuntimeError(f"cover repair: {root} has no main_cover / dust_cover / dust_cover_joint")
    rows = hood([_row_of(p) for p in _cubes(stage, main, "main_cover")])
    got = {"main_cover": write_cubes(stage, main, "main_cover", rows), "dust_cover": write_cubes(stage, dust, "dust_cover", sheet())}
    write_mesh(stage, main, DMA, "main_cover", rows)
    write_mesh(stage, dust, DMA, "dust_cover", sheet())
    lip = (tuple(a + b for a, b in zip((0.215, -0.409, -0.161), LIP[0])), LIP[1], LIP[2])
    write_cubes(stage, main, "window_lower_lip", [lip])
    write_mesh(stage, main, DMA, "window_lower_lip", [lip])
    base = main.GetParent()
    for n in PROUD:
        rows = flush([_row_of(p) for p in _cubes(stage, base, n)])
        got[n] = write_cubes(stage, base, n, rows)
        write_mesh(stage, base, DMA, n, rows)
    for n in GONE:
        at = dust if n == "dust_handle" else main
        for p in _cubes(stage, at, n):
            p.SetActive(False)
        write_mesh(stage, at, DMA, n, [])
    was = (0.215, -0.404, -0.025)
    for n, to in HINGES.items():
        _shift(stage, main, DMA, n, (0.0, to[1] - was[1], to[2] - was[2]))
    x = UsdGeom.Xformable(dust)
    M = x.GetLocalTransformation()
    M.SetTranslateOnly(Gf.Vec3d(*HINGE))
    for op in x.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(type(op.Get())(*HINGE))
            break
    else:
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(M)
    joint.GetLocalPos0Attr().Set(Gf.Vec3f(*HINGE))
    kg, mid, J = mass_of(sheet())
    ma = UsdPhysics.MassAPI.Apply(dust)
    ma.CreateMassAttr().Set(kg)
    ma.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(v) for v in mid]))
    w, V = np.linalg.eigh(J)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1.0
    q = Gf.Matrix3d(*[float(v) for v in V.T.reshape(-1)]).ExtractRotation().GetQuat()
    ma.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(v) for v in w]))
    ma.CreatePrincipalAxesAttr().Set(Gf.Quatf(q))
    got["kg"] = round(kg, 3)
    return got


def _hand_over(stage, src, dst, iid, name) -> tuple:
    """The part `name` of the body src becomes one of the body dst where it is: its collision boxes and what is drawn.  -> (boxes, meshes)"""
    from pxr import Usd, UsdGeom, UsdShade

    xc = UsdGeom.XformCache()
    to = xc.GetLocalToWorldTransform(dst).GetInverse()
    out = [0, 0]

    def copy(p, at, kind):
        q = stage.DefinePrim(at, p.GetTypeName())
        for a in p.GetAppliedSchemas():
            q.AddAppliedSchema(a)
        for t in p.GetAttributes():
            if t.HasAuthoredValue() and not t.GetName().startswith("xformOp"):
                q.CreateAttribute(t.GetName(), t.GetTypeName(), t.IsCustom(), t.GetVariability()).Set(t.Get())
                if t.HasMetadata("interpolation"):
                    q.GetAttribute(t.GetName()).SetMetadata("interpolation", t.GetMetadata("interpolation"))
        UsdGeom.Xformable(q).AddTransformOp().Set(xc.GetLocalToWorldTransform(p) * to)
        out[kind] += 1
        return q
    for p in list(stage.GetPrimAtPath(src.GetPath().AppendChild("urdf_collision_proxies")).GetChildren()):
        if p.GetName().startswith(name + "__collision_"):
            copy(p, dst.GetPath().AppendChild("urdf_collision_proxies").AppendChild(p.GetName()), 0)
            p.SetActive(False)
    drawn = []
    for top in (src.GetPath().AppendChild(name), src.GetPath().AppendChild(f"{iid}__{name}")):
        top = stage.GetPrimAtPath(top)
        drawn += [c for c in Usd.PrimRange(top) if c.IsA(UsdGeom.Mesh)] if top else []
    for p in drawn:
        q = copy(p, dst.GetPath().AppendChild(f"{iid}__{name}__rides_{out[1]}"), 1)
        m = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]                # (its own or its parent's) the material stays where it is; the old mesh is only not drawn any more
        if m:
            UsdShade.MaterialBindingAPI.Apply(q).Bind(m)
        UsdGeom.Imageable(p).MakeInvisible()
    return tuple(out)


def repair_parr(stage, root) -> dict:
    base = stage.GetPrimAtPath(f"{root}/Geometry/base_link")
    vessel, joint = stage.GetPrimAtPath(f"{base.GetPath()}/vessel"), stage.GetPrimAtPath(f"{root}/Physics/vessel_joint")
    if not vessel or not joint or abs(float(joint.GetAttribute("physics:upperLimit").Get()) - 0.2) > 1e-3:
        raise RuntimeError(f"cover repair: {root} is not the fixed-head form (vessel_joint 0 .. 0.2 m)")
    got = {n: _hand_over(stage, base, vessel, PARR, n) for n in RIDES}
    if not all(b and m for b, m in got.values()):
        raise RuntimeError(f"cover repair: parts of the heater not found in {root}: {got}")
    if os.environ.get("HOST2_PARR_HEAD", "0") == "1":
        # a real head sits in its clamp ring on the stand and stays there; in this form only the vessel goes up and down (lid.open = vessel_joint), but the asset's lid_joint (0 .. 120 mm, held by 7 N of friction) stayed
        # free: a hand that let go of a gas line's tube end at the inlet pushed the head up by 11 to 14 mm with its thumb, every time; the port went with it, the tube ends seated on it did not.
        lid = stage.GetPrimAtPath(f"{root}/Physics/lid_joint")
        if not lid or not lid.GetAttribute("physics:upperLimit"):
            raise RuntimeError(f"cover repair: {root} has no lid_joint to hold")
        lid.GetAttribute("physics:upperLimit").Set(HEAD_FIXED_M)
        got["head_fixed_mm"] = 1e3 * HEAD_FIXED_M
    return got


def repair_autosorb(stage, root) -> dict:
    from pxr import Gf, UsdGeom, UsdPhysics

    guard, joint = stage.GetPrimAtPath(f"{root}/Geometry/base_link/guard"), UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{root}/Physics/guard_joint"))
    if not guard:
        guard = next((p for p in stage.Traverse() if p.GetName() == "guard" and str(p.GetPath()).startswith(root + "/")), None)
    if not guard or not joint:
        raise RuntimeError(f"cover repair: {root} has no guard / guard_joint")
    got = {"guard": write_cubes(stage, guard, "guard", shield())}
    write_mesh(stage, guard, AUTO, "guard", shield())
    for n in FRAME:
        for p in _cubes(stage, guard, n):
            p.SetActive(False)
        write_mesh(stage, guard, AUTO, n, [])
    # the hinge: from the upright line at the left edge to the level line along the top front edge (the link's origin goes up with it)
    x = UsdGeom.Xformable(guard)
    M = x.GetLocalTransformation()
    at = M.ExtractTranslation()
    p0 = joint.GetLocalPos0Attr().Get()
    if joint.GetAxisAttr().Get() != "Z" or any(abs(a - b) > 1e-4 for a, b in zip(at, p0)) or any(abs(float(v)) > 1e-6 for q in (joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get())
                                                                                              for v in (q.GetImaginary() if q is not None else ())):
        raise RuntimeError(f"cover repair: guard_joint is not the asset's (axis {joint.GetAxisAttr().Get()}, at {tuple(p0)}, link at {tuple(at)})")
    up = Gf.Vec3d(at[0], at[1], at[2] + SHIELD_UP)
    for op in x.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(type(op.Get())(*up))
            break
    else:
        M.SetTranslateOnly(up)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(M)
    joint.GetLocalPos0Attr().Set(Gf.Vec3f(*[float(v) for v in up]))
    joint.GetAxisAttr().Set("X")
    for a in (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()):
        a.Set(Gf.Quatf(0, 0, 0, 1))                              # half a turn about z: the joint's own x is the bodies' -x (SHIELD_AXIS)
    kg, mid, J = mass_of(shield())
    ma = UsdPhysics.MassAPI.Apply(guard)
    ma.CreateMassAttr().Set(kg)
    ma.CreateCenterOfMassAttr().Set(Gf.Vec3f(*[float(v) for v in mid]))
    w, V = np.linalg.eigh(J)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1.0
    q = Gf.Matrix3d(*[float(v) for v in V.T.reshape(-1)]).ExtractRotation().GetQuat()
    ma.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(v) for v in w]))
    ma.CreatePrincipalAxesAttr().Set(Gf.Quatf(q))
    got.update(kg=round(kg, 3), hinge=[round(float(v), 4) for v in up], axis=list(SHIELD_AXIS))
    return got


def shield_hold() -> dict:
    """The numbers of the shield's holding element, by the rule of the build's table of hand-moved parts (phys1214_gravity.json, element 'friction'): the weight's torque about the hinge
    line over the range, friction = SHIELD_HOLD x its largest value, the joint's inertia as the table's lower bound."""
    kg, mid, J = mass_of(shield())
    lever = [abs(mid[1] * math.cos(t) + mid[2] * math.sin(t)) for t in np.linspace(0.0, 1.5, 151)]      # the middle of mass's level distance from the line at angle t
    load = kg * 9.81 * max(lever)
    inertia = kg * (mid[1] ** 2 + mid[2] ** 2) + float(np.linalg.eigvalsh(J)[0])
    return {"element": "friction", "friction": round(SHIELD_HOLD * load, 5), "dynamic": round(SHIELD_HOLD * load, 5), "unit": "N.m", "type": "revolute", "kind": "cover",
            "link": "/Geometry/base_link/guard", "set_disable_gravity": False, "gravity": "on", "range": [0.0, 1.5], "mass_kg": round(kg, 4), "load": round(load, 5),
            "torque_at_lower": round(kg * 9.81 * lever[0], 5), "torque_at_upper": round(kg * 9.81 * lever[-1], 5), "joint_inertia": round(inertia, 6), "restore_pushed": False,
            "hand_at_edge_N": round((1.0 + SHIELD_HOLD) * load / (SHIELD_Z[1] - SHIELD_Z[0]), 2),
            "evidence": {"element": "assumed (the brochure shows the shield held tilted at about 15 deg)", "friction": "derived", "mass": "PMMA 3 mm, the boxes of shield()"},
            "by": "rua/host2/cover_repairs.py shield_hold"}


def hold() -> dict:
    """The shield's row in the build's table of hand-moved parts, in this process, before a scene is planned: the build's part 'gravity' then gives guard_joint its own actuator group with
    this friction and its stick element (the part needs no file).  Idempotent."""
    from matterix_assets.equipment import chemsim_articulated as CA
    from matterix_tasks.chemlab_embodied import phys1214_gravity as PG

    aid = "instrument." + AUTO
    row = shield_hold()
    e = PG.table().setdefault(aid, {"all_joints": [j["name"] for j in (CA.articulation_entry(aid) or {}).get("joints") or []], "joints": {}})
    e["joints"]["guard_joint"] = row
    return {"guard_joint": {k: row[k] for k in ("friction", "load", "mass_kg", "joint_inertia", "hand_at_edge_N")}, "rows of the asset": sorted(e["joints"])}


REPAIRS = {DMA: repair_dma, PARR: repair_parr, AUTO: repair_autosorb}


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart): before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            for iid, fix in REPAIRS.items():
                if on(iid) and iid in str(root).rsplit("/", 1)[-1] and stage.GetPrimAtPath(str(root)).GetCustomDataByKey("host2_cover") != 1:
                    DONE[str(root)] = fix(stage, str(root))
                    stage.GetPrimAtPath(str(root)).SetCustomDataByKey("host2_cover", 1)
                    describe(iid)
                    print(f"[host2] cover repair: {iid}: {DONE[str(root)]}", flush=True)
