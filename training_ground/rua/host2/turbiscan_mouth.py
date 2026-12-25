"""12-25: the mouth of the Turbiscan's measuring well as wide as the maker's picture shows it.  Setting HOST2_TURBISCAN_MOUTH, default 0 = the instrument as shipped; only with HOST2_TURBISCAN_LID=1.

As shipped (asset library, expansion_batch03/t4_measure/microtrac_turbiscanlab; its inside is our own estimate) the well opens with 54 mm (56 mm in the plate) and its floor lies 8.5 mm under the rim of the 20 mL
vial, whose top stands 18.5 mm under the plate: no posture of a hand gets thumb and finger onto the glass (best of a free search over all seven finger joints: 0.4 mm too little), so a vial
that was put in never came out (PLGA step 309: 0 of 2 by the model, 31 plays by hand only with a made-up cap and knob on the vial).
CITED     the mouth: maker's data sheet "TURBISCAN LAB Stabilitaetsanalysator" p. 1.  The housing's top face (26 x 28 cm, TURBISCAN range brochure, table of dimensions) taken as the known rectangle, the
          mouth is a circle of 86 to 91 mm (outline off the circle by 3 to 7 mm; for 25 to 28 cm by 26 to 28 cm): here 88 mm.  The knob's foot stands at the left rim when the well is open, as here.
ESTIMATE  the floor, 15.5 mm under the vial's rim: the end of the scanned height (the asset's scan head reads up to 206 mm over the foot of the instrument, 55 mm over its lowest place).  No picture or
          drawing of the inside is saved.  The sample of the PLGA task (4.1 mL) stands 9 mm high, far under it.
ESTIMATE  the cover: 94 mm across, it goes 86 mm to the left (as shipped with HOST2_TURBISCAN_LID: 62 mm and 70 mm).  Open, it reaches 3 mm over the housing's left edge and leaves 39 mm on the left of the vial.
NOT changed: the vial's seat, its bore below the floor, what the instrument measures, every rule of the judge.
Behind the wider wall the barcode reader stands 6.5 mm further to the front and the front edge of the upper guide is 4 mm shorter (both inside the housing).
Everything in the housing's frame, m."""
from __future__ import annotations

import math
import os

import numpy as np

ENV, IID, WORD = "HOST2_TURBISCAN_MOUTH", "microtrac_turbiscanlab", "microtrac_turbiscanlab:mouth"
AXIS = (0.0, -0.008)                 # the well's middle
MOUTH, FLOOR, UNDER, TOP = 0.044, 0.206, 0.202, 0.2399
BORE, OUT = 0.0152, 0.0625           # the ring that keeps the vial upright (as shipped), and how far the wall's solid boxes reach: past the corners of the square hole between the plate's boxes
WAY = 0.086
COVER = {"lid_top": ((0.0, 0.0, 0.012), 0.047, 0.003), "lid_grip": ((0.036, 0.0, 0.0235), 0.008, 0.020)}
READER, READER_BACK, GUIDE_FRONT = ("barcode_reader", "reader_mount", "barcode_window"), 0.0065, 0.037


def on(value=None) -> bool:
    """value: the lids the simulator has told (lid_holds.setting()); None = this process's own settings."""
    if value is not None:
        return WORD in str(value).split(",")
    return os.environ.get("HOST2_TURBISCAN_LID", "0") == "1" and os.environ.get(ENV, "0") == "1"


def ring(n, r0, r1, z0, z1) -> list:
    """n solid boxes round the axis: (centre, rpy, size), their inner faces r0 from it, side by side out to r1."""
    w = 2 * r1 * math.tan(math.pi / n)
    return [((AXIS[0] + 0.5 * (r0 + r1) * math.cos(2 * math.pi * i / n), AXIS[1] + 0.5 * (r0 + r1) * math.sin(2 * math.pi * i / n), 0.5 * (z0 + z1)), (0.0, 0.0, 2 * math.pi * i / n), (r1 - r0, w, z1 - z0))
            for i in range(n)]


def box(lo, hi) -> tuple:
    return tuple(0.5 * (a + b) for a, b in zip(lo, hi)), (0.0, 0.0, 0.0), tuple(b - a for a, b in zip(lo, hi))


def spans(row) -> list:
    return [(float(c) - 0.5 * float(s), float(c) + 0.5 * float(s)) for c, s in zip(row[0], row[2])]


def around(row) -> tuple:
    """One of the four boxes of a plate with a square hole round the axis: the same box, its inner edge at the wide mouth's."""
    (x0, x1), (y0, y1), (z0, z1) = spans(row)
    if x1 < AXIS[0]:                                                          # left of the hole, right, before, behind
        x1 = AXIS[0] - MOUTH
    elif x0 > AXIS[0]:
        x0 = AXIS[0] + MOUTH
    else:
        x0, x1 = AXIS[0] - MOUTH, AXIS[0] + MOUTH
        if y1 < AXIS[1]:
            y1 = AXIS[1] - MOUTH
        else:
            y0 = AXIS[1] + MOUTH
    return box((x0, y0, z0), (x1, y1, z1))


def rows(link, old) -> list:
    """The solid boxes of a link with the wide mouth, from those it had [(centre, rpy, size)]; the same number of them in the same order."""
    if link == "sample_entry":
        return ring(len(old), MOUTH, OUT, FLOOR, TOP)
    if link == "thermal_upper":
        return ring(len(old), BORE, MOUTH + 0.002, UNDER, FLOOR)
    if link in ("top_deck", "top_guide"):
        return [around(r) for r in old]
    if link == "thermal_block":                                               # its boxes stand upright, turned about z only
        out = []
        for c, rpy, s in old:
            z0, z1 = c[2] - 0.5 * s[2], min(c[2] + 0.5 * s[2], UNDER)
            out.append(((c[0], c[1], 0.5 * (z0 + z1)), tuple(rpy), (s[0], s[1], z1 - z0)))
        return out
    if link in READER:
        return [((c[0], c[1] - READER_BACK, c[2]), tuple(rpy), tuple(s)) for c, rpy, s in old]
    if link == "guide_top":
        (c, rpy, s), = old
        y1 = c[1] + 0.5 * s[1]
        return [((c[0], 0.5 * (GUIDE_FRONT + y1), c[2]), tuple(rpy), (s[0], y1 - GUIDE_FRONT, s[2]))]
    raise KeyError(link)


LINKS = ("sample_entry", "thermal_upper", "thermal_block", "top_deck", "top_guide", "guide_top") + READER


def moved(link, P) -> np.ndarray:
    """The corners of a link's drawn part with the wide mouth (N x 3)."""
    Q = np.array(P, float)
    d = Q[:, :2] - AXIS
    r = np.hypot(d[:, 0], d[:, 1])
    to = lambda v, a, b, c, e: c + (np.clip(v, a, b) - a) / (b - a) * (e - c)      # noqa: E731
    new = r
    if link == "sample_entry":
        new, Q[:, 2] = to(r, r.min(), r.max(), MOUTH, MOUTH + 0.0035), to(Q[:, 2], Q[:, 2].min(), Q[:, 2].max(), FLOOR, TOP)
    elif link == "thermal_upper":
        new, Q[:, 2] = to(r, r.min(), r.max(), r.min(), MOUTH + 0.002), to(Q[:, 2], Q[:, 2].min(), Q[:, 2].max(), UNDER, FLOOR)
    elif link in ("top_deck", "top_guide"):                                   # the round hole and the rows of corners next to it; the outline (60 mm and more from the axis) stays
        k = r < 0.060
        new = np.where(k, to(r, r.min(), 0.060, MOUTH, 0.060), r)
    elif link == "thermal_block":
        Q[:, 2] = np.minimum(Q[:, 2], UNDER)
    elif link in READER:
        Q[:, 1] -= READER_BACK
    elif link == "guide_top":
        Q[:, 1] = np.maximum(Q[:, 1], GUIDE_FRONT)
    if new is not r:
        Q[:, :2] = AXIS + d * (new / np.maximum(r, 1e-9))[:, None]
    return Q


def describe(links) -> None:
    """In the parsed description of the asset (facts, reward, judge, planner)."""
    for link in LINKS:
        links[link] = rows(link, links[link])


def _put(prim, row, frame) -> None:
    """A collision cube brought to (centre, rpy with only a turn about z, size), given in the frame prim's axes."""
    from pxr import Gf, UsdGeom

    (c, rpy, s), size = row, float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0)
    ca, sa = math.cos(rpy[2]), math.sin(rpy[2])
    k = [v / size for v in s]
    m = Gf.Matrix4d(k[0] * ca, k[0] * sa, 0, 0, -k[1] * sa, k[1] * ca, 0, 0, 0, 0, k[2], 0, c[0], c[1], c[2], 1)
    xc = UsdGeom.XformCache()
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(m * xc.GetLocalToWorldTransform(frame) * xc.GetLocalToWorldTransform(prim.GetParent()).GetInverse())


def repair(stage, root) -> dict:
    """On the stage: what is solid and what is drawn.  A part that is not found raises."""
    from pxr import UsdGeom

    from rua.host2.lid_holds import _points_in, _write

    at, got = f"{root}/Geometry/base_link", {}
    frame = stage.GetPrimAtPath(at)
    for link in LINKS:
        cubes = sorted((p for p in stage.GetPrimAtPath(f"{at}/urdf_collision_proxies").GetAllChildren() if p.IsA(UsdGeom.Cube) and p.GetName().startswith(link + "__collision_")), key=lambda p: p.GetName())
        drawn = stage.GetPrimAtPath(f"{at}/{IID}__{link}/{IID}__{link}")
        if not cubes or not drawn or not drawn.IsA(UsdGeom.Mesh):
            raise RuntimeError(f"Turbiscan mouth: {link} of {root}: {len(cubes)} collision boxes, drawn part {bool(drawn)}")
        for p, row in zip(cubes, rows(link, [_row(p, frame) for p in cubes])):
            _put(p, row, frame)
        P, back = _points_in(drawn, frame)
        _write(drawn, back, moved(link, P))
        got[link] = (len(cubes), len(P))
    return got


def _row(prim, frame) -> tuple:
    """(centre, rpy, size) of a collision cube that stands upright, in the frame prim's axes."""
    from pxr import UsdGeom

    xc = UsdGeom.XformCache()
    M = np.array(xc.GetLocalToWorldTransform(prim) * xc.GetLocalToWorldTransform(frame).GetInverse())
    size = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0)
    s = [float(np.linalg.norm(M[i, :3])) * size for i in range(3)]
    if abs(M[2, 2]) * size < 0.9999 * s[2]:
        raise RuntimeError(f"Turbiscan mouth: {prim.GetPath()} does not stand upright")
    return tuple(float(v) for v in M[3, :3]), (0.0, 0.0, math.atan2(M[0, 1], M[0, 0])), tuple(s)
