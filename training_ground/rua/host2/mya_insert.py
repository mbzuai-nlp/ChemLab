"""The Radleys Mya 4's insert for vials as a body (12-23; "the insert 32 mm deep as the maker has it: yes, as an overlay
behind a switch (default 0), all 20 mL vials in the block").  Setting HOST2_MYA_INSERT (default 0 = the lab as it was).

The real thing.  Mya 4 uses single-block inserts of anodised aluminium which slot into the four zones of the Reaction Station and fit the reaction vessels
(Radleys, Mya 4 instructions issue 16, October 2023, 6.10 p. 55); for vials and tubes: RR40426 "Mya Insert for 1 x 24 mm Vials/Tubes x 32 mm Deep"
(p. 56).  A 20 mL headspace vial (22.8 mm across, 75 mm tall) stands 32 mm deep in a 24 mm hole.

What the lab had.  The build's slot rows of the vial zones (slots_index.json, instrument.radleys_mya4: zone_01, zone_02) already name that insert, its
24 mm and its 32 mm.  The body has none: the zone is the bare well, a ring with a 54 mm bore (asset link zone_N_block: r 27 .. 36 mm), open down to the
housing's top.  In the running lab the slot's seat is that floor (z 0.196 of the root link, 25 mm under the ring's top, 20 mm under the worktop's top):
a vial put in stands in the middle of 54 mm of air, 20 mm deep; under a `tip` grip on its cap it fell over to 59 deg.

What is built here, on the spawned copy of the instrument (no file of the build or of the library changes), for every slot of the Mya 4 whose row has
an insert depth and a largest diameter: the insert's wall in the zone's well:
  * N boxes round a hole of the row's diameter, inner faces tangent to the hole, outer corners on the insert's outside (the build's own way for a
    ring: phys1214_cavities), from the well's floor (the housing's own collider, read from the stage) up by the row's depth;
  * one visible mesh of the same shape, in the zone block's own aluminium.
The vial stands on what it stood on, at the height it stood at; the slot, its seat, its hold and every row stay as they are: nothing of what the
instrument reads (stirring, heating) is touched.

ESTIMATES (the maker publishes the hole, not the block): the insert's outside = the asset's bore less 0.5 mm of play (r 26.5 mm); that the insert
stands on the well's floor, so that its top comes 32 mm over the floor (7 mm over the zone ring's top, 12 mm over the worktop).  The maker's drawing
of RR40426 would settle both.

Done by hand 12-23 (G1-D + Dex3-1, solid hands, lab 1 ester task, one episode): the vial lowered
into the hole and let go 5 of 5 once the hand held it upright (0.6 mm of play each side: the hand was moved by what the vial's foot was off, twice),
picked out 4 of 4 with `nip` (thumb and index at 54 mm over the foot, above the insert's top), uncapped in the block 3 of 3 by the way
.  The vial's tilt while a hand worked on it: at most 1.8 deg.  With `tip` the thumb meets the glass first (3 picks failed
so): the insert holds the vial against it, nothing falls.
Lengths in m.  The pure parts are tested without a simulator: rua/tests/test_bodies3_next_1223.py."""
from __future__ import annotations

import math
import os

ENV = "HOST2_MYA_INSERT"
IID, ASSET = "radleys_mya4", "instrument.radleys_mya4"
BORE_R = 0.027                  # the asset's zone bore (zone_N_block.obj: inner radius 27 mm at every height; URDF rings r 27 .. 36 mm)
PLAY = 0.0005                   # ESTIMATE: the insert in the bore
FLOOR_PART = "housing"          # the part whose collider is the well's floor
N_BOX = 16
MATERIAL = "mya4_anodised_aluminium"      # the zone block's own material (its name's start)
DONE: dict = {}


def on() -> bool:
    return os.environ.get(ENV, "0").strip() not in ("", "0")


def rows(slots) -> list:
    """The slot rows an insert is built for: those that name a hole's depth and its largest diameter (the build's own numbers)."""
    return [dict(r) for r in slots or () if isinstance(r, dict) and r.get("insert_depth_m") and r.get("max_diameter_m") and r.get("part") and r.get("kind") == "hole"]


def shape(row, floor_z) -> dict:
    """The insert of one slot row, in the frame of the slot's seat point (z up): floor_z = the well's floor there (below the seat: negative)."""
    r_in, depth = 0.5 * float(row["max_diameter_m"]), float(row["insert_depth_m"])
    r_out = BORE_R - PLAY
    if not (0.0 < r_in < r_out - 0.004):
        raise ValueError(f"mya insert: slot {row.get('name')}: a hole of r {r_in} does not fit an insert of r {r_out}")
    if not (-0.06 < floor_z <= 0.0):
        raise ValueError(f"mya insert: slot {row.get('name')}: the well's floor is {floor_z} m from the seat (looked for: 0 to 60 mm under it)")
    return {"r_in": r_in, "r_out": r_out, "depth": depth, "z_floor": float(floor_z), "z1": float(floor_z) + depth}


def boxes(sh, n=N_BOX) -> list:
    """The wall: n boxes round the hole, in the frame of the seat point (z up).  Each: (centre xyz, half sizes (radial, tangential, axial), angle rad).
    Inner faces tangent to the hole's circle, outer corners on the insert's outside."""
    half = math.pi / n
    thick = sh["r_out"] * math.cos(half) - sh["r_in"]
    width = 2.0 * sh["r_out"] * math.sin(half)
    rc, zc, hz = sh["r_in"] + 0.5 * thick, 0.5 * (sh["z_floor"] + sh["z1"]), 0.5 * (sh["z1"] - sh["z_floor"])
    return [((rc * math.cos(a), rc * math.sin(a), zc), (0.5 * thick, 0.5 * width, hz), a) for a in (2.0 * math.pi * k / n for k in range(n))]


def box_matrix(centre, half, a, at) -> tuple:
    """Row-major 4 x 4 (USD's row vectors) of a unit cube (edge 2, as UsdGeom.Cube size 2 ... the build's proxies are size-1 cubes scaled by the full
    edge): scale = full edges, turned by a about z, at `at` + centre."""
    c, s = math.cos(a), math.sin(a)
    ex, ey, ez = 2.0 * half[0], 2.0 * half[1], 2.0 * half[2]
    return ((ex * c, ex * s, 0.0, 0.0), (-ey * s, ey * c, 0.0, 0.0), (0.0, 0.0, ez, 0.0), (at[0] + centre[0], at[1] + centre[1], at[2] + centre[2], 1.0))


def lathe(sh, n=48) -> tuple:
    """The visible insert in the seat point's frame: (points, face counts, face indices) of a closed ring: outside, top, the hole's wall, underside."""
    prof = [(sh["r_out"], sh["z_floor"]), (sh["r_out"], sh["z1"]), (sh["r_in"], sh["z1"]), (sh["r_in"], sh["z_floor"])]
    pts, cnt, idx = [], [], []
    for k in range(n):
        a = 2.0 * math.pi * k / n
        pts += [(r * math.cos(a), r * math.sin(a), z) for r, z in prof]
    m = len(prof)
    for k in range(n):
        k2 = (k + 1) % n
        for j in range(m):
            j2 = (j + 1) % m
            cnt.append(4)
            idx += [k * m + j, k2 * m + j, k2 * m + j2, k * m + j2]
    return pts, cnt, idx


def build(stage, root, slot_rows) -> dict:
    """The inserts on the stage.  Anything that is not as the shipped asset has it raises: the build's own report names it."""
    from pxr import Gf, Usd, UsdGeom, UsdShade, Vt

    link = f"{root}/Geometry/root"
    prox = stage.GetPrimAtPath(f"{link}/urdf_collision_proxies")
    if not prox or not prox.IsValid():
        raise RuntimeError(f"mya insert: {root}: no collision proxies under the root link")
    fl = stage.GetPrimAtPath(f"{link}/urdf_collision_proxies/{FLOOR_PART}__collision_0000")
    if not fl or not fl.IsValid():
        raise RuntimeError(f"mya insert: {root}: no collider of the {FLOOR_PART}")
    top = float(UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"]).ComputeRelativeBound(fl, stage.GetPrimAtPath(link)).ComputeAlignedRange().GetMax()[2])
    out = {}
    for row in slot_rows:
        part, at = str(row["part"]), tuple(float(c) for c in row.get("pos_link") or row["pos"])
        sh = shape(row, top - at[2])
        block, like = stage.GetPrimAtPath(f"{link}/{part}"), stage.GetPrimAtPath(f"{link}/urdf_collision_proxies/{part}__collision_0000")
        for name, p in ((f"part {part}", block), (f"collider of {part}", like)):
            if not p or not p.IsValid():
                raise RuntimeError(f"mya insert: {root}: no {name}")
            if p.IsInstanceProxy():
                raise RuntimeError(f"mya insert: {root}: the {name} is an instance proxy (cannot be written)")
        tag = part.replace("_block", "") + "_insert"
        if stage.GetPrimAtPath(f"{link}/urdf_collision_proxies/{tag}__collision_0000").IsValid():
            out[row["name"]] = {"already": True}
            continue

        def as_like(q):
            for s in like.GetAppliedSchemas():
                q.AddAppliedSchema(s)
            for a in like.GetAttributes():
                if a.HasAuthoredValue() and not a.GetName().startswith("xformOp") and a.GetName() not in ("radius", "height", "axis", "extent", "size"):
                    q.CreateAttribute(a.GetName(), a.GetTypeName(), a.IsCustom()).Set(a.Get())
            for r in like.GetRelationships():
                if r.HasAuthoredTargets():
                    q.CreateRelationship(r.GetName(), r.IsCustom()).SetTargets(r.GetTargets())

        size = UsdGeom.Cube(like).GetSizeAttr().Get() if like.GetTypeName() == "Cube" else 1.0
        k = float(size or 1.0)
        for i, (c, h, a) in enumerate(boxes(sh)):
            cube = UsdGeom.Cube.Define(stage, f"{link}/urdf_collision_proxies/{tag}__collision_{i:04d}")
            q = cube.GetPrim()
            as_like(q)
            cube.CreateSizeAttr(k)
            cube.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-0.5 * k, -0.5 * k, -0.5 * k), Gf.Vec3f(0.5 * k, 0.5 * k, 0.5 * k)]))
            m = box_matrix(c, tuple(v / k for v in h), a, at)
            UsdGeom.Xformable(q).ClearXformOpOrder()
            UsdGeom.Xformable(q).AddTransformOp().Set(Gf.Matrix4d(*[v for r_ in m for v in r_]))
        # the visible insert, a child of the zone's block (its frame: the block's own origin)
        b0 = UsdGeom.Xformable(block).GetLocalTransformation().ExtractTranslation()
        off = (at[0] - b0[0], at[1] - b0[1], at[2] - b0[2])
        pts, cnt, idx = lathe(sh)
        mesh = UsdGeom.Mesh.Define(stage, f"{link}/{part}/{tag}")
        V = Vt.Vec3fArray([Gf.Vec3f(x + off[0], y + off[1], z + off[2]) for x, y, z in pts])
        mesh.CreatePointsAttr(V)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(cnt))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
        mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(V))
        mesh.CreateSubdivisionSchemeAttr("none")
        mat = next((p for p in Usd.PrimRange(block) if p.GetTypeName() == "Material" and p.GetName().startswith(MATERIAL)), None)
        if mat is not None:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(mat))
        out[row["name"]] = {"part": part, "boxes": N_BOX, "hole_mm": round(2e3 * sh["r_in"], 1), "deep_mm": round(1e3 * sh["depth"], 1), "outside_mm": round(2e3 * sh["r_out"], 1),
                            "floor_under_seat_mm": round(-1e3 * sh["z_floor"], 1), "top_over_seat_mm": round(1e3 * sh["z1"], 1), "material": None if mat is None else mat.GetName()}
    return out


def slot_rows() -> list:
    """The Mya 4's vial slots, from the build's own table (in the host's process)."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    return rows(((X._json("chemsim_articulated/slots_index.json") or {}).get(ASSET) or {}).get("slots"))


class RepairPart:
    """host2's entry in the build's part list (as parr_vent.RepairPart)."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def apply(built):
        return {}

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1]:
                DONE[str(root)] = build(stage, str(root), slot_rows())
                print(f"[host2] mya insert: {root}: {DONE[str(root)]}", flush=True)
