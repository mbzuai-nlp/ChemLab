"""The analytical balance's upper side rails ride with their side doors, as on the real one.  Setting HOST2_BALANCE_TOP_FRAME=1; default 0 = the asset as shipped.

Mettler Toledo XPR analytical balance (mt_xpr204e).  The asset has a FIXED rail (12 x 6 mm, 165.5 mm long) over each side door, a part of the shield's frame: with a side door
slid back it still crosses the open side, 227 mm over the chamber's floor, and with the top door open too it parts the side opening from the top opening.  A pipette's shaft
that comes in from the side with the roof open meets it (7 of 7 by hand, 8 of 8 in run4), and a wrist passes 7 to 12 mm under it.

The real balance has no fixed rail there.  Its draft shield is three loose glass parts and a roof (reference manual "XPR Essential analytical balances", chapter 4.3.2
"Assembling the balance", printed page 25, steps 3 to 7 with their figures; chapter "Cleaning", printed page 129):
  "Place the side doors (3) into the grooves of the door slides (4) and tilt them up until they engage with the door lever (5). Consider the marks on the bottom frames"
  "Fit the top door (8) along the top frame of the side doors and into the rails of the back wall (9)."
  "Open the top door (1) and pull it all the way back, outside of the rails of the side doors."
A side door is a pane with its own bottom frame and its own top frame; the roof slides ON the side doors' top frames and in rails of the back wall.  The figures show
the shield without any bar from the front panel to the back wall.  So the top frame goes back with its door: an open side is open up to the roof, and with the roof open the
side and the top are one opening.

Here: the two rails leave the fixed frame and become parts of door_left / door_right, same box, same place when the door is shut, same material, a collider as before; they move
with the door.  The parsed description (gestures._urdf: facts, judge, reward, planner) gets the same move.  Nothing else changes: no mass (the doors' masses are written in the
asset), no joint, no limit, the front and rear top bars, the sills (the real "door slides") and the doors' drawn profiles stay.  Articulations of the lab have no collisions
between their own links (chemsim_articulated: enabled_self_collisions=False), so the rail passes the rear top bar's end as the door glass passes the partition.
ESTIMATED, as shipped: the rail's section (12 x 6 mm): the manual gives no size of the top frame.

Not done here, said in a record of the project: the pan (a 90 mm disc 22 mm over the floor; the real SmartGrid pan, 78 x 73 mm, lies about 4 mm over it, and the
235 mm of "usable height" are counted from the pan, so ours has 213 mm) - that moves the pan's seat and every recorded place on it."""
from __future__ import annotations

import os

ENV = "HOST2_BALANCE_TOP_FRAME"
IID = "mt_xpr204e"
FRAME = "draftshield_frame"
RAILS = {"rail_top_left": "door_left", "rail_top_right": "door_right"}        # the frame's part -> the door whose top frame it is
NEW = "host2_top_frame"                                                       # the rail's name under its door
DONE: dict = {}                                                               # prim path of the asset -> {rail: new prim path}
NOT_GRIPS: list = []                                                          # the rails' rows on the doors, as (asset, link, xyz): never a door's grip


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ---------------------------------------------------------------------------------------------------------------- the parsed description (pure)
def _is_top_rail(row) -> bool:
    """A row (xyz, rpy, size) of the frame: one of the two long bars along the doors, at the top."""
    xyz, _rpy, size = row
    return abs(float(xyz[0])) > 0.05 and float(size[1]) > 0.1 and float(xyz[2]) > 0.1


def move_rows(joints, links) -> int:
    """The two top rails' rows from the frame's link to the doors' links, each in its door's own frame (all three links hang on base_link, unturned).  -> rows moved; 0 when
    they are moved already."""
    rows = list(links.get(FRAME) or [])
    mine = [r for r in rows if _is_top_rail(r)]
    if not mine:
        return 0
    if len(mine) != 2 or any(max(abs(float(a)) for a in r[1]) > 1e-9 for r in mine):
        raise RuntimeError(f"balance top frame: {len(mine)} top rails in the description of {IID}, 2 unturned ones wanted")
    f0 = joints[FRAME]["origin"][0]
    for r in mine:
        door = "door_left" if float(r[0][0]) < 0.0 else "door_right"
        d0, rpy = joints[door]["origin"]
        if joints[door]["parent"] != joints[FRAME]["parent"] or max(abs(float(a)) for a in rpy) > 1e-9:
            raise RuntimeError(f"balance top frame: {door} does not hang on the frame's parent, unturned")
        row = (tuple(float(r[0][k]) + float(f0[k]) - float(d0[k]) for k in range(3)), tuple(r[1]), tuple(r[2]))
        links[door] = list(links.get(door) or []) + [row]
        NOT_GRIPS.append((IID, door, tuple(round(c, 6) for c in row[0])))          # the door's grip stays its handle (rua/skills/_facts.py NO_GRIP)
    links[FRAME] = [r for r in rows if not _is_top_rail(r)]
    return len(mine)


def describe() -> int:
    """The move in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(IID)
    n = 0 if links is None else move_rows(joints, links)
    from rua.skills import _facts as F

    F.NO_GRIP.extend(x for x in NOT_GRIPS if x not in F.NO_GRIP)
    return n


# ---------------------------------------------------------------------------------------------------------------- on the stage
def _find(stage, root, name):
    from pxr import Usd

    hit = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == name]
    return hit[0] if hit else None


def repair(stage, root) -> dict:
    """The two rails on the stage: the frame's part is switched off, the same box is made under its door's body (drawn, a collider, the frame's material).  -> {rail: path}.
    A part that is not found raises: the build's own report names it.  Done already: the paths, nothing written."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    got = {}
    for rail, door in RAILS.items():
        body = _find(stage, root, door)
        if body is None or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(f"balance top frame: {root}: no body {door}")
        new = body.GetPath().AppendChild(NEW)
        if stage.GetPrimAtPath(new).IsValid():
            got[rail] = str(new)
            continue
        part = _find(stage, root, f"{IID}__{FRAME}__{rail}")
        if part is None or not part.IsActive():
            raise RuntimeError(f"balance top frame: {root}: no part {rail} in the frame")
        meshes = [p for p in Usd.PrimRange(part, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
        if len(meshes) != 1:
            raise RuntimeError(f"balance top frame: {part.GetPath()}: {len(meshes)} meshes, 1 wanted")
        src = UsdGeom.Mesh(meshes[0])
        xc = UsdGeom.XformCache()
        M = xc.GetLocalToWorldTransform(meshes[0]) * xc.GetLocalToWorldTransform(body).GetInverse()
        P = [Gf.Vec3f(*[float(c) for c in M.Transform(Gf.Vec3d(*[float(c) for c in v]))]) for v in src.GetPointsAttr().Get()]
        lo, hi = np.min(np.array(P), 0), np.max(np.array(P), 0)
        if not (hi[1] - lo[1] > 0.1 and hi[2] - lo[2] < 0.02):
            raise RuntimeError(f"balance top frame: {part.GetPath()}: not a long flat bar ({(hi - lo).round(4).tolist()})")
        m = UsdGeom.Mesh.Define(stage, new)
        m.CreatePointsAttr(Vt.Vec3fArray(P))
        m.CreateFaceVertexCountsAttr(src.GetFaceVertexCountsAttr().Get())
        m.CreateFaceVertexIndicesAttr(src.GetFaceVertexIndicesAttr().Get())
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        if src.GetOrientationAttr().HasAuthoredValue():
            m.CreateOrientationAttr(src.GetOrientationAttr().Get())
        m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(P)))
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)        # a box: its hull is itself
        look = UsdShade.MaterialBindingAPI(part).GetDirectBinding().GetMaterial()
        if look and look.GetPrim().IsValid():
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(look)
        part.SetActive(False)
        m.GetPrim().CreateAttribute("host2:was", Sdf.ValueTypeNames.String).Set(str(part.GetPath()))
        got[rail] = str(new)
    return got


class RepairPart:
    """host2's entry in the build's part list (as balance_repairs.RepairPart): before the parts that copy a collider's final offsets and materials."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1]:
                DONE[str(root)] = repair(stage, str(root))
                n = describe()
                print(f"[host2] balance top frame: {IID}: " + ", ".join(f"{k} -> {v.rsplit('/', 2)[-2]}" for k, v in DONE[str(root)].items()) + f"; {n} rows of the description moved", flush=True)
