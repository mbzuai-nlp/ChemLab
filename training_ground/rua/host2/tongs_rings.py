"""The bow tongs' finger loops as rings a finger goes through.  Setting HOST2_TONGS_RINGS=1; default 0 = as before.

Why: the build's MSE LS0174 tongs (assets/mse_ls0174_crucible_tongs.usda, tools_extra_specs.TONGS_MF) have each finger loop as one solid box
57.9 x 35 x 6.5 mm.  A person holds such tongs with a finger through each loop; a hand of the lab's robot could only pinch the two plates from
above and the tongs hung 27 deg tips-down.

What: at the spawn of a free body that has the Cube colliders loop_l and loop_r, each box becomes four bars of the tongs' own bar section
(TONGS_MF bar_m 6.5 mm, the spec's ASSUMPTION) along its outline: the outside stays 57.9 x 35 mm (B of the maker's drawing; the 35 mm width is
the spec's assumption), the hole is 44.9 x 22 mm.  The box's collider is switched off and it is not drawn any more; the bars take its material.
Mass, centre of mass and inertia are authored on the body and stay (0.288 kg).  Written before the physics starts; no file of the build changes.
The rack: 49 mm toward the tips (index()), so that 90 mm of the handles hang free in front of it instead of 41 mm; the tongs lie where they lay.
The last link of the hand's fingers is 17.7 x 26 mm across (rua/bodies/unitree_g1d_dex3/finger_ends.json): it passes the hole with 2 mm a side."""
from __future__ import annotations

import os

ENV = "HOST2_TONGS_RINGS"
LOOPS = ("loop_l", "loop_r")
RACK_SHIFT_M = 0.049          # the rack this far toward the tips: 41 -> 90 mm of handle free between the loops and the rack's front edge, the tongs where they lay
STATS = {"bodies": 0, "names": [], "hole_mm": None}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def index() -> dict:
    """The rack's place in the build's own numbers of this process, before a scene is planned (tools_extra_specs.TONGS_MF_REST: rack_v_m and, so
    that the tongs stay where they lie, grip_overhang_m).  The centre of mass (about 0.24 m from the tip end) stays over the rack: it lies
    62 mm inside the rack's front edge then.  Once per process."""
    from matterix_tasks.chemlab_embodied.assets import tools_extra_specs as XS

    R = XS.TONGS_MF_REST
    if not R.get("_rua_rings"):
        R["rack_v_m"], R["grip_overhang_m"], R["_rua_rings"] = float(R["rack_v_m"]) + RACK_SHIFT_M, float(R["grip_overhang_m"]) + RACK_SHIFT_M, True
    return {"rack_v_m": round(R["rack_v_m"], 4), "grip_overhang_m": round(R["grip_overhang_m"], 4), "free_handle_mm": round(1e3 * (R["grip_overhang_m"] + 0.020), 1)}


def bars(centre, size, bar=None) -> list:
    """[(name, centre, size)] of the four bars along the outline of a box (centre, size) lying in x-y; bar = its section (default: the box's height)."""
    (cx, cy, cz), (lx, ly, lz) = (float(v) for v in centre), (float(v) for v in size)
    b = float(lz if bar is None else bar)
    if lx <= 2 * b or ly <= 2 * b:
        return []
    return [("side_a", (cx, cy - ly / 2 + b / 2, cz), (lx, b, lz)), ("side_b", (cx, cy + ly / 2 - b / 2, cz), (lx, b, lz)),
            ("end_a", (cx - lx / 2 + b / 2, cy, cz), (b, ly - 2 * b, lz)), ("end_b", (cx + lx / 2 - b / 2, cy, cz), (b, ly - 2 * b, lz))]


def ring(stage, prim) -> tuple:
    """One loop box -> four bars beside it (siblings).  -> the hole (x, y) in m, or None when the prim is not such a box."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    if prim.GetTypeName() != "Cube" or not prim.HasAPI(UsdPhysics.CollisionAPI):
        return None
    t, s = prim.GetAttribute("xformOp:translate").Get(), prim.GetAttribute("xformOp:scale").Get()
    k = float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 1.0)
    if t is None or s is None:
        return None
    size = tuple(float(v) * k for v in s)
    got = bars(tuple(float(v) for v in t), size)
    if not got:
        return None
    mat = UsdShade.MaterialBindingAPI(prim).GetDirectBinding("physics").GetMaterial()
    col = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    for name, c, z in got:
        q = prim.GetPath().GetParentPath().AppendChild(f"{prim.GetName()}_{name}")
        if stage.GetPrimAtPath(q).IsValid():
            stage.RemovePrim(q)
        b = UsdGeom.Cube.Define(stage, q)
        b.CreateSizeAttr(1.0)
        b.AddTranslateOp().Set(Gf.Vec3d(*c))
        b.AddScaleOp().Set(Gf.Vec3f(*z))
        if col:
            b.CreateDisplayColorAttr(col)
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        if mat:
            UsdShade.MaterialBindingAPI.Apply(b.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
    UsdGeom.Imageable(prim).MakeInvisible()
    return size[0] - 2 * size[2], size[1] - 2 * size[2]


def loops(stage, root) -> list:
    from pxr import Usd

    r = stage.GetPrimAtPath(root)
    return [p for p in Usd.PrimRange(r) if p.GetName() in LOOPS] if r.IsValid() else []


class RingPart:
    """host2's entry in the build's part list (as prisms.PrismPart)."""
    ON_SPAWN_KINDS = ("objects",)
    ON_SPAWN_LAST = True

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            ps = loops(stage, root)
            if len(ps) != len(LOOPS):
                continue
            holes = [ring(stage, p) for p in ps]
            if all(holes):
                STATS["bodies"] += 1
                STATS["names"].append(str(root).rsplit("/", 1)[-1])
                STATS["hole_mm"] = [round(1e3 * v, 1) for v in holes[0]]
                print(f"[host2] tongs rings: the two finger loops of {STATS['names'][-1]} are rings, hole {STATS['hole_mm']} mm", flush=True)
