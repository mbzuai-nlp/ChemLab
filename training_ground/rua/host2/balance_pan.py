"""The analytical balance's weighing pan at the real one's height in the chamber.  Setting HOST2_BALANCE_PAN=1; default 0 = the asset as shipped.
PREPARED ONLY: not for tonight's version; it goes to the project with the list of what has to be made anew.

Mettler Toledo XPR analytical balance (mt_xpr204e).  The asset's pan is a disc of 90 mm, 4 mm thick, on a post 38 mm wide: its top 22 mm over the chamber's floor, its edge
overhanging 18 mm of air.  A vessel that comes in level meets that edge (38 stops, the crucible's base 0 to 5 mm into the rim), and the height left over the pan is
213 mm.

The real one (reference manual "XPR Essential analytical balances", chapter 9 "Technical data": "Usable height of draft shield 235 mm", "Weighing pan dimensions (W x D)
78 x 73 mm"; drawing 9.3 "Dimensions", printed page 141): the 235 mm are drawn from the PAN's top to the top door; the SmartGrid pan lies low over the base plate, its top
42 mm over the bench (published) and 2 to 4 mm over the base plate (READ OFF the drawing, +-2 mm).

Here: the pan disc is laid on the chamber's floor (its top OVER_FLOOR_M over it: ESTIMATED, the upper end of what the drawing shows, because the asset's disc is 4 mm thick),
the post is taken out, and the seat mt_xpr204e:pan of the slot tables goes down with it: 18 mm.  Stage, parsed description (gestures._urdf: facts, judge, reward, planner) and
slot tables of this process.  The height over the pan becomes 231 mm (the asset's chamber is 235 mm from floor to roof).
NOT changed: the pan's outline (a 90 mm disc; the maker's is 78 x 73 mm: the seat rule HOST2_TRUE_SEATS counts with the disc's radius, a judge's number), the layout index's
work height (read by the layout recipe only), anything of the frozen build or the library."""
from __future__ import annotations

import os

ENV = "HOST2_BALANCE_PAN"
IID = "mt_xpr204e"
KEY = "instrument.mt_xpr204e"                                                 # the asset's key in the slot tables
PAN, POST, FLOOR, SLOT = "pan", "pan_support", "chamber_floor", "pan"
OVER_FLOOR_M = 0.004          # the pan's top over the chamber's floor.  ESTIMATED: 2 to 4 mm read off drawing 9.3 (+-2 mm); 4 = the asset's own disc lying on the floor
DONE: dict = {}                                                               # prim path of the asset -> {"pan_top_m", "down_m"}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ---------------------------------------------------------------------------------------------------------------- the parsed description (pure)
def _top(joints, links, link) -> float:
    """The top of a link's one row in the asset's frame (the links hang on base_link, unturned)."""
    rows = links.get(link) or []
    if len(rows) != 1 or max(abs(float(a)) for a in tuple(rows[0][1]) + tuple(joints[link]["origin"][1])) > 1e-9:
        raise RuntimeError(f"balance pan: link {link} of {IID}: {len(rows)} rows, one unturned row wanted")
    return float(joints[link]["origin"][0][2]) + float(rows[0][0][2]) + 0.5 * float(rows[0][2][2])


def pan_top(joints, links) -> float:
    """Where the pan's top belongs (asset frame, m): OVER_FLOOR_M over the chamber floor's top."""
    return round(_top(joints, links, FLOOR) + OVER_FLOOR_M, 6)


def lower_rows(joints, links) -> float:
    """The pan's link laid down and the post's rows taken out.  -> how far the pan went down (m); 0.0 when it lies there already."""
    want = pan_top(joints, links)
    down = round(_top(joints, links, PAN) - want, 6)
    if down < -1e-6:
        raise RuntimeError(f"balance pan: the pan of {IID} is {-down * 1000:.1f} mm under where it belongs")
    if down > 1e-6:
        (x, y, z), rpy = joints[PAN]["origin"]
        joints[PAN]["origin"] = ((x, y, round(float(z) - down, 6)), rpy)
        links[POST] = []
    return max(down, 0.0)


def describe() -> float:
    """The change in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike)."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, links = G._urdf(IID)
    return 0.0 if links is None else lower_rows(joints, links)


# ---------------------------------------------------------------------------------------------------------------- the slot tables
def lower_slots(tables, top_m) -> list:
    """The seat `pan` of every given slot table at the pan's top; once per row.  -> [(table number, z before, z now)]."""
    done, seen = [], set()
    for i, d in enumerate(tables):
        for r in ((d.get(KEY) or {}).get("slots") or []):
            if r.get("name") == SLOT and id(r) not in seen and not r.get("_host2_pan"):
                seen.add(id(r))
                was = float(r["pos"][2])
                for k in ("pos", "pos_link"):
                    if k in r:
                        r[k] = [r[k][0], r[k][1], round(float(top_m), 6)]
                r["_host2_pan"] = True
                done.append((i, was, r["pos"][2]))
    return done


def index() -> dict:
    """Before a scene is planned: the description and the slot tables of this process (the targets, the judge, the helper and the facts all read these)."""
    from matterix_assets.equipment import chemsim_slots as CS
    from matterix_tasks.chemlab_embodied import crosswalk as X, gestures as G

    down = describe()
    joints, links = G._urdf(IID)
    top = _top(joints, links, PAN)
    return {"pan_top_m": top, "down_m": down, "slots": lower_slots((X._json("chemsim_articulated/slots_index.json"), CS._load(CS.SLOTS_INDEX_PATH)), top)}


# ---------------------------------------------------------------------------------------------------------------- on the stage
def repair(stage, root) -> dict:
    """The pan's part moved down and the post switched off on the stage.  -> {"pan_top_m", "down_m"}.  A part that is not found raises.  Done already: nothing written."""
    import numpy as np
    from pxr import Gf, Usd, UsdGeom

    base = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.GetName() == "base_link"]
    part = {k: stage.GetPrimAtPath(base[0].GetPath().AppendChild(k)) for k in (PAN, POST, FLOOR)} if base else {}        # by path: a post that is switched off is still found
    if not part or not all(v.IsValid() for v in part.values()):
        raise RuntimeError(f"balance pan: {root}: parts found {sorted(k for k, v in part.items() if v.IsValid())}, wanted {sorted((PAN, POST, FLOOR))}")
    xc = UsdGeom.XformCache()
    w = xc.GetLocalToWorldTransform(part[PAN].GetParent()).GetInverse()

    def top(prim):
        z = [(xc.GetLocalToWorldTransform(p) * w).Transform(Gf.Vec3d(*[float(c) for c in v]))[2]
             for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()]
        if not z:
            raise RuntimeError(f"balance pan: {prim.GetPath()}: no mesh")
        return float(np.max(z))
    want = round(top(part[FLOOR]) + OVER_FLOOR_M, 6)
    down = round(top(part[PAN]) - want, 6)
    if down < -1e-5:
        raise RuntimeError(f"balance pan: {part[PAN].GetPath()}: {-down * 1000:.1f} mm under where it belongs")
    if down > 1e-5:
        a = part[PAN].GetAttribute("xformOp:translate")
        t = a.Get()
        a.Set(type(t)(t[0], t[1], t[2] - down))
        part[POST].SetActive(False)
    return {"pan_top_m": want, "down_m": max(down, 0.0)}


class RepairPart:
    """host2's entry in the build's part list (as balance_repairs.RepairPart)."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if IID in str(root).rsplit("/", 1)[-1]:
                DONE[str(root)] = repair(stage, str(root))
                print(f"[host2] balance pan: {IID}: top at {DONE[str(root)]['pan_top_m']:.3f} m of the asset, {DONE[str(root)]['down_m'] * 1000:.0f} mm down, the post out; description {describe() * 1000:.0f} mm more", flush=True)
