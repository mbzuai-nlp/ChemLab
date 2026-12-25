"""The analytical balance's draft shield opens as far as the real one.  Setting HOST2_BALANCE_REPAIR=1; default 0 = the asset as shipped.

Mettler Toledo XPR analytical balance (mt_xpr204e).  The asset's weighing chamber has the real clear sizes (160 mm wide, 150 mm deep, 134 mm at the pan's height, 235 mm from
the base plate to the top door: reference manual "XPR Essential analytical balances", chapter 9.3 "Dimensions", page 141, and the asset's own boxes), but its two side doors and
its top door slide back only 0.109 m: the asset's contract calls that number an "engineering assumption" (XPR204E_DOOR_MAX_M).  The drawing of page 141 shows the opened doors
dashed: they stand wholly behind the chamber, beside and above the rear housing, their rear edge 13 mm short of the housing's rear (162.5 - 13 = 149.5 mm behind the chamber's
rear wall), so a door travels the chamber's whole clear depth, 150 mm, and the side of the chamber is open over all of it.  The manual's setting "Door opening: defines how far
the door opens, 1...100 %" (chapter "Doors") makes that the key's travel too.  With 0.109 m a 41 mm strip of glass stayed in front of the rear part of the pan: a vessel wider
than about 70 mm had no way in with fingers on it.

Here: the three sliding joints get the upper limit 0.150 m, in the stage (before the physics starts) and in the parsed description (gestures._urdf: the step's facts, the judge's
goal, the reward, the helper's "fully open").  No box, no drawn part, no mass and no file of the build changes: the same glass slides further, as on the real instrument.

The instrument's runtime (and the text world, which runs the same runtime) keeps its own door numbers, 0 .. 0.109, its "runtime door travel"; they now stand for 0 .. 0.150 m
of glass: the scene's joint mirror gets the factor 0.150 / 0.109 for these three joints (scale()), so a door key opens the door wholly, a door a hand moved is told back in the
runtime's numbers, and a goal the text world gives for one of these doors ("the top door to 0.109") is the same share of the real travel (goal()).

Not changed here, for the asset library: the asset has no rear housing (the opened doors hang free behind the base, where the real ones
ride beside the weighing cell's tower) and its base is 86 mm high where the drawing has 42 mm under the chamber.

12-23, a setting of its own, HOST2_PX224E_REPAIR=1 (default 0): the Ohaus Pioneer PX224/E (ohaus_px224e, asset folder PX224E).  Its three doors slide 0.109 m in the asset; the maker's
drawing (instruction manual, chapter 9.2, figure 9-1) has the opened doors 138 mm behind the shield.  The same way as above: limits, description, mirror factor, goals.  NOT RUN in a
simulator: no room task has this balance.  The chamber is also 69 mm too deep in the asset (200 mm, drawing 131 mm): that is a change of drawn glass and boxes and is left to the
asset library (upstream.md), no overlay does it."""
from __future__ import annotations

import os

ENV = "HOST2_BALANCE_REPAIR"
ENVS = {"mt_xpr204e": ENV, "ohaus_px224e": "HOST2_PX224E_REPAIR"}          # each instrument its own setting
NAMES = {"ohaus_px224e": ("ohaus_px224e", "PX224E")}                              # how a scene key or an asset path names it, when not by its id alone
REPAIRS = {
    # asset: {joint: (upper limit as shipped, upper limit of the real instrument), m}
    "mt_xpr204e": {"door_left_joint": (0.109, 0.150), "door_right_joint": (0.109, 0.150), "door_top_joint": (0.109, 0.150)},
    "ohaus_px224e": {"door_left_joint": (0.109, 0.138), "door_right_joint": (0.109, 0.138), "door_top_joint": (0.109, 0.138)},
}
DONE: dict = {}                      # prim path of the asset -> {joint: upper limit written}


def on(iid=None) -> bool:
    """Is the repair of this instrument on; without a name: of any."""
    if iid is None:
        return any(os.environ.get(e, "0") == "1" for e in ENVS.values())
    return str(iid) in ENVS and os.environ.get(ENVS[str(iid)], "0") == "1"


def named(iid, text) -> bool:
    return any(a in str(text) for a in NAMES.get(iid, (iid,)))


def travel(iid, joint):
    """The repaired upper limit of a joint, None without a repair."""
    row = REPAIRS.get(str(iid), {}).get(joint) if on(iid) else None
    return None if row is None else float(row[1])


def scale(iid, joint) -> float:
    """Metres of glass per unit of the runtime's door number; 1.0 without a repair."""
    row = REPAIRS.get(str(iid), {}).get(joint) if on(iid) else None
    return 1.0 if row is None else float(row[1]) / float(row[0])


def goal(iid, gest) -> bool:
    """A door step's goal, given in the runtime's numbers, in metres of the real travel (once per step).  -> changed."""
    k = scale(iid if iid in REPAIRS else (gest or {}).get("unit"), (gest or {}).get("joint"))       # (a room may name the instrument by its scene key; the gesture then keeps the name as 'unit')
    if k == 1.0 or gest.get("target") is None or gest.get("_real_travel"):
        return False
    gest["target"], gest["_real_travel"] = round(float(gest["target"]) * k, 4), True
    return True


def verb_row(row) -> bool:
    """A verb's row as the host got it: a door goal of a repaired joint in metres of the real travel, and the step's sentence with that number
    (the row's sentence is what the model reads; the judge reads the row's gesture).  -> changed."""
    g = row.get("gesture")
    if not isinstance(g, dict) or not goal(row.get("instrument"), g):
        return False
    from rua import skills as SK

    row["instruction"] = SK.instruction(row.get("verb_class"), row, row.get("held"), g, row.get("plan")) or row.get("instruction")
    return True


def mirror_cfg(cfg, iid) -> int:
    """The factor in the joint mirror's rows of the asset (BridgedJointSyncCfg.mappings: joint = state * scale + offset), before the mirror is made.  -> rows changed."""
    n = 0
    for sem in list(getattr(cfg, "semantics", None) or []):
        for m in (getattr(sem, "mappings", None) or []) if getattr(sem, "type", "") == "BridgedJointSync" else []:
            row = REPAIRS[iid].get(m.get("joint"))
            if row is not None and m.get("kind", "position") == "position" and not m.get("_real_travel"):
                m["scale"], m["_real_travel"] = float(m.get("scale", 1.0)) * float(row[1]) / float(row[0]), True
                n += 1
    return n


def describe(iid) -> int:
    """The repair in the parsed description of the asset (read once per process, used by facts, reward, judge and planner alike).  -> joints changed."""
    from matterix_tasks.chemlab_embodied import gestures as G

    joints, _links = G._urdf(iid)
    n = 0
    for j in (joints or {}).values():
        row = REPAIRS[iid].get(j.get("name"))
        if row is not None and abs(float(j.get("upper") or 0.0) - row[0]) < 1e-6:
            j["upper"] = float(row[1])
            n += 1
    return n


def repair(stage, root, iid) -> dict:
    """The joints' limits on the stage: {joint: upper}.  A joint that is not found, or has another limit than the shipped one, raises: the build's own report names it."""
    from pxr import Usd, UsdPhysics

    got = {}
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        row = REPAIRS[iid].get(p.GetName())
        if row is None or not p.IsA(UsdPhysics.PrismaticJoint):
            continue
        a = UsdPhysics.PrismaticJoint(p).GetUpperLimitAttr()
        was = float(a.Get())
        if abs(was - row[0]) > 1e-6 and abs(was - row[1]) > 1e-6:
            raise RuntimeError(f"balance repair: {p.GetPath()}: upper limit {was}, the shipped asset has {row[0]}")
        a.Set(float(row[1]))
        got[p.GetName()] = float(row[1])
    if set(got) != set(REPAIRS[iid]):
        raise RuntimeError(f"balance repair: {root}: joints found {sorted(got)}, wanted {sorted(REPAIRS[iid])}")
    return got


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart)."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def apply(built):
        """Once per scene build, before the env is made: the factor in the joint mirror's rows (the instrument's semantics hold them)."""
        n = {}
        for name, cfg in (getattr(built, "articulated_assets", None) or {}).items():
            for iid in REPAIRS:
                if on(iid) and (named(iid, name) or named(iid, getattr(getattr(cfg, "spawn", None), "usd_path", ""))):
                    n[str(name)] = mirror_cfg(cfg, iid)
        print(f"[host2] balance repair: rows of the joint mirror with the factor: {n}", flush=True)
        return n

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            for iid in REPAIRS:
                if on(iid) and named(iid, str(root).rsplit("/", 1)[-1]):
                    DONE[str(root)] = repair(stage, str(root), iid)
                    n = describe(iid)
                    print(f"[host2] balance repair: {iid}: " + ", ".join(f"{k} 0 .. {v:.3f} m" for k, v in DONE[str(root)].items()) + f"; {n} joints of the description", flush=True)
