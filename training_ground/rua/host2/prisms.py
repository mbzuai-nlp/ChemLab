"""Round shells of the free tools as many-sided prisms (agent "robust").  Setting HOST2_TOOL_PRISMS=1; default 0 = as before.

Why: a USD Cylinder collider becomes a PhysX convex-core cylinder (carb /physics/collisionApproximateCylinders = False).  Its contact
routine does not always come back: ONE physics step ran for more than ten minutes, twice, when the 10 mL pipette's tip had gone into the
thin front panel of the hood's stand (12-22 17:17 and 17:22, slots 18 and 17; replayed with the same pose and velocity: the disc tip_12 alone,
r 8.5 mm h 8.75 mm, against that triangle mesh, is enough, with speculative contacts off as well; without the tip's cylinders the same step
takes 2 ms).  Of the lab's free bodies only the pipettes and the capillary pens have such shapes (16 of 1300).

What: every enabled UsdGeom.Cylinder collider of a spawned free rigid body gets a sibling mesh prism, the same place, height, offsets and
material (the build's own rule and code for cylinders that items stand on, phys1214_cylsupport.replace), convexHull; the cylinder's
collider is switched off and stays drawn.  Sides: as many as keep the edge within SAG_M (0.05 mm) of the round, 16 .. 32.  Mass, inertia
and centre of mass are authored on the body and stay.  Written before the physics starts; no file of the build changes."""
from __future__ import annotations

import math
import os

ENV = "HOST2_TOOL_PRISMS"
SAG_M, N_MIN, N_MAX = 5e-5, 16, 32                 # 32 sides = 64 corners, the hull limit PhysX cooks without dropping any
STATS = {"bodies": 0, "cylinders": 0, "max_sag_mm": 0.0, "names": []}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def sides(r: float) -> int:
    return N_MIN if r <= SAG_M else max(N_MIN, min(N_MAX, math.ceil(math.pi / math.acos(1.0 - SAG_M / float(r)))))


def free_cylinders(stage, root) -> list:
    """The enabled Cylinder colliders under root whose body is free (dynamic): [(prim, radius in the stage)]."""
    from pxr import Usd, UsdGeom, UsdPhysics

    out = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.GetTypeName() != "Cylinder" or not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        e = p.GetAttribute("physics:collisionEnabled")
        if e and e.Get() is False:
            continue
        b = p
        while b and b.IsValid() and not b.HasAPI(UsdPhysics.RigidBodyAPI):
            b = b.GetParent()
        k = b.GetAttribute("physics:kinematicEnabled") if b and b.IsValid() else None
        if b and b.IsValid() and not (k and k.Get()):
            out.append((p, float(UsdGeom.Cylinder(p).GetRadiusAttr().Get())))
    return out


class PrismPart:
    """host2's entry in the build's part list, after every other part (it copies the final offsets and materials)."""
    ON_SPAWN_KINDS = ("objects",)
    ON_SPAWN_LAST = True

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils
        from matterix_tasks.chemlab_embodied import phys1214_cylsupport as CS

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            got = free_cylinders(stage, root)
            for p, r in got:
                STATS["max_sag_mm"] = round(max(STATS["max_sag_mm"], 1e3 * CS.replace(stage, p, sides(r))), 4)
            if got:
                STATS["bodies"] += 1
                STATS["cylinders"] += len(got)
                STATS["names"].append(str(root).rsplit("/", 1)[-1])
                print(f"[host2] prisms: {len(got)} round colliders of {STATS['names'][-1]} are prisms (edge within {STATS['max_sag_mm']} mm)", flush=True)
