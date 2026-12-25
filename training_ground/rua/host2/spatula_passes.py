"""HOST2_SPATULA_PASSES=<solver position passes, 0 = off: the build's 16>: a free spatula or spoon is solved with enough passes to be HELD still between two fingertips.

What was wrong (lab 3, calcination k 79, the long spatula, 9.3 g, nip on its blade at 2.6 N).  While the arm moved at 0.15 m/s, up or down alike, the spatula stood 2.4 to 3.1 deg off upright in fingers that did
not move (0.01 mm) on a palm that did not turn (0.1 deg); when the arm stopped it stood upright again.  At the spoon, 146 mm lower, that is 6 to 8 mm; the reference bottle's neck leaves 6.5 mm less half the
spoon.  So the text's own next move, straight down, put the spoon on the rim and the 16 g bottle over: 3 of 3, and 9 of 9 tries of the policy in which the bottle fell were lost.  With 64 passes: 0.1 to 0.2 deg,
the same move ends with the spoon in the draw place and the bottle standing.
No mass, no friction, no force, no shape, no rule.  Written at the spawn, before the physics starts (a change while the simulator runs makes PhysX read the body anew, at the pose USD has from the start:
light_solver.py; seen here too: the spatula was gone from the hand).

HOST2_SPATULA_PASSES=longspatula:64 (second form): only the long spatula, the one that has to go through a bottle's neck.  With the number on all of them the SHORT one was lost in the first 3 to 10 mm of its
lift where the text's own grip lets the middle finger lie at the micro spatula beside it: 4 of 4 with 64, 0 of 3 with 16 (calcination 146 and 161).  PhysX solves a group of touching bodies with the highest
number among them, so sparing the neighbour alone does not help there; and to give the number to a tool while a hand carries it does not go: the tool left the hand, the bottle went 5.9 m (tried 12-25 06:06, pose
written first as light_bodies.py does)."""
from __future__ import annotations

import os

ENV, ATTR = "HOST2_SPATULA_PASSES", "physxRigidBody:solverPositionIterationCount"
NAMES = ("spatula", "spoon")
SET: list = []


def passes(name=None) -> int:
    """A number: for every one of them; or kind:number,.. (longspatula:64): for that kind alone, 0 for the others.  name None: the highest there is"""
    out = {}
    for part in str(os.environ.get(ENV) or 0).split(","):
        k, _, n = part.strip().rpartition(":")
        try:
            out[k] = max(0, min(255, int(float(n))))
        except ValueError:
            pass
    if name is None:
        return max(out.values(), default=0)
    return next((n for k, n in out.items() if k and f"tool_{k}_" in str(name).lower() + "_"), out.get("", 0))


def on() -> bool:
    return passes() > 0


def is_one(name) -> bool:
    """tool_longspatula_characterization, tool_microspatula_bench, tool_spoon_fume_hood; not a rest that only holds one (tool_spoonrest_..)"""
    n = str(name).lower()
    return "tool_" in n and any(w in n for w in NAMES) and "rest" not in n and "holder" not in n


class PassesPart:
    """host2's entry in the build's part list: on_spawn only"""
    ON_SPAWN_KINDS = ("objects",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        n = passes(str(prim_path).rsplit("/", 1)[-1])
        if not is_one(str(prim_path).rsplit("/", 1)[-1]) or not n:
            return
        import isaaclab.sim as sim_utils

        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            got = set_on(stage, root, n)
            if got:
                SET.append(str(root).rsplit("/", 1)[-1])
                print(f"[host2] spatula passes: {SET[-1]}: {got[0]} -> {got[1]}", flush=True)


def set_on(stage, root, n) -> tuple | None:
    """(before, now) of the free rigid body at or below root; None: there is none, or it is fixed"""
    from pxr import PhysxSchema, Usd, UsdPhysics

    top = stage.GetPrimAtPath(root)
    for p in (Usd.PrimRange(top) if top and top.IsValid() else ()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            k = p.GetAttribute("physics:kinematicEnabled")
            if k and k.Get():
                return None
            a = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
            was = a.GetSolverPositionIterationCountAttr().Get()
            a.CreateSolverPositionIterationCountAttr().Set(max(int(was or 0), n))
            return was, a.GetSolverPositionIterationCountAttr().Get()
    return None
