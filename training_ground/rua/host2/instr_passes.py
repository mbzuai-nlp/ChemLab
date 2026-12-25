"""(HOST2_INSTR_PASSES=<n>, default 0 = as built; tried: 16): things with joints (instruments, cabinets, drawers) are solved with n position passes instead of PhysX's default 32.

What was wrong.  PhysX solves everything that touches as one group, with the largest number of passes any member asks for (PhysX 5.4.1, Simulation, "Solver Iteration Counts"), so the number changes when a
held thing joins or leaves such a group.  Measured on one grip of the Turbiscan vial (hand 8 passes, vial 16, instrument 32; a record of the project): in the physics step at which the vial leaves the
instrument both digits press once with 1.6 to 2.0 times their force.  The knock is there at 16 and at 32, but at 32 the grip lived through 20 of 49, at 16 through 13 of 13.
What changes: physxArticulation:solverPositionIterationCount of every spawned thing with joints except the robot, and only downwards.  No force, friction, offset, drive, joint or shape; loose things (16) and
the hand (8 / 4) stay.  Racks and pads have no joints: nothing changes for them.
12-24: cabinets, fridges and hoods keep their number too (is_furniture): in lab 4 a rack stands on the hood, and with the hood at 16 one of its NMR tubes turned 13 deg in the first 1.7 s of every start."""
import os

ENV = "HOST2_INSTR_PASSES"
POS = "physxArticulation:solverPositionIterationCount"
DEFAULT = 32                             # what Isaac gives a thing with joints when nothing is written
HOODS = ("esco_efa5uduvw", "fume_hood")   # the hoods are in the build's group Equipment
DONE: dict = {}


def passes() -> int:
    try:
        return max(0, min(255, int(os.environ.get(ENV, "0") or 0)))
    except ValueError:
        return 0


def on() -> bool:
    return passes() > 0


def is_furniture(path) -> bool:
    """what other things stand on or in: cabinets, fridges (the build's group Storage) and fume hoods.  They keep the number they have: a loose thing that stands there all day is solved with theirs."""
    n = str(path).rsplit("/", 1)[-1].lower()
    return "_storage_" in n or any(h in n for h in HOODS)


def is_robot(path) -> bool:
    return "robot" in str(path).rsplit("/", 1)[-1].lower()


def lower(stage, root, n) -> dict:
    """{prim path: (before, now)} for the articulation roots at and below root whose number was larger than n"""
    from pxr import Sdf, Usd, UsdPhysics

    out, top = {}, stage.GetPrimAtPath(str(root))
    if not top or not top.IsValid():
        return out
    for p in Usd.PrimRange(top):
        if not p.HasAPI(UsdPhysics.ArticulationRootAPI):
            continue
        a = p.GetAttribute(POS)
        was = a.Get() if a and a.HasAuthoredValue() else DEFAULT
        if was > n:
            (a if a else p.CreateAttribute(POS, Sdf.ValueTypeNames.Int, False)).Set(int(n))
            out[str(p.GetPath())] = (int(was), int(n))
    return out


class RepairPart:
    """host2's entry in the build's part list (as door_repairs.RepairPart)."""
    ON_SPAWN_KINDS = ("articulations",)

    @staticmethod
    def on_spawn(prim_path, cfg, kind, tags):
        import isaaclab.sim as sim_utils

        if not on() or is_robot(prim_path):
            return
        stage = sim_utils.get_current_stage()
        for root in sim_utils.find_matching_prim_paths(prim_path) or [prim_path]:
            if not is_robot(root) and not is_furniture(root):
                got = lower(stage, root, passes())
                DONE.update(got)
                print(f"[host2] passes: {str(root).rsplit('/', 1)[-1]}: " + (", ".join(f"{was} -> {now}" for was, now in got.values()) or "nothing lowered"), flush=True)
