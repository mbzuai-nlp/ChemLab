"""The caps of 2 ml vials (0.24 g) are solved with enough iterations to stay between the fingers, but only while they are OFF their container.
Settings HOST2_LIGHT_SOLVER=<position iterations while loose>, 0 = off (PhysX's 16 always); HOST2_LIGHT_MAX_G=<g, default 1>: only caps lighter than that.

What was wrong.  Between two driven fingers PhysX needs many passes until both contacts of a very light body agree.  With 16 a finger stood 2.5 .. 3.8 mm deep in the hard cap of 12 mm at 1 N, the contact
directions turned with it, and the cap was squeezed out when the hand rose.  Measured (lab 1, loose cap on the bench, closed and lifted 40 to 60 mm): 16 passes 0 of 8 lifts kept, 64 0 of 8, 128 4 of 8,
255 8 of 8 and 5 of 5.
Why only while loose.  The number also counts for what the cap is joined to: the same closed 2 ml vial set into the hand by the lab's helper, only its cap's passes changed: 16 10 of 10, 64 6 of 10, 255 3 of 10.
Why only under 1 g.  A form for everything under 25 g made a GL45 cap (15 g) turn its bottle along, a 9 g spatula slip, and lab 4 run 3 to 4 times slower.
What changes: physxRigidBody:solverPositionIterationCount of that one body, when its cap comes off or goes on.  No mass, no friction, no force, no rate, no shape, no rule."""
from __future__ import annotations

import os

ENV, MAX_G = "HOST2_LIGHT_SOLVER", "HOST2_LIGHT_MAX_G"
LIGHT_G = 1.0
ATTR = "physxRigidBody:solverPositionIterationCount"
_CAPS: dict = {}                     # id(env) -> [Cap]


def iterations() -> int:
    try:
        return max(0, min(255, int(os.environ.get(ENV, "0") or 0)))
    except ValueError:
        return 0


def limit_kg() -> float:
    try:
        return 1e-3 * float(os.environ.get(MAX_G) or LIGHT_G)
    except ValueError:
        return 1e-3 * LIGHT_G


def on() -> bool:
    return iterations() > 0


class Cap:
    """One light cap: is_on() -> it sits on its container; write(n) sets its iterations; `was` = the build's own number."""

    def __init__(self, name, is_on, write, was, loose):
        self.name, self.is_on, self.write, self.was, self.loose = name, is_on, write, int(was), max(int(loose), int(was))
        self.now, self.changes = self.was, 0

    def look(self):
        n = self.was if self.is_on() else self.loose
        if n != self.now:
            self.write(n)
            self.now = n
            self.changes += 1


def _light_body(stage, root):
    """-> the free body at / below root under limit_kg(), or None"""
    from pxr import Usd, UsdPhysics

    rp = stage.GetPrimAtPath(root)
    if not rp or not rp.IsValid():
        return None
    for p in Usd.PrimRange(rp):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            fixed, mass = p.GetAttribute("physics:kinematicEnabled"), p.GetAttribute("physics:mass")
            m = float(mass.Get() or 0.0) if mass else 0.0
            return p if 0.0 < m < limit_kg() and not (fixed and fixed.Get()) else None
    return None


def caps_of(env, e=0) -> list:
    from pxr import Sdf

    from . import scene as _SC

    import isaaclab.sim as sim_utils

    stage, out = sim_utils.get_current_stage(), []
    for sem in _SC.semantics_of(env, "ScrewCap"):
        a = getattr(sem, "_cap", None)
        p = _light_body(stage, str(a.cfg.prim_path).replace("env_.*", f"env_{e}")) if a is not None else None
        if p is None:
            continue
        at = p.GetAttribute(ATTR)
        if not at:
            at = p.CreateAttribute(ATTR, Sdf.ValueTypeNames.Int, False)
        out.append(Cap(str(sem.cfg.cap), lambda s=sem: bool(s.on[e]), lambda n, t=at: t.Set(int(n)), at.Get() or 16, iterations()))
    return out


def follow(env, e=0) -> None:
    """Once a lab step (scene.SimProxy._post)."""
    c = _CAPS.get(id(env))
    if c is None:
        _CAPS.clear()
        c = _CAPS[id(env)] = caps_of(env, e) if on() else []
    for x in c:
        x.look()
