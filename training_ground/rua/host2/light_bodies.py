"""a very light vessel with a screw cap (2 mL vial 1.96 g, its cap 0.24 g) is solved with enough passes to be HELD by two driven fingertips; and a fingertip on it resists twisting.
Settings  HOST2_LIGHT_BODY=<position passes, 0 = off: the build's 16>   HOST2_LIGHT_BODY_G=<g, default 3: only a vessel lighter than that, with its cap>
          HOST2_TIP_PATCH_MM=<radius of the contact patch between a fingertip and such a vessel, 0 = off: a point that lets things swing about the line between the tips>

What was wrong (lab 1, by hand).  With 16 passes the pads stand in the vial: 9 mm between them on a 12 mm vial at 3 N, 4 to 5 mm at 5 N; the contact directions turn with it and the vial creeps out sideways,
also when no hand moves it.  With 255 passes on vial AND cap: 10.7 to 11.5 mm between them.
Why once and at the start.  HOST2_LIGHT_SOLVER changes the number while the simulator runs.  PhysX then reads the body anew, with the pose USD has from the start: a closed vial that had been moved
since was flung up to 15 m (3 of 3; 0 of 3 that stood where they began).  Here the USD pose is written first and the number is set once in the life of a simulator.
Why both bodies.  Vial and cap are one thing by a joint: different numbers on the two made a closed vial slip (64 6 of 10, 255 3 of 10).
No mass, no friction coefficient, no force, no shape, no rule.
          HOST2_LIGHT_BODY_WHEN=1 (cause counted by an earlier check): the passes stand only in a step that names such a vessel, or begins with one in a hand; 0 = in every step of the room.
Why.  With 64 on the resting 2 mL vials of lab 1 a loose 20 mL cap slid 25 mm down
out of the fingers on its way to the mouth in 6 of 7 plays (0 of 7 with the build's 16): ester 192, 216 (by whom a rule for 2 g reaches a 17 g vial is a GUESS: PhysX
solves small groups of touching bodies together with the highest number among them).  So such a room is solved as every other one until a step takes up one of these vials.
The number changes at the first lab step of the verb, the pose of vial and cap as they stand written to USD first, for the reason above.
          HOST2_LIGHT_BODY_WHEN=2: as 1, but in a verb the passes stand only when the vessel itself is TAKEN UP: it (or its cap) is the verb's item, or a hand has it at the
          beginning.  Not in a pipetting (its item is a vessel that stays where it stands), and not when it is only where something goes to or comes from.  A helper's call: as 1.
Why.  Shown in lab 1 (an earlier version, contact report of every step): the pipette's tip 2.4 mm over the rim of a resting 2 mL vial, 0.3 mm off its axis, no force between them: in the step in which
the two first count as a pair, the pads' push on the pipette's handle jumps (index 85, 24, 209) and the tip goes 1.5 to 4.2 mm aside; the vial falls at the next push.  Same place and moves: 64 passes: 3 of
3 descents, the build's 16: 0 of 3 (0.1 mm).  This is the GUESS above seen at work: the highest number among bodies that touch is used for all of them, the hand and its tool too."""
from __future__ import annotations

import os

ATTR = "physxRigidBody:solverPositionIterationCount"
_DONE: dict = {}                     # id(env) -> what was set
_WANT = [True]                       # does the step at hand need the passes?  True until a step has been told (a scene opened without steps: as before)


def _num(name, default) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return float(default)


def passes() -> int:
    return max(0, min(255, int(_num("HOST2_LIGHT_BODY", 0))))


def limit_kg() -> float:
    return 1e-3 * _num("HOST2_LIGHT_BODY_G", 3.0)


def patch_m() -> float:
    return 1e-3 * max(0.0, min(10.0, _num("HOST2_TIP_PATCH_MM", 0.0)))


def on() -> bool:
    return passes() > 0 or patch_m() > 0.0


def light(vessel_kg: float, cap_kg: float, most_kg: float) -> bool:
    """both weigh something and together less than the limit"""
    return vessel_kg > 0.0 and cap_kg > 0.0 and vessel_kg + cap_kg < most_kg


def small(ses, name) -> bool:
    """is it one of the very light screw-cap vessels, or the cap of one: as found at the start; before that by the weights the body has read"""
    if not name:
        return False
    v = str(name)[:-4] if str(name).endswith("_cap") else str(name)
    got = next(iter(_DONE.values()), {}).get("names")
    if got:
        return v in got
    m = getattr(ses, "obj_mass", None) or {}
    return light(float(m.get(v, 0.0)), float(m.get(v + "_cap", 0.0)), limit_kg())


def when() -> bool:
    return os.environ.get("HOST2_LIGHT_BODY_WHEN", "0") in ("1", "2")


STAYS = ("pipette",)                 # verbs whose item is not taken up


def named_by(spec) -> list:
    """What of a step says which vessels it has to do with"""
    s = spec or {}
    if os.environ.get("HOST2_LIGHT_BODY_WHEN", "0") == "2" and s.get("verb_class"):
        return [] if s["verb_class"] in STAYS else [s.get("item"), s.get("held")]
    return [{k: s.get(k) for k in ("args", "item", "target", "source", "plan", "held")}]


def before_verb(port, spec):
    """At the beginning of a verb: does it name one of those vessels (or its cap), or does a hand have one?  -> True / False; None: nothing of this is on"""
    if not (when() and passes() > 0):
        return None
    try:
        inner = port._inner()
        con = getattr(inner.scene, "containers", None) or {}
        got, has = port.Q.submit(lambda: (once(inner), _in_hands(port)), timeout=120.0)      # contacts and USD: on the simulation's own thread
        words, todo = set(), named_by(spec)
        while todo:
            v = todo.pop()
            if isinstance(v, str):
                words.update(v.replace(":", " ").replace(",", " ").split())
            elif isinstance(v, dict):
                todo.extend(v.values())
            elif isinstance(v, (list, tuple)):
                todo.extend(v)
        bare = {w[:-4] if w.endswith("_cap") else w for w in words}
        _WANT[0] = bool({con.get(w, w) for w in bare} & got["names"]) or bool(set(has) & got["names"])
        if _WANT[0] and set(has) & got["names"] and got.get("now", passes()) == 0:        # taken up in a step without the passes and still in the hand: it keeps the number it was taken up
            _WANT[0] = False                                                              # with.  A new number on a thing that a hand carries throws it (a bottle 5.9 m, pose written first)
    except Exception as exc:  # noqa: BLE001 -- as without the setting
        _WANT[0] = True
        print(f"[light_bodies] the step's vessels were not read, the passes stand: {type(exc).__name__}: {exc}", flush=True)
    return _WANT[0]


def _in_hands(port) -> list:
    """What the robot's hands have, asked of the body itself: between two verbs inner.held() is the build's own rule for the Franka, which is off here and always says no"""
    from .labtask import assist as AS

    return AS.hands_hold(port) or []


def follow(inner) -> None:
    """Once a lab step: the number that the step at hand needs, on every one of those bodies at once"""
    got = once(inner)
    n = passes() if _WANT[0] or not when() else 0
    if not passes() or n == got.get("now", passes()):
        return
    for p, name, was in got.get("prims", ()):
        x, q = inner.pose(name)
        _write_pose(p, [float(v) for v in x], [float(v) for v in q])
        p.GetAttribute(ATTR).Set(n or was)
    got["now"] = n
    print(f"[light_bodies] {n or 'the build\'s'} passes on {len(got.get('prims', ()))} bodies from this step on", flush=True)


def known(name) -> bool:
    """is it one of those vessels or its cap, as found at the simulator's start"""
    return name in next(iter(_DONE.values()), {}).get("names", ())


def once(inner, e=0) -> dict:
    """At the first lab step of a simulator -> {"names": those vessels and caps, "bodies": n, "shapes": n}"""
    env = inner.env
    got = _DONE.get(id(env))
    if got is None:
        _DONE.clear()
        got = _DONE[id(env)] = {"names": set()}
        got.update(_bodies(inner, e, got["names"]))
        print(f"[light_bodies] {passes()} passes on {got['bodies']} bodies, {1e3 * patch_m():.1f} mm patch on their {got['shapes']} shapes", flush=True)
    return got


def _bodies(inner, e, names) -> dict:
    import isaaclab.sim as sim_utils

    from . import scene as SC

    stage, n, m, prims = sim_utils.get_current_stage(), 0, 0, []
    for sem in SC.semantics_of(inner.env, "ScrewCap"):
        a = getattr(sem, "_cap", None)
        root = str(a.cfg.prim_path).replace("env_.*", f"env_{e}") if a is not None else ""
        if not root.endswith("_cap"):
            continue
        two = [_body(stage, r) for r in (root[:-4], root)]
        if None in two or not light(*(float(p.GetAttribute("physics:mass").Get() or 0.0) for p in two), limit_kg()):
            continue
        for p, name in zip(two, (str(sem.cfg.cap)[:-4], str(sem.cfg.cap))):
            x, q = inner.pose(name)                              # (x, y, z), (x, y, z, w) as it stands now
            _write_pose(p, [float(v) for v in x], [float(v) for v in q])
            if passes():
                prims.append((p, name, int(p.GetAttribute(ATTR).Get() or 16)))
                p.GetAttribute(ATTR).Set(passes())
            n += 1
            names.add(name)
            m += _patch(p) if patch_m() else 0
    return {"bodies": n, "shapes": m, "prims": prims}


def _body(stage, root):
    """the free rigid body at or below root, or None"""
    from pxr import Usd, UsdPhysics

    top = stage.GetPrimAtPath(root)
    for p in (Usd.PrimRange(top) if top and top.IsValid() else ()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            fixed = p.GetAttribute("physics:kinematicEnabled")
            return None if fixed and fixed.Get() else p
    return None


def _write_pose(prim, pos, xyzw) -> None:
    """USD's own pose := where the body stands now"""
    t, o = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
    t.Set(type(t.Get())(*pos))
    o.Set(type(o.Get())(xyzw[3], xyzw[0], xyzw[1], xyzw[2]))


def _patch(body) -> int:
    """What touches one of the body's shapes touches it with a patch (PhysX takes the larger radius of the two shapes): the fingertips there, and nothing changes for any other thing they touch"""
    from pxr import PhysxSchema, Usd, UsdPhysics

    n = 0
    for p in Usd.PrimRange(body):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            a = PhysxSchema.PhysxCollisionAPI.Apply(p)
            a.CreateTorsionalPatchRadiusAttr().Set(patch_m())
            a.CreateMinTorsionalPatchRadiusAttr().Set(patch_m())
            n += 1
    return n
