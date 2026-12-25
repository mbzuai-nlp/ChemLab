"""What the open step asks a hand to move, for the way finder of a body (rua/bodies/_twohand/around.py): that part gives way to a hand, in the asked sense only;
any other door, drawer, sash, lid or button is an obstacle like everything else in the room.

Before, every hinged or sliding part gave way to a moving hand in every step and either way: a hand sent past an open cupboard door shut it, and one sent to the inner
side of a leaf pushed it shut on the way there."""
from __future__ import annotations

AS_BEFORE = ("valve", "regulator", "knob", "part", "connect", "disconnect")      # steps that turn or pull something whose joint the step does not name: every part gives, either way


def parts(sess):
    """[(the asset's prim path under the env, {names of the links that move}, sense)] - sense +1 / -1: the joint's value has to grow / fall, 0: either way.
    [] = the step asks for no such thing; None = it cannot be told: every part gives way as it can."""
    step = getattr(sess, "step", None) or {}
    cls, g = step.get("verb_class"), step.get("gesture") or {}
    if cls in AS_BEFORE:
        return None
    if cls == "press":
        root, k = _root(sess, step.get("instrument")), {x for x in [*(g.get("keys") or ()), g.get("key")] if x}
        return [(root, k | {x + "_link" for x in k}, 0)] if root and k else None
    if cls != "door":
        return []
    from rua.skills import _reward as RW
    from rua.skills.door import facts as F

    m = F.moving(sess)
    if m is None:
        return None
    _P, _unit, _name, v, goal = m
    if abs(goal - v) < 0.02:                             # it is there: the sense it was asked in at the start
        v = float((getattr(sess, "ctx", None) or {}).get("door_v0", v))
    root, links = RW.part_links(sess.inner, {"mem": getattr(sess, "reward_mem", None) or {}, "lookups": RW._lookups(sess)}, step.get("instrument"), g.get("joint"))
    out = [(root, set(links), 1 if goal > v else -1)]
    lt = getattr(sess, "door_latch", None)
    if lt is not None and getattr(lt, "state", None) == "latched":       # the button that frees the door (rua/skills/door/latch.py)
        b = str(lt.row["button"])
        out.append((root, {b[:-6] if b.endswith("_joint") else b}, 0))
    return out


def _root(sess, iid):
    try:
        p = str(sess.inner.attach_gestures().runner._art(iid).cfg.prim_path)
        return p.split("/env_", 1)[-1].split("/", 1)[-1]
    except Exception:  # noqa: BLE001 - an instrument that is no articulation has no part that moves
        return None
