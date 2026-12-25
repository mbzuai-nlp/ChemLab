"""What the scene sets up when a valve / regulator step starts: which part of the cylinder head the step turns, in which sense, and its joint value at the start.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations


def valve_sense(cls: str, args: list) -> int:
    """+1 = the part's joint up (valve: open, counter-clockwise from above; regulator: outlet pressure up), -1 = down.  regulator: a
    setting of 0 (backed off) is down, any other setting up (the scripted act turns the knob up a quarter turn for every setting)."""
    a = [str(x).lower() for x in args[1:]]
    if cls == "valve":
        return -1 if any(x in ("close", "closed", "shut", "off") for x in a) else 1
    import re

    for x in a:
        m = re.match(r"^\s*([0-9.]+)", x)
        if m:
            return 1 if float(m.group(1)) > 0 else -1
    return -1 if any(x in ("off", "0", "back", "backoff") for x in a) else 1


def _begin(cls, sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    if args:
        from matterix_tasks.chemlab_embodied import cyl_valve_head as CVH

        part = "handwheel" if cls == "valve" else "knob"
        ctx.update(cylinder=args[0], part=part, sense=valve_sense(cls, args))
        ctx["joint0"] = CVH.joint_value(inner, args[0], part)


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('valve', sess, ctx, cid, own, plan, args)
