"""What the scene sets up when a base step starts: the station asked for and what the hand holds at the start.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations


def begin(sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    # 12-10 (amendment AR): the new classes' start context
    ctx["want_station"] = args[0] if args else (plan.get("to_station") or plan.get("to"))
    try:
        ctx["held0"] = inner.holding()
    except Exception:  # noqa: BLE001
        ctx["held0"] = None
