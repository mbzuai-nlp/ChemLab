"""What the scene sets up when a pour step starts: the source's recorded fill and the watch that samples the source's tilt and the receiver during the episode (the judge reads it).

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations

from rua.isaac import checks as CH


def begin(sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    from matterix_tasks.chemlab_embodied import pour_check as PC

    from rua.skills import _in_hand, _spill

    _spill.fill_once(plan)                          # 12-23: the solids in the source counted once (HOST2_PICK_SPILL)
    src_c = plan.get("container") or (args[0] if args else None)
    tgt_c = plan.get("target") or (args[1] if len(args) > 1 else None)
    ctx.update(container=src_c, receiver=tgt_c, args=args)
    sn, tn = CH.scene_name(inner, src_c), CH.scene_name(inner, tgt_c)
    ctx["collateral"] = CH.snapshot(inner, skip=[sn, f"{sn}_cap"])
    try:
        ctx["fill0"] = PC.fill_ml(inner, plan, getattr(inner, "world", None), sn, src_c)
    except Exception as exc:  # noqa: BLE001
        ctx["fill0"] = (None, f"fill unknown: {type(exc).__name__}: {exc}"[:200])
    if ctx["fill0"][0] is None and plan.get("src_fill_ml_before") is not None:      # 12-22: solids in it, which this scene's world never held
        ctx["fill0"] = (float(plan["src_fill_ml_before"]), f"{plan.get('src_liquid_basis', 'trace')}: liquid and solids together")
    v0 = ctx["fill0"][0]
    try:                                            # 12-22: what is asked and accepted sets how finely the outflow is followed (judge.PourWatch)
        asked = PC.asked_of(plan, args, v0, getattr(inner, "world", None), src_c) if v0 is not None else None
        sess.watch = CH.PourWatch(inner, sn, tn, v0, asked)
    except Exception:  # noqa: BLE001 - no shape or no amount to go by: the coarse step, and the read-out says what is missing
        sess.watch = CH.PourWatch(inner, sn, tn)
    sess.hold_watch = ctx["hold_watch"] = _in_hand.watch(sess, sn, cls="pour")          # 12-23 (HOST2_HELD_STEADY_ALL)
    sess.watch.sample()
    ctx["pour_watch"] = sess.watch
    from rua.host2 import syringe_plunger as SPL            # (HOST2_SYRINGE_PLUNGER; nothing without such a syringe as the source): a syringe is emptied by its plunger, not by leaning

    SPL.pour_begin(sess, ctx, sn, tn, plan)
