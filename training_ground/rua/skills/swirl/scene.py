"""What the scene sets up when a swirl step starts: the watch that samples the container's path during the episode (the judge reads it); a swirl of a container standing in a clamp has the clamp opened once the hand holds it.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations

from rua.isaac import checks as CH


def begin(sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    # 12-10 (amendment SW): the swirl as the model's own motion
    sc_ = cid or (args[0] if args else None)
    ctx["container"] = sc_
    n_ = CH.scene_name(inner, sc_)
    from rua.skills import _in_hand

    hold = ctx["hold_watch"] = sess.hold_watch = _in_hand.watch(sess, n_, cls="swirl")          # 12-23 (HOST2_HELD_STEADY_ALL): the one reading of "in the hand"
    held0 = bool(inner.held(n_)) if hold is None else hold.had
    p0_, _q0 = inner.pose(n_)
    ctx["collateral"] = CH.snapshot(inner, skip=[n_, f"{n_}_cap"])
    ctx["pre_pos"] = {n_: [float(c) for c in p0_]}
    sess.watch = CH.SwirlWatch(inner, n_, held0, rest_xy=None if held0 else (float(p0_[0]), float(p0_[1])))
    sess.watch.hold = hold
    sess.watch.sample()
    ctx["swirl_watch"] = sess.watch
    if not held0:
        try:
            ctx["clamp"] = sess._clamp_auto("pick", sc_, n_, inner.where(n_)[0])
        except Exception:  # noqa: BLE001
            pass
