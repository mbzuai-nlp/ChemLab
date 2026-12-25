"""What the scene sets up when a place step starts: a place into a decapping clamp (the clamp's own drive closes when the container arrives); how far the item starts from its target (for the progress number); a tweezers item or a furnace step with tongs gets its tool episode.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations

import math
from rua.isaac import checks as CH


def begin(sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    cls = 'place'
    if own and plan.get("to"):
        ctx["clamp"] = sess._clamp_auto("arm", cid, own, plan.get("to"))       # 12-10 CL: a place into a clamp
    if own:
        tgt = CH._target_xyz(inner, cid, plan.get("to"))
        if tgt is not None:
            ctx["place_d0"] = max(1e-3, math.dist(ctx["pre_pos"][own], tgt))
    # 12-13 (amendment TW): a tweezers item (rua/isaac/boat_rua.py)
    sess.boat = sess._boat_start(cls, cid, plan)
    if sess.boat is not None:
        ctx["boat"] = sess.boat
    sess.tongs = sess._tongs_start(cls, cid, plan)  # 12-13 (amendment TG): a furnace step with tongs (rua/isaac/tongs_rua.py)
    if sess.tongs is not None:
        from rua.host2 import furnace_place as _FP     # (HOST2_FURNACE_PLACE_MM above 8 only): the muffle furnace's hearth takes a crucible up to that far off, inside the chamber

        sess.tongs = _FP.wrap(sess, sess.tongs, cls, plan)
        from rua.host2 import tongs_hinge as _TH       # (HOST2_TONGS_HINGE, else unchanged): tongs that are a true pair hold by contact, actuate moves nothing

        sess.tongs = _TH.wrap(sess, sess.tongs, cls, plan)
        from rua.host2 import tongs_tie as _TT         # (HOST2_TONGS_TIE, else unchanged): what the closed jaws hold is tied to the tongs, not to the build's own gripper

        sess.tongs = _TT.wrap(sess, sess.tongs, cls)
        ctx["tongs"] = sess.tongs
    if own:                                                # 12-23: what a judge asks of the whole step, sampled in the body's step loop (both None with their settings off)
        from rua.skills import _in_hand, _spill

        sess.spill_watch = ctx["spill_watch"] = _spill.watch(inner, own, ctx)
        sess.hold_watch = ctx["hold_watch"] = _in_hand.watch(sess, own)
