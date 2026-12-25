"""What the scene sets up when a pick step starts: a pick out of a decapping clamp (the clamp's own drive opens once the hand holds the container); a tweezers item or a furnace step with tongs gets its tool episode.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations


def begin(sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    cls = 'pick'
    if own:
        try:
            ctx["clamp"] = sess._clamp_auto("pick", cid, own, inner.where(own)[0])   # 12-10 CL: a pick out of a clamp
        except Exception:  # noqa: BLE001
            pass
    # 12-13 (amendment TW): a tweezers item (rua/isaac/boat_rua.py)
    sess.boat = sess._boat_start(cls, cid, plan)
    if sess.boat is not None:
        ctx["boat"] = sess.boat
    sess.tongs = sess._tongs_start(cls, cid, plan)  # 12-13 (amendment TG): a furnace step with tongs (rua/isaac/tongs_rua.py)
    if sess.tongs is not None:
        from rua.host2 import tongs_hinge as _TH       # (HOST2_TONGS_HINGE, else unchanged): tongs that are a true pair hold by contact, actuate moves nothing

        sess.tongs = _TH.wrap(sess, sess.tongs, cls, plan)
        from rua.host2 import tongs_tie as _TT         # (HOST2_TONGS_TIE, else unchanged): what the closed jaws hold is tied to the tongs, not to the build's own gripper

        sess.tongs = _TT.wrap(sess, sess.tongs, cls)
        ctx["tongs"] = sess.tongs
        if _TT.on() and not getattr(sess.tongs, "error", None):   # HOST2_TONGS_TIE: about 40 calls, twice a plain pick: RUA_TURNS may name these apart ("pick=16,pick_tongs=36"); not named: as pick
            ctx["turns_as"] = "pick_tongs"
    if own:                                                # 12-23: what a judge asks of the whole step, sampled in the body's step loop (both None with their settings off)
        from rua.skills import _in_hand, _spill

        sess.spill_watch = ctx["spill_watch"] = _spill.watch(inner, own, ctx)
        sess.hold_watch = ctx["hold_watch"] = _in_hand.watch(sess, own)
