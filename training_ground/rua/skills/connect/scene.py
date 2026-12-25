"""What the scene sets up when a connect / disconnect step starts: the plug-in tube ends of the step's ports.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations


def _begin(cls, sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    # 12-10 (amendment PL): the plug-in tube ends (rua/isaac/plugin_rua.py)
    from rua.isaac import plugin_rua as PR

    if hasattr(sess, "ad") and hasattr(sess, "bs"):       # a body with hands (rua/host2): the same judge, its two hooks read from the hand interface
        from rua.host2.room import plug2 as P2

        sess.plug = P2.make(sess, cls, args, plan)
    else:
        sess.plug = PR.PlugIn(sess, cls, args, plan)
    ctx["plug"] = sess.plug


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('connect', sess, ctx, cid, own, plan, args)
