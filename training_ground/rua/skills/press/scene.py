"""What the scene sets up when a press step starts: the watch that samples the panel's keys during the episode (the judge reads it); a held press tool's tip is what touches the panel.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations

from rua.isaac import checks as CH


def begin(sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    if sess.step.get("gesture"):
        g_ = sess.step["gesture"]
        sess.watch = CH.PressWatch(inner, sess.step.get("instrument"), g_.get("key"), keys=g_.get("keys"),
                                   holds=g_.get("key_holds") or [g_.get("hold_s") or 0.0])   # 12-10 PR: several keys / long press
        sess.watch.end_fn = sess._tool_end_w     # 12-09 WT-2: a held press tool's tip is what touches the panel
        sess.watch.sample()
        ctx["press_watch"] = sess.watch
