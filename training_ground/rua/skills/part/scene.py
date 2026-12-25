"""What the scene sets up when a part / knob step starts: the joint's value at the start, and the instrument's own mirror of the part is released so the hand can move it.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations


def _begin(cls, sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    if sess.step.get("gesture"):
        ctx["door_v0"] = inner.attach_gestures().runner.joint_value(sess.step.get("instrument"), sess.step["gesture"].get("joint"))
    if sess.step.get("gesture"):
        ctx["mirror_released"] = sess._mirror_release(sess.step.get("instrument"), sess.step["gesture"])


def begin(sess, ctx, cid, own, plan, args) -> None:
    _begin('part', sess, ctx, cid, own, plan, args)
