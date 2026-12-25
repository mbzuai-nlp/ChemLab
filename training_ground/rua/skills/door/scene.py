"""What the scene sets up when a door step starts: the joint's value at the start, the instrument's own mirror of the part is released so the hand can
move it, and a door that a push button opens gets its latch and spring for the step (latch.py; setting HOST2_DOOR_LATCH).
12-23 (setting HOST2_PART_RIDERS, riders.py): what the lab holds in a slot on the part that is moved goes with it and is taken out of the comparison of the
other containers while it stays held there.

begin(sess, ctx, cid, own, plan, args): sess = the primitives' session of this step (rua.isaac.primitives.RuaSession, main thread),
ctx = the step's start context the judge will read (already holds container, plan, gesture, instrument, the collateral baseline and
the own container's start position), cid / own = the step's own container (chemlab id / scene name, or None), plan = chemlab's
resolved plan, args = the command's positional arguments.  (12-17: moved here from RuaSession._start, statement for statement.)"""
from __future__ import annotations

import os


def begin(sess, ctx, cid, own, plan, args) -> None:
    inner = sess.inner
    if sess.step.get("gesture"):                    # a goal in the runtime's door numbers -> metres of the real travel (balance_repairs.py)
        from rua.host2 import balance_repairs as BR

        for g in (sess.step["gesture"], ctx.get("gesture")):
            if isinstance(g, dict):
                BR.goal(sess.step.get("instrument"), g)
    if sess.step.get("gesture"):
        ctx["door_v0"] = inner.attach_gestures().runner.joint_value(sess.step.get("instrument"), sess.step["gesture"].get("joint"))
        ctx["door_seen"] = {}                       # 12-22: judge.moved_open keeps the value nearest to shut here
    if sess.step.get("gesture"):
        ctx["mirror_released"] = sess._mirror_release(sess.step.get("instrument"), sess.step["gesture"])
        from . import riders as _RD                 # what the lab holds in the part goes with it (riders.py; setting HOST2_PART_RIDERS)

        _RD.begin(inner, ctx, sess.step.get("instrument"), sess.step["gesture"].get("joint"))
        if os.environ.get("HOST2_DOOR_LATCH", "0") == "1":
            from . import latch

            sess.door_latch = latch.install(inner.attach_gestures().runner, sess.step.get("instrument"), sess.step["gesture"])
            if sess.door_latch is not None:
                ctx["door_latch"] = sess.door_latch.record()
