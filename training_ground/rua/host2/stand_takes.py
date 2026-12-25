"""HOST2_STAND_TAKES=1 (default 0): a stand looks once more at the moment the last finger leaves its tool.

The room's rule (_dock_hook): a tool that no hand holds, within 25 mm and 12 deg of its place, is taken by its stand; the text says the same ("let go within 25 mm and 12 deg of its place the stand takes
it").  It is looked at once a lab step (10 physics steps, 83 ms; for a hand that has opened by less than 3 mm later still: _bridge_stand's memory).  Nothing else bears a pipette in its stand, and it falls
34 mm in that time: let go inside the limits just after a look, it is out of them at the next, and lies on the bench beside its hook.  run4, rounds 1 to 47: let go within the limits 73 times, not taken 6
times, all 6 the 10 mL pipette (6 of 37); 5 of these tries were lost by it.
What it does (strict since 12-24 07:00).  While hand() opens the hand that has a tool of the room's list, the step at which the last finger leaves it is noted.  Was the tool inside both limits
then (at that step and at the BACK - 1 before it: the force of a touch is a mean of a few steps and fades late), the room's own rule is asked once, at that step, for that tool alone.  That is all.  A tool
that was outside when it was let go, that a finger still touches, any other tool, any other call: the old slow look, step for step (tests/test_stand_takes_1224.py plays both side by side)."""
from __future__ import annotations

import collections
import math
import os
import sys

import numpy as np

ENV = "HOST2_STAND_TAKES"
TOUCH_N, BACK = 0.3, 5          # a part of the hand touches a thing above this force (the bodies' own number for a finger); steps back at which the tool must have been inside too
WATCH = None                    # a list (the bench): each letting go is written down in it, also with the switch at 0; nothing reads it here


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def place(inner, tool) -> tuple:
    """(m from its place, deg of its axis off, inside the room's limits), worked out as the room's rule does (_dock_hook)."""
    M = sys.modules[type(inner)._dock_hook.__module__]
    (p, q), (dp, dq) = inner.pose(tool), inner._dock_pose(tool)
    ax = M.T.TOOLS[inner.scene.tool_objs[tool][1]].axis_local
    a, b = (M.T.mat_vec(M.T.quat_mat(tuple(float(c) for c in x)), ax) for x in (q, dq))
    d, ang = math.dist(tuple(float(c) for c in p), dp), math.degrees(math.acos(max(-1.0, min(1.0, M.T.dot(a, b)))))
    return d, ang, d < M.DOCK_CAPTURE_M and ang < M.DOCK_CAPTURE_DEG


def touched(sess, tool) -> bool | None:
    """Does any part of a hand touch it?  None: this body does not feel it."""
    F = [sess.ad.part_forces_w(sess.bs, h, tool) for h in sess.ad.hands(sess.bs)]
    return None if any(f is None for f in F) else any(float(np.linalg.norm(v)) > TOUCH_N for f in F for v in f.values())


def _tool(sess, hand):
    """The tool of the room's list in this hand and in no other, that stands in no stand."""
    ad, bs, inner = sess.ad, sess.bs, sess.inner
    tools, docked = getattr(inner, "tool_list", None) or (), getattr(inner, "docked", None) or {}
    for t in tools:
        if not docked.get(t) and [s for s in ad.hands(bs) if t in (ad.gripped(bs, s), ad.holding(bs, s))] == [hand]:
            return t
    return None


def begin(sess, a) -> None:
    """Before a call: does it open the hand that has a tool?  Then each of its physics steps is followed by step() below."""
    sess._lets_go = None
    v = a.get("value")
    if not (on() or WATCH is not None) or a.get("control") != "hand" or (v is not None and float(v) <= -1.0 + 1e-9) or getattr(sess.inner, "_dock_hook", None) is None:
        return
    t, proxy = _tool(sess, a.get("hand")), sess.proxy
    if t is None or touched(sess, t) is None:
        return
    try:
        first = place(sess.inner, t)[2]
    except (AttributeError, KeyError):                       # a room whose rule is another one: its own look only
        return
    own, plain = proxy.__dict__.get("step"), proxy.step
    g = sess._lets_go = {"tool": t, "own": own, "look": False, "touch": True, "in": collections.deque([first], maxlen=BACK)}

    def step(*b, **k):
        out = plain(*b, **k)
        _after(sess, g)
        return out

    proxy.step = step


def _after(sess, g) -> None:
    """After a physics step of such a call: has the last finger just left the tool, and was it inside?  Then the room's rule is asked now."""
    inner, t = sess.inner, g["tool"]
    d, ang, ins = place(inner, t)
    g["in"].append(ins)
    was, g["touch"] = g["touch"], touched(sess, t)
    if not was or g["touch"] or inner.docked.get(t) or inner.held(t):
        return
    ins = all(g["in"])
    if ins and on():
        tools, inner.tool_list, g["look"] = inner.tool_list, [t], True
        try:
            inner._dock_hook()
        finally:
            inner.tool_list, g["look"] = tools, False
    if WATCH is not None:
        WATCH.append({"on": on(), "tool": t, "mm": round(1e3 * d, 1), "deg": round(ang, 1), "inside": ins, "taken": bool(inner.docked.get(t))})


def end(sess) -> None:
    g, sess._lets_go = getattr(sess, "_lets_go", None), None
    if g is None:
        return
    if g["own"] is None:
        sess.proxy.__dict__.pop("step", None)
    else:
        sess.proxy.step = g["own"]


def looks(sess) -> bool:
    """True: the one look of _after is under way (the memory of the closed fingers does not count in it)."""
    g = getattr(sess, "_lets_go", None)
    return g is not None and g["look"]
