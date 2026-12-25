"""a hand that holds a hinged part (its bar, or a leaf without one at its edge) and is moved.  The part can only go round its hinge, and what holds it turns with it.  The stiff arm took the hand along a straight line with the hand's
facing kept: from a shut fridge a clamped bar went 3.6 to 7.1 deg and the motion ended with 73 to 92 N read on the hand (push_n 20 and 40), a pinched one slipped out at 14.7 deg; round the hinge the same grips took the door
to 36 deg in one call.  A person's wrist gives way there.  HOST2_PULL_ARC=1: such a move is made as the turn about the hinge line that ends at the place of the arc nearest to the asked point; 0 = the straight line, as before.
Nothing is known here of any body: the hand is what the state calls a hand, the turn is the body's own."""
from __future__ import annotations

import math
import os

import numpy as np

MIN_DEG = 3.0            # a shorter way along the arc is made as a plain move
MIN_SHARE = 0.35         # ... and one that takes the hand along the arc for less than this share of the way asked: it wants to go elsewhere
SHARES = (0.97, 0.9, 0.75)      # of what the refusal says the joints allow; HOST2_ARC_RETRY=0: only the first, then the straight line.  12-22 23:58: at the fridge the right hand had 25.8 of 81.2 deg; asked for 25.0 it had 19.6 (planned anew), was
#                      refused again and pulled straight: the bar left the hand at 6.6 deg (3 of 7 such pulls)
PUSH_N = 25.0            # the pull when none was asked (the way of a held bar, not a contact that ends a motion)


def on() -> bool:
    return os.environ.get("HOST2_PULL_ARC", "0") != "0"


def angle(p, goal, point, axis) -> tuple:
    """(rad right-handed about axis from p to the place on p's arc nearest to goal, p's radius)."""
    k = np.asarray(axis, float) / float(np.linalg.norm(axis))
    a, b = (np.asarray(q, float) - np.asarray(point, float) for q in (p, goal))
    a, b = a - k * float(a @ k), b - k * float(b @ k)
    return math.atan2(float(k @ np.cross(a, b)), float(a @ b)), float(np.linalg.norm(a))


def turn_for(sess, a) -> dict | None:
    """The turn that a move of a hand holding the step's hinged part is made as, else None."""
    if not on() or a.get("control") != "move" or a.get("xyz") is None:
        return None
    from rua.skills.door import facts as DF
    m = DF.moving(sess)
    if m is None or m[0].slide or not DF.between(sess).get(a["hand"]):
        return None
    P, o = m[0], np.asarray(sess._o0(), float)
    act = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o), float)      # noqa: E731
    c, k = act(P.point), act(P.point + P.axis) - act(P.point)
    p, goal = np.asarray(sess.ad.observe(sess.bs)["hands"][a["hand"]]["xyz"], float), np.asarray(a["xyz"], float)
    w, r = angle(p, goal, c, k)
    if abs(w) < math.radians(MIN_DEG) or 2.0 * r * math.sin(abs(w) / 2.0) < MIN_SHARE * float(np.linalg.norm(goal - p)):
        return None
    k = k / float(np.linalg.norm(k))
    return {"control": "turn", "hand": a["hand"], "axis": [round(float(x), 5) + 0.0 for x in k], "angle_deg": round(math.degrees(w), 1),
            "center": [round(float(x), 4) for x in c + k * float((p - c) @ k)], "push_n": float(a.get("push_n") or PUSH_N)}


def run(sess, a, t, do):
    """do(action) -> outcome; t: turn_for(sess, a).  The outcome of the move a made round the hinge (its "went_as": the turn), or of a itself."""
    if t is None:
        return do(a)
    asked = t["angle_deg"]
    out = do(sess.ad.validate_action(t))
    for share in SHARES if os.environ.get("HOST2_ARC_RETRY", "0") != "0" else SHARES[:1]:                                      # as far as the joints allow it from here
        n = out.get("reachable_deg")
        if out.get("status") != "refused":
            break
        if n is None or abs(float(n)) < MIN_DEG + 1.0:
            out = do(a)
            return out if n is None else dict(out, arc_only_deg=round(abs(float(n)), 1))      # 12-22 23:20: the arm has next to nothing of the arc from here
        t = dict(t, angle_deg=round(share * float(n), 1))
        out = do(sess.ad.validate_action(t))
    if out.get("status") == "refused":
        return do(a)
    p = np.asarray(sess.ad.observe(sess.bs)["hands"][a["hand"]]["xyz"], float)
    out = dict(out, control="move", went_as=dict(t, of_deg=asked), goal_off_m=round(float(np.linalg.norm(np.asarray(a["xyz"], float) - p)), 4))
    if out["status"] == "reached" and out["goal_off_m"] > 0.015:
        out.update(status="stopped", reason="held_part")
    return out
