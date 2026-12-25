"""HOST2_TURN_ON_ARC=1: between two solved places of a turn the hand stays on its arc.

What was wrong.  turn(regrip=True) solves the arm for a place every few degrees of the arc and runs straight, in joint angles, from one to the next.  The places are on the arc; what lies between them is not
when the elbow swings on the way: near the begin of a call the solution is still pulled toward the middle of the joints, from one place to the next by up to a tenth of a turn.  Seen tick by tick (lab 1, a
100 ml bottle, a record of the project): 0.2 s after the fingers had closed the hand's target went 2 to 5 mm down and as far sideways and came back.  The fingers slipped down the cap, pulled it and the
bottle up as they came back, and a bottle in the air turns along with its cap.
What it does.  Looks at the middle of every piece of the joint path; where it is more than DEV_M or DEV_DEG off the arc, a place solved for the arc is put in, and the halves are looked at again.  Nothing else
of the turn changes: the same arc, the same speed, the same ends.  0 = as before."""
from __future__ import annotations

import math
import os

import numpy as np

from . import kin as KM

ENV = "HOST2_TURN_ON_ARC"
DEV_M, DEV_DEG = 0.0004, 0.25     # this far beside the arc is let go: under what the arm itself is off (0.7 mm)
HALVES = 4                        # one piece is halved at most this often


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def off(arc, x, ang) -> tuple:
    """-> (3 of position m, 3 of rotation rad): the hand at the joints x against the arc at `ang`"""
    q = arc.q
    q.update(zip(arc.joints, map(float, x)))
    p, R = arc.ses._model_pose(q, arc.side, arc.task.local)[:2]
    pr, Rr = arc.pose(ang)
    return p - pr, KM.rotvec(R @ Rr.T)


def fill(arc, th, P):
    """angles and joints of a stroke -> the same with places put in between"""
    T, X, E = [float(th[0])], [np.asarray(P[0], float)], off(arc, P[0], float(th[0]))

    def piece(ta, xa, ea, tb, xb, eb, left):
        tm, xm = 0.5 * (ta + tb), 0.5 * (xa + xb)
        em = off(arc, xm, tm)
        beside = [float(np.linalg.norm(m - 0.5 * (a + b))) for m, a, b in zip(em, ea, eb)]          # what the two ends are off is not the piece's doing
        if left > 0 and (beside[0] > DEV_M or math.degrees(beside[1]) > DEV_DEG):
            y, ok = arc.solve(xm, tm, pull=False)
            if ok:
                ey = off(arc, y, tm)
                piece(ta, xa, ea, tm, y, ey, left - 1)
                piece(tm, y, ey, tb, xb, eb, left - 1)
                return
        T.append(tb)
        X.append(xb)

    for i in range(1, len(th)):
        x, e = np.asarray(P[i], float), off(arc, P[i], float(th[i]))
        piece(T[-1], X[-1], E, float(th[i]), x, e, HALVES)
        E = e
    return np.array(T), np.array(X)
