"""HOST2_LINE_FINE=1 (default 0): the straight line of a move is a straight line between its points too.

_plan solves a move at points 20 mm / 4 deg of the hand apart and pulls the arm on the way to the goal's own arm pose; between the points the joints run straight.  A lift of 20 mm is one
piece then, and when the goal's arm pose has the elbow elsewhere (run4's lifts of tubes out of a rack: 24 deg of a joint in the middle, 49 at the ninth of ten) the hand leaves its line on it:
.8 mm in the middle, 8 mm at the ninth of ten.  A tube in the hole of a rack leans against the wire then, the way finder calls the rack in the way and leads the tube 0.05 to 0.16 m round
the rack it stands in.  213 recorded lifts of a gripped tube planned again in the saved lab 2: refused by something 42 as it was, 17 with finer points, 8 with the arm kept.
  finer(): as many points as the joints' swing asks for (POINT_DEG a piece), the same arm pose at the end; no solution at one of them: the points as they were.
  kept():  a short move of a hand that has something, and the line is still refused: the same line with the arm as it is (no pull to another arm pose); free: that one is gone.
Nothing else is asked, no way around is forbidden: what is refused after that goes round as before."""
from __future__ import annotations

import math
import os

import numpy as np

from . import pair_held as PH
from . import spec as S

POINT_DEG, POINTS = 3.0, 40                   # a joint turns at most this much from one point to the next; at most so many points
SHORT_M = 0.10                                # kept(): the hand goes no farther than this


def on() -> bool:
    return os.environ.get("HOST2_LINE_FINE", "0") == "1"


def _points(tasks, joints, Q, q1) -> int:
    turn = [abs(float(b) - float(a)) for n, a, b in zip(joints, Q[0], q1) if n not in S.COLUMN_JOINTS]
    return min(POINTS, max(len(Q) - 1, math.ceil(max(turn, default=0.0) / math.radians(POINT_DEG))))


def finer(ses, tasks, joints, q0, Q, q_goal):
    m = _points(tasks, joints, Q, [q_goal[n] for n in joints])
    if m <= len(Q) - 1:
        return Q
    Q2, s = ses._plan(tasks, joints, q0, lambda t, x: t.ref(x), q_goal=q_goal, m=m)
    return Q2 if s >= 1.0 else Q


def kept(ses, tasks, joints, q0, Q, free):
    """free(Q) -> does nothing stand in this path's way.  The path with the arm kept, or None (also for hands with nothing in them)."""
    if not any(PH.of(ses, t.side) for t in tasks) or max(t.dist for t in tasks) > SHORT_M or max(t.ang for t in tasks) > math.radians(S.PLAN_STEP_DEG):
        return None
    m = max(2, math.ceil(max(t.dist for t in tasks) / 0.005))
    Q2, s = ses._plan(tasks, joints, q0, lambda t, x: t.ref(x), m=m)
    return Q2 if s >= 1.0 and free(np.asarray(Q2)) else None
