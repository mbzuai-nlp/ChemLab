"""(HOST2_POUR_ROOM=1; why: rua/bodies/unitree_g1d_dex3/tilt_room.py): how far this arm can turn what it holds about an axis through a point, on the body model.
This body's turn() makes no plan (session._c_turn): waist and arm go together from the first degree, a hand that holds something keeps its place, and it runs until a joint is at its end.  Reckoned the same
way here: the same step of the same solver (session._ik) along the same arc, until the hand is off it by more than a plan may be, or the centre of mass comes as near the edge of the feet as the turn is
stopped at (session._tipping: this body stands on two feet, its arcs end there as often as at a joint).  Nothing moves; the room is not asked."""
from __future__ import annotations

import math

import numpy as np

from . import spec as S

# (deg/s, deg): the furthest that a held litre bottle leaned past the end of a turn() before it stood (as on the first body).  TO BE MEASURED; None: that half sentence of a
# pour (HOST2_POUR_FACTS) is left out for this body
SWING = None
STEP_DEG, ITERS = 2.5, 8


def march(ses, side, q, ref, deg, keep=(), off=(S.IK_PLAN_TOL_M, S.IK_PLAN_TOL_DEG), way=None) -> tuple:
    """(deg (0 .. deg), the joints there) of the arc ref(angle in rad) -> (grasp point, hand rotation), action frame, that waist and this arm have from the joints q on.  keep: tasks of the other hand that stay.
    off: (m, deg) by which the hand may be beside the arc; way: a list that gets (deg, the joints there) of every step (tilt_clear.py)."""
    from .session import Task, log_R

    dofs = list(ses.waist) + list(ses.arm[side]) + [n for t in keep for n in ses.arm[t.side]]
    ids = [ses.idx[n] for n in dofs]

    def solve(q, a):
        q, tasks = q.copy(), [Task(side, S.GRASP_POINT[side], lambda _s: ref(math.radians(a))), *keep]
        refs = ses._refs(tasks, 1.0)
        for _ in range(ITERS):
            q[ids] += ses._ik(q, tasks, refs, dofs)
            beside = [(float(np.linalg.norm(r[0] - m[0])), 0.0 if r[1] is None else math.degrees(float(np.linalg.norm(log_R(r[1] @ m[1].T)))))
                      for m, r in ((ses._hand_model(t.side, q, t.pt), r) for t, r in zip(tasks, refs))]
            if all(m <= S.IK_PLAN_TOL_M and d <= S.IK_PLAN_TOL_DEG for m, d in beside):
                break
        return None if any(m > off[0] or d > off[1] for m, d in beside) or tips(q) else q
    m0 = ses._margin(ses._com_model(q))

    def tips(q):
        m = ses._margin(ses._com_model(q))
        return m < S.BALANCE_MARGIN_M and m < m0 - S.BALANCE_WORSE_M
    got = 0.0
    while got < deg - 1e-9:
        a = min(deg, got + STEP_DEG)
        q1 = solve(q, a)
        if q1 is None:
            q1 = solve(q, a := 0.5 * (got + a))
            if q1 is not None and way is not None:
                way.append((a, q1))
            return (a, q1) if q1 is not None else (got, q)
        q, got = q1, a
        if way is not None:
            way.append((a, q1))
    return got, q


def arc(ses, side, axis, c, deg) -> tuple:
    """(deg of that turn the joints allow from where the hand is, [(deg, joints)] from 0 on); axis: of length 1."""
    from .session import R_REF, rot_axis

    p0, R0 = ses._hand_meas(side)
    H0, other, W = R0 @ R_REF.T, "left" if side == "right" else "right", [(0.0, ses.q_cmd.copy())]
    got = march(ses, side, ses.q_cmd.copy(), lambda a: (c + rot_axis(axis, a) @ (p0 - c), rot_axis(axis, a) @ H0), float(deg), [ses._keep(other)] if ses._stays(other) else (), way=W)[0]
    return got, W


def reach(ses, side, axis, centre, deg) -> float:
    """deg (> 0) of that turn the joints allow from where the hand is; reckoned once for a pose of the robot."""
    if deg <= 0.0:
        return 0.0
    axis, c = np.array(axis, float), np.array(centre, float)
    axis = axis / np.linalg.norm(axis)
    key = (side, *np.round(axis, 2), *np.round(c, 3), round(deg), *(round(float(q), 2) for q in ses.q_cmd))
    memo = ses.__dict__.setdefault("_tilt_room", {})
    if key not in memo:
        if len(memo) > 40:
            memo.clear()
        memo[key] = arc(ses, side, axis, c, deg)[0]
    return memo[key]
