"""(HOST2_POUR_CLEAR=1 with HOST2_H2PLUS_POUR_CLEAR=1, default 0): how far this hand can turn what it holds about an axis through a point with what stands there counted.  The first body's
question (rua/bodies/unitree_g1d_dex3/tilt_clear.py), with this body's reckoning of the arc (tilt_room.march: waist and arm together from the first degree) and its own picture of the
room.  What the hand holds is counted with HOST2_POUR_HELD=1, by move()'s own limit for a held thing on its way.  Nothing moves.  OFFLINE ONLY so far: no pour of this body was turned by it."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.bodies._twohand import heldroom as HR

from . import around as AW
from . import both_hands as BH
from . import spec as S
from . import tilt_room as TR

STEP_M, DEEP_M = 0.003, 0.002             # the first body's: what the hand holds moves by no more than this between two poses looked at; the picture's balls are a little larger than the links


def on() -> bool:
    return os.environ.get("HOST2_H2PLUS_POUR_CLEAR", "0") == "1"


def reach(ses, side, axis, centre, deg) -> dict | None:
    """{"deg": of deg (> 0) until something is met or the joints end, "joints": as far as the joints alone go, "part", "thing": what would meet what (None: nothing)}; None: no picture of the room."""
    if not (on() and AW.on()) or deg <= 0.0:
        return None
    axis, c = np.array(axis, float), np.array(centre, float)
    axis = axis / np.linalg.norm(axis)
    key = (side, *np.round(axis, 2), *np.round(c, 3), round(deg), *(round(float(q), 2) for q in ses.q_cmd))
    memo = ses.__dict__.setdefault("_tilt_clear", {})
    if key not in memo:
        if len(memo) > 40:
            memo.clear()
        got, W = TR.arc(ses, side, axis, c, float(deg))
        off = float(np.linalg.norm(np.cross(axis, ses._hand_meas(side)[0] - c)))
        memo[key] = {"deg": got, "joints": got, "part": None, "thing": None, **(met(ses, side, W, off) if len(W) > 1 else {})}
    return dict(memo[key])


def closer(sc, side, A, Q, off) -> tuple:
    """(angles, joints) so close that nothing the hand holds moves by more than STEP_M (a thicker thing: 0.8 of its half thickness) between two.  off: how far the line turned about lies from the grip point."""
    far = max(float(np.linalg.norm(b[:, :3] - np.asarray(S.GRASP_POINT[side], float), axis=1).max()) for b in sc.held_balls) + off
    step = max(STEP_M, 0.8 * float(np.min(sc.half)))
    a, q = [A[:1]], [Q[:1]]
    for i in range(len(A) - 1):
        t = np.arange(1, (n := max(1, int(math.ceil(math.radians(A[i + 1] - A[i]) * far / step)))) + 1) / n
        a.append(A[i] + (A[i + 1] - A[i]) * t)
        q.append(Q[i] + (Q[i + 1] - Q[i]) * t[:, None])
    return np.concatenate(a), np.concatenate(q)


def met(ses, side, W, off=0.0) -> dict:
    """What is the first to be met along W [(deg, joints)], {} = nothing."""
    f, o = AW.finder(ses), "left" if side == "right" else "right"
    js = [*ses.waist, *ses.arm[side], *(ses.arm[o] if ses._stays(o) else ())]
    A, Q = np.array([a for a, _q in W], float), np.array([[q[ses.idx[n]] for n in js] for _a, q in W], float)
    held = HR.carried(ses, side, AW, ask=True) if os.environ.get("HOST2_POUR_HELD", "0") == "1" else {}
    mv, sc = f.picture(js, dict(AW.qdict(ses), **dict(zip(js, Q[0]))), AW.root_w(ses), **held)
    h = ses.gripped[side]
    mine = [ses.objects[n][1] for n in ((h, f"{h}_cap", *ses.fitted(h)) if h else ()) if n in ses.objects]
    rows = np.nonzero(np.asarray(sc.lf) >= 0)[0]                                   # (what the joints move: waist, trunk, head and both arms ride along)
    cols = np.nonzero(~(np.asarray(sc.own) | BH.own_of(f, sc, tuple(mine))))[0]
    if not len(rows) or not len(cols):
        return {}
    if held and sc.is_held.any():
        A, Q = closer(sc, side, A, Q, off)
    D = np.asarray(sc.pairs(Q))
    past = np.minimum(-DEEP_M, D[0] - DEEP_M)                                      # (what is touched where it stands now stands there: it ends the turn where it goes deeper)
    if held:
        past[sc.is_held] = np.minimum(-sc.slim, D[0][sc.is_held] - DEEP_M)
    D, past = D[:, rows][:, :, cols], past[rows][:, cols]
    hit = np.nonzero((D < past).reshape(len(Q), -1).any(1))[0]
    if not len(hit):
        return {}
    k = int(hit[0])
    i, j = np.unravel_index(int((D[k] - past).argmin()), D[k].shape)
    return {"deg": float(A[max(0, k - 1)]), "part": sc.links[int(rows[i])].replace("_link", ""), "thing": f.thing(sc, int(cols[j]))}
