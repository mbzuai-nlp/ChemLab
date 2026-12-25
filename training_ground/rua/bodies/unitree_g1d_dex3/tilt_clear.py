"""HOST2_POUR_CLEAR=1: how far this hand can turn what it holds about an axis through a point with what stands there counted: tilt_room.py's reckoning (turn()'s own plans, from the joints as they
are), and the arm, the hand, the trunk and the head along that way held against the picture of the room move() looks at (around.py).  What the hand holds is not counted,
but with HOST2_POUR_HELD=1: run4 and run5, 50 turns of a pour in which the vessel itself met something or the receiver was moved; before 35 of them a way was told as free (a 250 mL bottle into
the balance 15 times).  It is taken along as move() takes it, by move()'s own limit for a held thing on its way (around.py _free_table: 0.6 of a slim thing's half thickness).
12:49, by hand: with the limit for a goal, and poses 4 deg apart, an NMR tube whose foot stood 58 mm deep in a bottle was told "to the left to 92 deg and more" twice, and both turns took it out of the hand.
Nothing moves."""
from __future__ import annotations

import math
import os

import numpy as np

from . import around as AW, kin as KM, regrip, spec as S

STEP_M = 0.003             # what the hand holds moves by no more than this between two poses looked at (a thicker thing: 0.8 of its half thickness): glass is 2 to 3 mm thick
DEEP_M = 0.002             # the picture's balls are a little larger than the links: a touch this deep is told as one


def along(ses, side) -> dict:
    """What the hand holds, as the picture of the room takes it along (heldroom.carried); {}: switched off, or nothing is held."""
    from rua.bodies._twohand import heldroom as HR

    return HR.carried(ses, side, AW, ask=True) if os.environ.get("HOST2_POUR_HELD", "0") == "1" else {}


def reach(ses, side, axis, centre, deg) -> dict | None:
    """{"deg": of deg (> 0) until something is met or the joints end, "joints": as far as the joints alone go, "part", "thing": what would meet what (None: nothing)}; None: no picture of the room."""
    from .session import OTHER, _Task

    if not AW.on() or deg <= 0.0:
        return None
    axis, c, ang = np.array(axis, float), np.array(centre, float), math.radians(deg)
    axis = axis / np.linalg.norm(axis)
    key = (side, *np.round(axis, 2), *np.round(c, 3), round(deg), *(round(float(q), 2) for q in ses.tgt))
    memo = ses.__dict__.setdefault("_tilt_clear", {})
    if key in memo:
        return dict(memo[key])
    p0, R0 = ses.hand_pose(side)
    task = _Task(side, ses.grasp_local, p0, R0, c + KM.rot_axis(axis, ang) @ (p0 - c), KM.rot_axis(axis, ang) @ R0)

    def ref(t, s):
        Rs = KM.rot_axis(axis, s * ang)
        return c + Rs @ (p0 - c), Rs @ R0

    arm, q0 = list(ses.arm[side]), ses.qdict(ses.tgt)
    m = max(2, int(math.ceil(deg / S.PLAN_STEP_DEG)), int(math.ceil(ang * float(np.linalg.norm(np.cross(axis, p0 - c))) / S.PLAN_STEP_M)))
    js, (Q, s) = arm, ses._plan([task], arm, q0, ref, m=m)
    if s < 1.0:
        Q2, s2 = regrip.arc_path(ses, side, task, axis, c, ang)
        if s2 > s:
            Q, s = Q2, s2
    if s < 1.0:
        o = OTHER[side]
        more = [ses._keep_task(o)] if ses.gripped(o) else []
        js2 = ses.torso + arm + (ses.arm[o] if more else [])
        Q2, s2 = ses._plan([task] + more, js2, q0, lambda t, x: ref(t, x) if t is task else t.ref(x), m=m)
        if s2 > s:
            js, Q, s = js2, Q2, s2
    out = {"deg": min(1.0, float(s)) * deg, "joints": min(1.0, float(s)) * deg, "part": None, "thing": None}
    if len(Q) > 1:
        out.update(_met(ses, side, list(js), q0, np.array(Q, float), out["joints"], float(np.linalg.norm(np.cross(axis, p0 - c)))))
    if len(memo) > 40:
        memo.clear()
    memo[key] = dict(out)
    return out


def _fine(ses, sc, Q, deg, off) -> np.ndarray:
    """Q with its poses so close that nothing the hand holds moves by more than STEP_M between two.  off: how far the line turned about lies from the grip point."""
    far = max(float(np.linalg.norm(b[:, :3] - np.asarray(ses.grasp_local, float), axis=1).max()) for b in sc.held_balls) + off
    n = int(math.ceil(math.radians(deg) * far / (len(Q) - 1) / max(STEP_M, 0.8 * float(np.min(sc.half)))))
    return Q if n <= 1 else np.concatenate([Q[i] + (Q[i + 1] - Q[i]) * (np.arange(n)[:, None] / n) for i in range(len(Q) - 1)] + [Q[-1:]])


def _met(ses, side, js, q0, Q, deg, off=0.0) -> dict:
    """What is the first to be met along the joints Q (a turn of deg, evenly), {} = nothing."""
    from . import nearstart as NS

    f = AW.finder(ses)
    q1 = dict(ses.qdict(), **{n: float(q0[n]) for n in js})
    held = along(ses, side)
    mv, sc = f.picture(js, q1, (ses.root_R, ses.root_p), **held)
    rows = np.nonzero(np.asarray(sc.lf) >= 0)[0]                                   # (what the joints move: the arm with its hand, and trunk, head and the other arm where column or waist go along)
    cols = np.nonzero(~(np.asarray(sc.own) | NS._in_hand(ses, sc, side)))[0]
    if not len(rows) or not len(cols):
        return {}
    if held and sc.is_held.any():
        Q = _fine(ses, sc, Q, deg, off)
    D = np.asarray(sc.pairs(Q))
    past = np.minimum(-DEEP_M, D[0] - DEEP_M)                                      # (what is touched where it stands now stands there: it ends the turn where it goes deeper)
    if held:
        past[sc.is_held] = np.minimum(-sc.slim, D[0][sc.is_held] - DEEP_M)
    D, past = D[:, rows][:, :, cols], past[rows][:, cols]
    met = np.nonzero((D < past).reshape(len(Q), -1).any(1))[0]
    if not len(met):
        return {}
    k = int(met[0])
    i, j = np.unravel_index(int((D[k] - past).argmin()), D[k].shape)
    return {"deg": max(0, k - 1) / (len(Q) - 1) * deg, "part": sc.links[int(rows[i])].replace("_link", ""), "thing": f.thing(sc, int(cols[j]))}
