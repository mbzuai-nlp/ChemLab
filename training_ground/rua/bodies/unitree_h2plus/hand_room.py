"""(HOST2_BESIDE_ROOM=1 with HOST2_H2PLUS_BESIDE_ROOM=1, default 0): the air round this hand alone at many places at once, for rua/skills/_beside_room.py (an earlier check; the first body's:
host2/bodies.G1D.hand_room).  Palm, fingers and what is rigid with them against everything else, the thing it is to hold too; the room as it is, nothing moves, no arm asked.
OFFLINE ONLY so far: no hold named by it has been taken by this hand."""
from __future__ import annotations

import numpy as np

from . import around as AW
from . import spec as S
from .session import R_REF, Session


def at(ses, mv, sc, req, hand, Rp, P) -> np.ndarray:
    """(n) air in m (at most 0.02) of what goes with the palm, its grasp point at each of P (n, 3), the palm link turned Rp (action frame)."""
    fr, Rl, pl = mv.link[S.PALM_LINK.format(side=hand)]
    R0, p0 = AW.root_w(ses)
    Rf = R0.T @ ses.RA @ Rp @ np.asarray(Rl, float).T
    p = np.asarray(P, float) - Rp @ np.asarray(S.GRASP_POINT[hand], float)
    return sc.clear_at(fr, Rf, (p @ ses.RA.T + ses.oA - p0) @ R0 - Rf @ np.asarray(pl, float), req, far=0.02)


def room(ses, hand, shape, open_m, R, grip, xyz, pics=None):
    """(n) air (m, at most 0.02; below 0: inside) round the hand in `shape` open open_m, turned R, with its grip point at each of xyz (n, 3; action frame).  None: no picture of the room.  pics: a dict of the
    caller's, one picture an opening is kept in it while he asks for more places."""
    if not AW.on():
        return None
    key, pics, R = (hand, shape, round(1e4 * float(open_m))), {} if pics is None else pics, np.asarray(R, float)
    if key not in pics:
        q = dict(AW.qdict(ses), **ses.shape_goal(hand, shape, ses.s_of_opening(shape, float(open_m))))
        pics[key] = AW.finder(ses).picture([*ses.waist, *ses.arm[hand]], q, AW.root_w(ses))
    mv, sc = pics[key]
    t = np.zeros((len(sc.links), sc.n))
    t[:, sc.own] = -1.0
    return at(ses, mv, sc, sc.req(t), hand, R @ R_REF, np.asarray(xyz, float) - R @ np.asarray(grip, float))
