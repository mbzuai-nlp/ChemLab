"""The air round a hand that holds something, at many points at once (asked by rua/skills/_place_play.py, HOST2_PLACE_PLAY): the links that go with the palm, the fingers as they are, against the
room as it is, without the thing it holds.  The hand alone, no arm; nothing moves."""
from __future__ import annotations

import numpy as np

from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import both_hands as BH


def room(ses, hand, xyz, R, names=(), pics=None):
    """(n) air in m, at most 0.02, below 0: inside; xyz (n, 3): the palm's grasp point, R: the palm's rotation (action frame, as bs.hand_pose gives them).  None: not said."""
    if not AW.on():
        return None
    f, pics = AW.finder(ses), {} if pics is None else pics
    joints, palm = list(ses.torso) + list(ses.arm[hand]), f.b["palms"][hand][0]
    if hand not in pics:
        mv, sc = f.picture(joints, ses.qdict(), (ses.root_R, ses.root_p))
        t = np.zeros((len(sc.links), sc.n))
        t[:, sc.own | BH.own_of(f, sc, BH.paths_of(ses, tuple(names)))] = -1.0
        pics[hand] = mv, sc, sc.req(t)
    mv, sc, req = pics[hand]
    fr, Rl, pl = mv.link[palm]
    R1, X = np.asarray(R, float), np.asarray(xyz, float)
    Rf = ses.root_R.T @ ses.RA @ R1 @ np.asarray(Rl, float).T
    p = X - R1 @ ses.grasp_local
    return sc.clear_at(fr, Rf, (p @ ses.RA.T + ses.oA - ses.root_p) @ ses.root_R - Rf @ np.asarray(pl, float), req, far=0.02)
