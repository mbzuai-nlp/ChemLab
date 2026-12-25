"""(HOST2_PLACE_PLAY=1 with HOST2_H2PLUS_PLACE_PLAY=1, default 0): the air round this hand that holds something, at many points at once (rua/skills/_place_play.py; the first body's:
rua/bodies/unitree_g1d_dex3/play_room.py, an earlier check): the links that go with the palm, the fingers as they are, against the room as it is without the thing it holds.  The hand alone, no arm; nothing
moves.  OFFLINE ONLY so far."""
from __future__ import annotations

import os

import numpy as np

from . import around as AW
from . import both_hands as BH
from . import hand_room as HR


def on() -> bool:
    return os.environ.get("HOST2_H2PLUS_PLACE_PLAY", "0") == "1"


def room(ses, hand, xyz, R, names=(), pics=None):
    """(n) air in m, at most 0.02, below 0: inside; xyz (n, 3): the palm's grasp point, R: the palm link's rotation (action frame, as bs.hand_pose gives them).  None: not said."""
    if not (on() and AW.on()):
        return None
    f, pics = AW.finder(ses), {} if pics is None else pics
    if hand not in pics:
        mv, sc = f.picture([*ses.waist, *ses.arm[hand]], AW.qdict(ses), AW.root_w(ses))
        t = np.zeros((len(sc.links), sc.n))
        t[:, sc.own | BH.own_of(f, sc, BH.paths_of(ses, tuple(names)))] = -1.0
        pics[hand] = mv, sc, sc.req(t)
    mv, sc, req = pics[hand]
    return HR.at(ses, mv, sc, req, hand, np.asarray(R, float), xyz)
