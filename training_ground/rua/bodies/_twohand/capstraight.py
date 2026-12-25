"""HOST2_CAP_STRAIGHT=1 (default 0): a cap in the hand that comes down over the mouth of its own container is not led around that container.

What was wrong.  The way finder sees a held cap as solid balls.  Over its own mouth they lie in the glass (the glass goes INTO the cap), so the straight way down is "not free" and a random search
looks for one around it.  The allowance for a thing that moves along its own axis (Finder._slides) is for a thing three times as long as thick, which no cap is.  NMR tubes by hand 12-24: the search's
way was 0, 1, 4, 5 and 12 mm longer than the straight one; the caps of the 5 and the 12 mm were tipped and lost, the other three went on.
What it does.  Straight ways only: the pair (held X_cap, its own container X) is left out of the check while the cap's middle is over the mouth's opening at every arm pose of the way at which the two
touch, and not more than BESIDE_M beside its middle.  A cap that comes from the side, or beside the mouth, is led around as before.  Hand, arm and every other thing are checked as before; the contact rule of the hand goes on watching."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_CAP_STRAIGHT"
TOP_M = 0.001                                                # what lies this near under the highest point belongs to the rim
BESIDE_M = 0.005                                             # an earlier check 24 Dec 21:08: the opening of a litre bottle is 20 mm wide to a side: a cap that far beside would be sent straight down onto the rim
UNDER_M = 0.002                                              # ours: the cap's middle may be this much deeper than half its height under the rim (a cap on its seat is there)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def mouth(P):
    """(middle, radius) of the rim of a container that stands: its points P (n, 3), z up"""
    top = P[P[:, 2] > P[:, 2].max() - TOP_M]
    lo, hi = top.min(0), top.max(0)
    return np.array([*(0.5 * (lo + hi))[:2], hi[2]]), 0.5 * float((hi - lo)[:2].min())


def over(C, touch, M, r, half):
    """True: at every pose at which they touch the cap's middle C (k, 3) is over the opening (M, r), not beside it and not from below; half: half its height (k)"""
    if not touch.any():
        return False
    C, half = C[touch], np.broadcast_to(half, touch.shape)[touch]
    return bool((np.linalg.norm(C[:, :2] - M[:2], axis=1) <= min(r, BESIDE_M)).all() and (C[:, 2] >= M[2] - half - UNDER_M).all())


def middles(p, Rp, point, c):
    """The cap's middle c (palm link's frame) at every arm pose; p, Rp: where the grip point `point` of that link is and how the link is turned (Moving.at gives the POINT's place, not the link's)"""
    return p + Rp @ (np.asarray(c, float) - np.asarray(point, float))


def halves(Rp, s):
    """Half the cap's height at every arm pose, as it hangs there: its balls s (x, y, z, radius in the palm link's frame) turned by Rp (k, 3, 3).  (an earlier check: its widest side
    is no height: a bottle's cap is 46 mm wide and 17 tall)"""
    z = np.einsum("kj,nj->kn", np.asarray(Rp, float)[:, 2], s[:, :3])
    return 0.5 * ((z + s[:, 3]).max(1) - (z - s[:, 3]).min(1))


def pairs(fin, mv, sc, X):
    """(links, things) of the picture: True = a held cap and its own container on a way straight down onto it; None: none"""
    if not on() or not sc.is_held.any():
        return None
    out, room, (R, t, Rr, pr) = np.zeros((len(sc.links), sc.n), bool), sc.room, sc.pose
    D = F = None
    for n, i in enumerate(np.nonzero(sc.is_held)[0]):
        nm = sc.links[i][5:]
        link = fin._palm_of(mv, sc, i)
        if not nm.endswith("_cap") or link is None:
            continue
        b = next((k for k, x in enumerate(room.bodies) if fin.name(x) == nm[:-4]), None)
        if b is None:
            continue
        cols = sc.of_body == b
        if not cols.any():                                   # not near, or it is itself in a hand
            continue
        D = np.array(sc.pairs(X), float) if D is None else D
        F = mv.fk(X) if F is None else F
        s = np.asarray(sc.held_balls[n], float)
        lo, hi = (s[:, :3] - s[:, 3:4]).min(0), (s[:, :3] + s[:, 3:4]).max(0)
        p, Rp = mv.at(F, *link)
        C = middles(p, Rp, link[1], 0.5 * (lo + hi))
        P = np.concatenate([np.asarray(room.points(int(k)), float) for k in np.nonzero(room.body == b)[0]])
        M, r = mouth((P @ R[b].T + t[b] - pr) @ Rr)
        if over(C, D[:, i][:, cols].min(1) < 0.0, M, r, halves(Rp, s)):
            out[i] |= cols
    return out if out.any() else None
