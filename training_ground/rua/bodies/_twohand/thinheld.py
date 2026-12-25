"""HOST2_THIN_HELD=1 (default 0): a straight way is free only if the THIN part of what a hand holds is free on it, too.

What was wrong.  way() calls the straight way free while what the hand holds goes no deeper into anything than 0.6 of the half thickness of its THICKEST ball, 6 mm at most (around.SLIM, FREE_TOL_HELD_M),
and it looks every 12 mm of link travel.  The 10 mL pipette's thickest ball has 15.5 mm, its lowest 90 mm have 4 to 6 mm: lab 2, k 180, the loaded pipette was sent level against
draftshield_frame/rail_top_right of the balance, 5.5 mm deep by the finder's own count, "free" (run4 slots 19 and 20, by hand 12-23 20:50; three loads of three lost); through a pane of 4 mm a ball of
4.3 mm is deeper than 6 mm on 0.6 mm of the way.  Nothing was missing in the picture of the room.
What it does.  After the straight way was found free, and only then: every ball of a held thing by itself, every STEP_M of link travel: deeper than SHARE of its own radius, but at least LEAST_M (never more than before), is met.
LEAST_M: the balls of a held thing stick out 2.5 mm over its real surface (spheres.quick, out=0.0025).  With SHARE alone a ball under 4.2 mm counted as met with up to 0.8 mm of air left:
25 of 296 things of the saved rooms that touch a flat wall exactly (spatulas, tweezers, capillaries, syringes); with LEAST_M none.
The same distance code (a Scene of single balls against the few pieces that come near).  Left out, as before: what it touched already at the start, what it slides along on its own axis (an opening), what
gives way, this body's own parts.  Then a way around is looked for as for every other thing in the way.  The ways around themselves ask for real clearance and are not touched, but
with HOST2_THIN_HELD=2 they get LOOK_S to be found, not 2.4 s (=1: as long as before, 22:03: the longer look only when it was seen live): by hand 21:41 the loaded pipette, 15 mm from the balance's rail, was stopped "no way around was found"; replayed: 2.4 s none (2 of 2), 5 s one of +0.30 m."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_THIN_HELD"
LOOK_S = 6.0          # ours (=2): how long a way round is looked for when this look is what stopped the straight one
SHARE, LEAST_M, STEP_M, TOUCHED_M = 0.6, 0.003, 0.004, 0.0005          # SHARE as around.SLIM; ours: finer than the shortest way of a 2 mm ball through a 3 mm plate (4.6 mm)


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def look_s(before) -> float:
    """How long a way round is looked for when this look stopped the straight way."""
    return max(before, LOOK_S) if (os.environ.get(ENV) or "0") == "2" else before


def limit(s, slim):
    """How deep each ball of a held thing may be in something on the straight way."""
    return np.minimum(np.maximum(SHARE * s[:, 3], LEAST_M), slim)


def at_goal(fin, mv, sc, x):
    """(link index, thing index, depth m) where one ball of a held thing alone, with the arm at x (1, joints), is deeper in something of the room than limit() lets it on a way; None: it has room there.
    For the look at a place only (goal_only = "thin": HOST2_STAND_FRONT, rua/skills/_stand_front.py).  A thin end that has gone through a surface is no deeper in it than its own radius."""
    from . import around as AR

    worst = None
    for n, i in enumerate(np.nonzero(sc.is_held)[0]):
        s = np.asarray(sc.held_balls[n], float)
        cap = limit(s, float(sc.slim[n, 0]))
        near = np.nonzero(~sc.own & (sc.pairs(x)[0][i] < -float(cap.min())))[0]
        np_ = len(sc.shapes)
        pcs = [(int(k), sc.shapes[k]) for k in near if k < np_ and sc.ids[k] is not None]
        mesh = [(int(k), sc.meshes[k - np_]) for k in near if np_ <= k < np_ + len(sc.meshes)]
        if not pcs and not mesh:
            continue
        one = AR.Scene(mv, {}, [(f"ball {j}", sc.on[i], s[j:j + 1]) for j in range(len(s))], pcs, mesh, (sc.pose[2], sc.pose[3]))
        D = one.pairs(x)[0]
        D = D if pcs else D[:, 1:]                         # (Warp's stand-in for an empty list)
        E = D + cap[:, None]                               # below 0: this ball is deeper than it may be
        a, b = np.unravel_index(int(E.argmin()), E.shape)
        if E[a, b] < 0.0 and (worst is None or -float(D[a, b]) > worst[2]):
            worst = (int(i), ([k for k, _g in pcs] + [k for k, _m in mesh])[b], -float(D[a, b]))
    return worst


def through(fin, mv, sc, Q, X, lever, Ds, slides, gives):
    """(indices of X, link index, thing index: both by index of X) where a held ball alone goes too deep on the straight way Q, or None."""
    from . import around as AR

    idx = np.nonzero(sc.is_held)[0]
    if not len(idx):
        return None
    Z, _s = fin._dense(mv, Q, lever, STEP_M)
    best = None
    for n, i in enumerate(idx):
        s = np.asarray(sc.held_balls[n], float)
        cap = limit(s, float(sc.slim[n, 0]))
        if slides[i]:
            continue
        left = sc.own | np.asarray(gives, bool) | (Ds[i] < -TOUCHED_M)
        D = sc.pairs(Z)[:, i]
        near = np.nonzero(~left & (D.min(0) < -float(cap.min())))[0]
        if not len(near):
            continue
        np_ = len(sc.shapes)
        pcs = [(int(k), sc.shapes[k]) for k in near if k < np_ and sc.ids[k] is not None]
        mesh = [(int(k), sc.meshes[k - np_]) for k in near if np_ <= k < np_ + len(sc.meshes)]
        if not pcs and not mesh:
            continue
        one = AR.Scene(mv, {}, [(f"ball {j}", sc.on[i], s[j:j + 1]) for j in range(len(s))], pcs, mesh, (sc.pose[2], sc.pose[3]))
        E = one.pairs(Z) + cap[None, :, None]              # below 0: this ball is deeper than it may be
        if not pcs:
            E = E[:, :, 1:]                                # (Warp's stand-in for an empty list)
        v = E.min((1, 2))
        k = np.nonzero(v < 0.0)[0]
        if len(k) and (best is None or k[0] < best[0][0]):
            who = np.array([x for x, _g in pcs] + [x for x, _m in mesh])
            best = (k, i, who[E[k].min(1).argmin(1)])
    if best is None:
        return None
    k, i, p = best
    go = lambda A: np.concatenate([[0.0], np.cumsum((np.abs(np.diff(A, axis=0)) * lever).sum(1))])  # noqa: E731
    at = np.clip(np.searchsorted(go(X), go(Z)[k], side="right") - 1, 0, len(X) - 1)          # the pose before it: way() stops short of it
    hit, first = np.unique(at, return_index=True)
    ll, pp = np.zeros(len(X), int), np.zeros(len(X), int)
    ll[hit], pp[hit] = i, p[first]
    return hit, ll, pp
