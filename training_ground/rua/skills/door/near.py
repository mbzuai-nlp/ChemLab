"""Where a closing hand has room at a grip that stands close to its leaf (HOST2_FITS_NEAR=1, default 0).

Why: the facts of a door ask for a hand whose grip point is AT the middle of its grip.  The bar of the L9 furnace (32 mm thick, 11 mm in front of the leaf) has none there, and the text said so: "a hand
touches something else there, however far open".  A few millimetres nearer to the robot there is one, and every opening of that door by the model went through it: fingers down, palm forward, a pinch closed
at 31 to 54 mm with the bar between thumb and fingers (run3 and run4's first round: 4 done of 18, all four so; one hold took the leaf 48 to 70 deg; by a push alone 0 done).  Asked where the middle has no
clear hold only: outwards from the leaf, not past the grip's own half thickness, so that the grip stays between the pads."""
from __future__ import annotations

import os

import numpy as np

OUT_M = (0.004, 0.008, 0.012, 0.016)
STEP = 0.003          # m, and rad of the robot's turn


def on() -> bool:
    return (os.environ.get("HOST2_FITS_NEAR") or "0") not in ("0", "")


def points(box, n) -> list:
    """[(how far out, the point)]: from the middle of the grip (centre, axes, half sizes) along n, the way out of the leaf, to its surface.  Pure."""
    c, R, h = (np.asarray(x, float) for x in box)
    n = np.asarray(n, float)
    half = float(np.abs(R.T @ n) @ h)
    return [(d, c + d * n) for d in OUT_M if d <= half + 1e-6]


def openings_at(sess, p_w, poses=None) -> int:
    """How many openings of how many ways (hands, turns, shapes) are clear with the grip point at p_w (env frame): the body's own check, as facts.fits_at asks it."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF

    C, pts = AF.closing(sess), AF.shape_points(sess)
    p, n = [float(q) for q in sess.ad.to_action(sess.bs, np.asarray(p_w, float) + np.asarray(sess._o0(), float))], 0
    for h in sess.ad.hands(sess.bs):
        for f, m in poses or DF.FITS:
            q = HW.orientation({"fingers": f, "palm": m}, [0.0, 0.0, 0.0, 1.0])
            o = sess.ad.openings(sess.bs, h, {k: (HW.shift(p, q, C.of_hand(pts.get(k) or C.grip_from_point(k), h), -1.0), HW.rot(q)) for k in ("pinch", "power")})
            n += sum(len(w or ()) for w in (o or {}).values())
    return n


def lines(sess, box, n, seen, poses=None) -> list:
    """The line of the place in front of the grip's middle at which a hand has the most room to close round it, the nearest to the middle of equals ([]: none, or a body that does not say);
    its holds go into seen.  12-23 by hand: 4 mm in front one opening (40 mm) was clear with the fingers up and the mover had no room for it; 12 mm in front every opening of every way is, one hold
    there took the leaf from 0 to 88 deg in one turn."""
    from rua.skills import _now as NW
    from rua.skills.door import facts as DF

    poses = tuple(poses or DF.FITS)
    now = [*(float(x) for x in np.asarray(box[0], float)), *(float(x) for x in (sess.ad.base_xy_yaw(sess.bs) if hasattr(sess.ad, "base_xy_yaw") else ()))]
    was = sess.__dict__.get("_near_grip")                                    # asked again only when the grip or the robot has moved (pose.py asks every turn)
    if was is not None and was[1] == poses and len(was[0]) == len(now) and max(abs(a - b) for a, b in zip(was[0], now)) < STEP:
        seen += was[2]
        return list(was[3])
    mine, said = _best(sess, points(box, n), poses, NW, DF)
    sess.__dict__["_near_grip"] = (now, poses, mine, said)
    seen += mine
    return list(said)


def _best(sess, P, poses, NW, DF) -> tuple:
    """(its holds, the line)"""
    many = [openings_at(sess, p, poses) for _d, p in P]
    if not P or not max(many):
        return [], []
    d, p = P[many.index(max(many))]
    mine, a = [], NW.xyz(sess.ad.to_action(sess.bs, p + np.asarray(sess._o0(), float)))
    L = DF.fits_at(sess, p, f"a point {1e3 * d:.0f} mm in front of that middle, {a},", poses, mine)
    return mine, [L[0].split(". Turned so it does touch something")[0].rstrip(".") + "."] if mine else []
