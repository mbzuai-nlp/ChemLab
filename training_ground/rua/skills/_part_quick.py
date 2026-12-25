"""(92 s for the first message of PLGA k 128; 36 s for one hand at a vial in the balance): HOST2_PART_QUICK=1 (default 0; with HOST2_PART_OPEN_WAYS).

_neck.clear(part=True) asks the refusing check (joints, then a picture of the room for every opening) at every second height of every turn, way and shape: up to a thousand places a hand.  Nearly all of them fall by
the hand alone.  Here the body looks at the hand alone first (HandBody.stand_look: one picture for a shape and an opening, all places at one go, 2 mm more overlap let pass than there); a place at which the hand has no
room at any of its openings is not asked further.  The refusing check still has the last word on every place that is named: the answer is the same, only sooner."""
from __future__ import annotations

import os


DEEP_M = 0.006                                       # let pass in this first look: the refusing check's 4 mm, and 2 more: its joints bring the hand up to 1 mm beside the place asked for (seen at PLGA k 128: with 4 mm one of two ways was lost by 0.2 mm)


def on() -> bool:
    return os.environ.get("HOST2_PART_QUICK", "0") == "1"


def alive(sess, d, h, T, B, turns, tried) -> set | None:
    """{(turn, way, shape, height above the base (mm))} at which hand h alone has room at one of its openings at least; None: not asked, everything is asked as before."""
    look = getattr(sess.ad, "stand_look", None)
    if not on() or look is None or not tried:
        return None
    from rua.host2 import hand_words as HW

    from . import _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    a, b = F.at(sess, d["base"]), F.at(sess, d["top"])
    way, by = {w: (p, r) for w, p, r in C.ways_of(h)}, {}
    for t in turns:
        for w, _p, _r, k, zz, _wide in B:
            if w == "pointing down" and t:
                continue
            q = HW.quat(HW.rot_ypr(float(t), *way[w]))
            for z in zz:
                s = z / T.h
                by.setdefault(k, []).append(((t, w, k, z), HW.shift([a[j] + s * (b[j] - a[j]) for j in range(3)], q, C.of_hand(pts[k], h), -1.0), HW.rot(q)))
    out = set()
    for k, rows in by.items():
        for mm in tried.get(k, ()):
            rest = [r for r in rows if r[0] not in out]
            if not rest:
                break
            v = look(sess.bs, h, k, 1e-3 * mm, DEEP_M)
            if v is None:
                return None
            out |= {r[0] for r, ok in zip(rest, v.hand([r[1] for r in rest], [r[2] for r in rest])) if ok}
    return out
