"""the hinge line of the part a hand turns (HOST2_HINGE_BESIDE, default 0).  Run4, rounds 1 to 3, openings of cabinets and fridges: whoever named the hinge point in the first turn()
came through in 37 of 39, whoever left center out (the hand's own grip point) in 1 of 10, and none of these named it in a later turn (the count; mine: the gas cabinet's right leaf 8 of 8 against 1 of 8, 124 such calls).
1: the reply to a turn() says how far its line is from the hinge line (far.turn_line).  2: that, and the [target] line of every turn gives the hinge line as it is now: the start text gives it once, and it is
old when the robot has moved; all 13 tries that turned about the grip point did it in their first block, 9 of them in the block that closed the hand, so a line at the hand's state would come too late, this one is read before.
Facts; what a turn does is not touched.  Knows no body."""
from __future__ import annotations

import os

import numpy as np


def on(at=1) -> bool:
    return (os.environ.get("HOST2_HINGE_BESIDE") or "0") in ("1", "2")[at - 1:]


def goes_round(sess, P, sign, pt) -> dict | None:
    """=2: the direction the part turns about toward the asked value, right-handed, and the point of its hinge line nearest the grip (pt), both in the action frame."""
    if not on(2) or P.slide:
        return None
    from rua.skills import _facts as AF
    k = np.asarray(P.axis, float) / float(np.linalg.norm(P.axis))
    c = np.asarray(P.point, float)
    return {"axis": AF.way(sess, float(sign) * k), "through": AF.at(sess, c + k * float((np.asarray(pt, float) - c) @ k))}


def round_words(r) -> str:
    return ", right-handed about its hinge line, [" + ", ".join(f"{x + 0.0:g}" for x in r["axis"]) + "] through [" + ", ".join(f"{float(x) + 0.0:.3f}" for x in r["through"]) + "]"
