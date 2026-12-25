"""HOST2_GRIP_AGAIN=1: a turn's hand that closed again and has not got the cap opens once more, comes over the cap as it stands now, and closes.

What was wrong.  turn(regrip=True) swings the open hand back round the point where the cap was, and closes there.  A vessel that stands free moves a few millimetres in each grip and leans while it is held:
let go it stands up beside that point (seen by hand, lab 5: 4.7 mm after the first grip).  When the digits then met it wrong, the call ended there, "closing again the hand grips nothing": in run2, run3
and the exams 280 of 1124 turns that gripped again, in 200 uncaps; these came open in 2 of 10, the others in nearly 5 of 10.
What it does.  Once per closing, for a cap only: the fingers open, the arc is carried over by what the cap's middle has moved (level; more than 15 mm: it was knocked over, the hand stays as it is and the
turn ends as before), the hand goes there, the fingers close.  The cap's place is the measured one the turn is centred on from the start (session.turn_centre).  If the hand has it then, the turn
goes on; if not, it ends with the same words.  0 = as before."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_GRIP_AGAIN"
MOST_M, SPEED_MS = 0.015, 0.05


def on(held) -> bool:
    return os.environ.get(ENV, "0") == "1" and str(held or "").endswith("_cap")


def aside(arc, now):
    """What the cap's middle stands beside the arc's (m, square to its axis)"""
    d = np.asarray(now, float) - arc.c
    return d - arc.axis * float(d @ arc.axis)


def near(arc, now) -> bool:
    return float(np.linalg.norm(aside(arc, now))) <= MOST_M


def carry(arc, now, dt) -> int | None:
    """The whole arc over by that much.  -> the ticks the way takes at least; None: knocked away, the arc stays"""
    d = aside(arc, now)
    n = float(np.linalg.norm(d))
    if n > MOST_M:
        return None
    arc.p0, arc.c, arc.moved = arc.p0 + d, arc.c + d, True
    return max(1, math.ceil(n / (SPEED_MS * dt)))
