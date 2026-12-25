"""HOST2_CARRY_AHEAD=1 (default 0: the order as before): which way a hand that carries something points while the robot walks.

The body turns a held thing's hand about the upright until its arm can be folded for the walk, the least turn first and of a pair the one to the left first (WALK_TURNS_DEG: 0, 20, -20, 45, ..).  A right
hand that picked with its fingers to the left (yaw 90, as the balance's side door asks) found +70 before -70 and walked, and began the next step, with its fingers back at the robot (160 or -175 deg).  Lab 3,
run4, rounds 1-19: crucible to bench_pad:P4: 10 of 15 done from such a start, 38 of 38 with the fingers ahead (2 of 3 to the side); the text said truly that the hand does not get there at that turn or any other.  The hold is the
same either way, and so is the size of the turn: of the two the one that points more ahead is tried first.  Fingers up or down have no such side: as before."""
from __future__ import annotations

import math
import os

FLAT = 0.35                  # the level part of the fingers' direction from which on it has a side (about 20 deg off the upright)


def on() -> bool:
    return os.environ.get("HOST2_CARRY_AHEAD", "0") == "1"


def turns(all_, fingers) -> tuple:
    """The turns `all_` (deg about the upright), the least first as they stand; of two of one size the one that leaves `fingers` (their direction, x ahead, y left) more ahead first.  Pure."""
    x, y = float(fingers[0]), float(fingers[1])
    if not on() or math.hypot(x, y) < FLAT:
        return tuple(all_)
    a = math.atan2(y, x)
    return tuple(sorted(all_, key=lambda t: (abs(t), -round(math.cos(a + math.radians(t)), 6))))
