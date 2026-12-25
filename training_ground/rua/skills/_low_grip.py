"""a grip that stands only a little out of a level leaf: at which heights of the hand its digits meet the grip and not the leaf.

HOST2_LOW_GRIP=1 (default 0).  The top door of lab 2's balance slides by a knob 10 mm high on a level pane.  The first message gives the knob's middle (z 1.234), and the hand goes there with its grip point.  Palm down
the lowest end of a closed pinch is 17 mm under that point: it presses on the pane, or on the frame before it, and the door stays.  run3 and run4 (39 tries to open it, all from the record): of 355 pushes with the grip
point at z 1.225 to 1.236, 19 moved the door 50 mm or more and 103 ended on the balance's fixed body; of 13 at z 1.243 to 1.255, 4 did.  Nothing told the heights at which a closed hand stands beside the knob; the
hand's own shape has them (closing.ends_shut).

Only a leaf that lies level with its grip on top, no free room under the grip, and a body whose module knows its digits' ends."""
from __future__ import annotations

import os

import numpy as np

SWITCH = "HOST2_LOW_GRIP"
LEVEL_COS = 0.94                       # the grip faces up, within 20 deg
LOW_M, HIGH_M = 0.003, 0.025           # it stands out between these; higher, fingers go round it as round any other grip
OVERLAP_M = 0.003                      # a digit's end is beside the grip when it is at least this much below its top


def on() -> bool:
    return (os.environ.get(SWITCH) or "0") not in ("0", "")


def bands(C, face, top) -> list:
    """[(shape, how far the lowest digit's end is under the grip point (mm), lowest z, highest z of the grip point)], palm down, the shape closed to its end."""
    return [(k, low, face + 1e-3 * low, top + 1e-3 * low - OVERLAP_M) for k, low in C.ends_shut().items()]


def say(rows, face, top) -> str | None:
    if not rows:
        return None
    return ("Palm down and closed to the end, the lowest digit's end is below the grip point by: " + ", ".join(f"{k} {low} mm" for k, low, _a, _b in rows)
            + f". So it is beside this grip (z {face:.3f} to {top:.3f}) and not on the leaf with the hand's grip point at z: " + ", ".join(f"{k} {a:.3f} to {b:.3f}" for k, _l, a, b in rows)
            + "; lower, it stands on the leaf.")


def line(sess, g) -> str | None:
    b, n, p, gap = g.get("grip"), g.get("out"), g.get("proud"), g.get("gap")
    if not on() or not b or n is None or p is None or not LOW_M <= p <= HIGH_M or (gap or 0.0) > 0.0005:
        return None
    from rua.skills import _facts as F

    if F.way(sess, n, 4)[2] < LEVEL_COS:
        return None
    C = F.closing(sess)
    if not hasattr(C, "ends_shut"):
        return None
    top = F.at(sess, np.asarray(b["c"], float))[2] + sum(abs(F.way(sess, a, 6)[2]) * float(h) for a, h in zip(b["ax"], b["h"]))
    return say(bands(C, top - p, top), top - p, top)
