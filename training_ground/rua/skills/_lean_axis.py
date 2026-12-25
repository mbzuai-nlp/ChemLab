"""(HOST2_LEAN_AXIS=1, default 0 = the text as before): a thing that stands leaning in a rack or holder: where its axis is at the height at which a hand can grip it.

Why.  The first text gives its middle, its foot and its top, and the heights for a grip were worked out for a hand over its MIDDLE (_facts.low_in_rack, low_by_hand).  Below the rim the rack is in the way, so
the hand grips near the top: for a 15 mL tube in lab 2's rack 43 mm over the middle, where the axis of a tube that leans 8 deg is 6 mm from the middle's x and y.  Records of run5 and run6 (rounds 1 to 5), picks
of those tubes: standing upright 43 of 43 done, leaning 4 to 10 deg 40 of 52; the hand went to the middle's x and y (within 2 mm) in 37 of the 52.  Of the 41 that lean to the side the tube stayed in the
hand at the first lift in 13 of 13 with the hand within 3 mm of the axis sideways, in 18 of 28 further off.

Said: the point of the axis in the middle of the part that is free above the rim, and how far beside the thing's middle that is; the heights that follow are asked for a hand over that point.  Measured numbers of
the text's own frame; no advice, no judge, no motion."""
from __future__ import annotations

import math
import os

OFF_M = 0.002                                   # less than that beside its middle: as before


def on() -> bool:
    return os.environ.get("HOST2_LEAN_AXIS", "0") == "1"


def point(base, top, rim_z, mid_xy):
    """[x, y, z] of the axis in the middle of its free part, or None: off, upright, nothing free above the rim, or lying."""
    if not on() or not base[2] < rim_z < top[2]:
        return None
    z = 0.5 * (float(rim_z) + float(top[2]))
    f = (z - base[2]) / (top[2] - base[2])
    p = [base[i] + f * (top[i] - base[i]) for i in (0, 1)] + [z]
    return p if math.dist(p[:2], mid_xy) >= OFF_M else None


LATER_M = 0.003                                 # in the [target] lines (places in whole mm): less than that beside the middle: as before


def top_beside(mid, top, tilt) -> bool:
    """the first text names the axis at the height of a grip; the [target] lines of the same step went on with the middle alone and the way from the hand's grip point to it.  run6, calcination k 260, a tube
    308 mm tall, leaning 7 to 9 deg: 4 mm from the axis the hand held it, then five times it closed on nothing over that middle, 17 to 25 mm from the axis; "7.6 mm outside its wall" named no side.  Its top is told then."""
    return on() and 0.0 < float(tilt or 0.0) < 10.0 and math.dist(mid[:2], top[:2]) >= LATER_M


def beside_grip(hand, g, base, top, tilt) -> str:
    """Where the axis is from that hand's grip point g, at that point's height; '' upright, lying, or the point not between foot and top."""
    if not on() or not 0.0 < float(tilt or 0.0) < 45.0 or not base[2] < g[2] <= top[2]:
        return ""
    f = (g[2] - base[2]) / (top[2] - base[2])
    if abs(f - 0.5) * math.dist(base[:2], top[:2]) < LATER_M:
        return ""
    d = [base[i] + f * (top[i] - base[i]) - g[i] for i in (0, 1)]
    way = " and ".join(f"{abs(1e3 * v):.0f} mm {a if v > 0 else b}" for v, a, b in ((d[0], "ahead", "back"), (d[1], "left", "right")) if abs(v) >= 0.0005)
    return f"; it leans: at the height of the {hand} hand's grip point its axis is {way} of that point" if way else f"; it leans: at the height of the {hand} hand's grip point its axis goes through that point"


def say(p, mid_xy) -> str:
    if p is None:
        return ""
    dx, dy = (1e3 * (p[i] - mid_xy[i]) for i in (0, 1))
    way = " and ".join(f"{abs(v):.0f} mm {a if v > 0 else b}" for v, a, b in ((dx, "ahead", "back"), (dy, "left", "right")) if abs(v) >= 0.5)
    return f"It leans: in that free part, at z {p[2]:.3f}, its axis is at [{p[0]:.3f}, {p[1]:.3f}], {way} of its middle; the heights that follow are for a grip point over that point. "
