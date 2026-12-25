"""(HOST2_OPEN_NOW=1, default 0 = the words as before): the holds named for a pick say how open the hand is in them, not that the hand as open as it is now does not fit there.

Counted on run6's round 1 (open6.py): of the numbers of a named hold the first move brings the place 290 of 292, the height 203 of 203, the turn 217 of 231, the shape 123 of 124, the opening 25 of 74.
Where the hand as open as it stood did not fit, 10 of 17 such moves ended inside something and 2 arrived.  Doors and handles say "As open as both hands are now (177 mm) a hand stands clear in none of these ways"; the line of a pick
beside other things (_near_ways) and the one of a flask's neck (_neck) did not.
Now: each named hold is put to the look that refuses a move, the fingers wide open as they are.  A hand that is not wide open, or that holds something, is not spoken of.  Facts; no judge, no motion."""
from __future__ import annotations

import os

ASKED, WIDE_MM = 4, 170.0


def on() -> bool:
    return os.environ.get("HOST2_OPEN_NOW", "0") == "1"


def fits(sess, d, h, w, v) -> bool | None:
    """Does hand h, its fingers as open as now (v: what the body says of it), have room at the hold w = (turn, (yaw, pitch, roll), shape, z, openings) round the thing d?  None: the body does not say."""
    from rua.host2 import hand_words as HW

    from . import _facts as F

    pts, ask = F.shape_points(sess), getattr(sess.ad, "stands_so", None)
    if not pts or ask is None:
        return None
    a, b = F.at(sess, d["base"]), F.at(sess, d["top"])
    s = (float(w[3]) - a[2]) / max(1e-6, b[2] - a[2])
    R = HW.rot_ypr(*(float(c) for c in w[1]))
    x = HW.shift([a[j] + s * (b[j] - a[j]) for j in range(3)], HW.quat(R), HW.offset(pts, h, v), -1.0)      # the move's xyz is that of the grip point of the shape the hand has
    return bool(ask(sess.bs, h, [float(c) for c in x], R)["room"])


def said(sess, d, out, of="") -> str:
    """Behind the list of holds out = [(hand, ways named)]; of: which of a line's two lists that is (" on that 39 mm part"; the swirl of acetanilide k 252 has both, and the first one fits)."""
    if not on():
        return ""
    try:
        H, no, mm = sess.ad.observe(sess.bs)["hands"], [], 0.0
        named = [(h, ways) for h, ways in out if ways]
        for h, ways in named:
            v = H[h]
            if v.get("shape") != "open" or float(v.get("opening_mm") or 0.0) < WIDE_MM or v.get("holding"):
                return ""
            turns = {}
            for w in ways:
                turns.setdefault(tuple(w[1]), {})[round(float(w[3]), 4)] = w
            each = [z[k] for z in turns.values() for k in sorted({max(z), min(z)}, reverse=True)]        # the highest of each turn (most air beside it) and the lowest (16:44: "in any" is of all heights)
            if len(turns) > ASKED or any(fits(sess, d, h, w, v) is not False for w in each):
                continue
            no.append(h)
            mm = float(v["opening_mm"])
        if not no:
            return ""
        return (f" As open as both hands are now ({mm:.0f} mm) neither stands clear in any of these ways{of}." if len(no) == 2 else f" As open as it is now ({mm:.0f} mm) the {no[0]} hand stands clear in none of its ways{of}.")
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] open_now: not asked: {exc!r}"[:300], flush=True)
        return ""
