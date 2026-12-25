"""(HOST2_BESIDE_FIRST=1, default 0 = the words as before; needs HOST2_BESIDE_ROOM=1): of a wide thing in an instrument, the hold beside its middle is named also where a turned hold over its middle was found, and first.

Calcination k 309, 335, 372, the powder jar (91 mm across) on the balance's pan: _facts.low_turned looks for a hold beside the middle only when none was found over it.  Where the jar stood 20 mm nearer the front, none was: the
text named "right hand, yaw_deg 65, .. shape power, value 0.19 (105 mm open), grip point at [..]: 4 mm of air .. all along the straight line to it", and 8 of 9 picks went (run6).  Some mm further a pinch over the middle stands
clear at one height, "not the arm's way there": that one alone was named, and 9 of 24 went (yaw 30: 9 of 17, yaw 60: 0 of 7, the balance in the way each time).  The better known hold was there all the time and was not told.
Asked only where the holds over the middle are of power and pinch alone: a thing tip and nip open round (crucible 62 of 64, vials) reads as before.  A fact with its numbers; no judge, no motion, no place."""
from __future__ import annotations

import os

WIDE = ("power", "pinch")


def on() -> bool:
    return os.environ.get("HOST2_BESIDE_FIRST", "0") == "1"


def holds(sess, d, out) -> list:
    """[(hand, _beside_room.way's hold)] of the hands in out = [(hand, ways over the middle)]."""
    from . import _beside_room as BR, _clear_turn as CT, _facts as F

    ways = [w for _h, v in out for w in v]
    C, pts = F.closing(sess), F.shape_points(sess)
    if not BR.on() or not CT.pick_beside_on() or C is None or not pts or not ways or any(w[2] not in WIDE for w in ways):
        return []
    lo, hi, wide = F.at(sess, d["base"]), F.at(sess, d["top"]), 2.0 * d["r"]
    thin = F.thin_for(C, C.low_table(), wide)
    fit = [k for k, r in C.low_table().items() if r["opens_mm"] >= 1e3 * wide + 6.0 and k not in thin]
    mid = [0.5 * (p + q) for p, q in zip(lo, hi)]
    got = [(h, BR.way(sess.ad, sess.bs, h, lambda k, h=h: C.of_hand(pts[k], h), mid, wide, [mid[2] + 0.02, mid[2] + 0.04, mid[2]], fit)) for h, _v in out]
    return [(h, w) for h, w in got if w]


def put(sess, d, out, s) -> str:
    """s = low_turned's words "<thing> stands in <instrument>. With its grip point on ..": the hold beside the middle goes in behind the first sentence."""
    if not on():
        return s
    try:
        from . import _beside_room as BR

        got = holds(sess, d, out)
        first, dot, rest = s.partition(". ")
        if not got or not dot:
            return s
        return (f"{first}. With its grip point beside its middle, open a little more than its {2e3 * d['r']:.0f} mm, a hand turned about the vertical stands clear (the hand and its wrist looked at, not the arm's way there): "
                + "; ".join(BR.words(sess.ad, h, w) for h, w in got) + ". " + rest)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] beside first: {exc!r}"[:300], flush=True)
        return s
