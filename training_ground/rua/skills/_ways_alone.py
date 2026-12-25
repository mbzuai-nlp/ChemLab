"""HOST2_WAYS_ALONE=1 (default 0).  PLGA k 128, a 15 mL tube in the Ignite's clip: "With its grip point on tube_15ml_1 no hand stands clear with the fingers
forward, in any of these shapes; nor turned", and run6 took it with the left hand, nip open all the way, fingers forward, palm right, at the very height the search ends at: 2 of 2.

_clear_turn.ways_in lets the body's quick look (low_clear: 2 mm of air all round) choose the heights, and drops a way for which it finds none; the check that refuses a move lets 4 mm of overlap pass.  6 mm
of height make up for that where the hand is stopped from below; where something stands close BESIDE the hand they do not.  Here a dropped way is looked at once more by the measure of the refusing check:
the hand alone (HandBody.stand_look, one picture for a shape and an opening, all ways at one go), open as move() would take it there and closed to a little more than the thing, at the highest height at which
its digits press (seen in the room: deeper in, the closing finger meets the housing).  Which of them is named is still decided by the refusing check itself, arm and all.

Whether a way leads in is NOT said (tried 12-24, 21:40 to 22:12, taken out): move()'s way finder answers differently with the joints the arm happens to stand in: k 128, 5 mm short of the tube's middle found, over it not;
tube 3 (k 236), from the same place in front, neither; asked with stand-in joints, both.  Nothing moves, no advice, no judge."""
from __future__ import annotations

import os

CLOSED_M = 0.004                                     # closed round the thing: so much wider than it (stand_look counts the thing too)
DEEP_M = 0.006                                       # let pass here: the refusing check's 4 mm, and 2 more: the joints bring the hand up to 1 mm beside the place asked for, and the balls it is looked at with bulge out 1.5 to 4 mm
#                                                      (k 128, seen in the room: closing, the root of the index finger lies 4.1 to 4.7 mm in the balls of the next tube and the housing at the heights where run6 closed on the tube, 2 of 2)
NEW = set()                                          # the ways lows() has put back at its last call: {((yaw, pitch, roll), shape)}


def on() -> bool:
    return os.environ.get("HOST2_WAYS_ALONE", "0") == "1"


def lows(ad, bs, hand, of, p, zz, rows, low, wide, slack, press=None) -> list:
    """low with, for the ways the quick look dropped (None), the highest height asked (of zz, or that at which the digits still press) + slack (as the quick look's own) where the hand alone has room."""
    NEW.clear()
    look, gone = getattr(ad, "stand_look", None), [i for i, z in enumerate(low) if z is None]
    if not on() or look is None or not gone:
        return low
    from rua.host2 import hand_words as HW

    out, by = list(low), {}
    for i in gone:
        lim = None if press is None else press(rows[i][2], rows[i][1])
        by.setdefault(rows[i][2], []).append((i, float(zz[0]) if lim is None else min(float(zz[0]), float(lim))))
    for k, ask in by.items():
        q = [HW.quat(rows[i][3]) for i, _z in ask]
        xyz, Rs = [HW.shift([float(p[0]), float(p[1]), z], a, of(k), -1.0) for a, (_i, z) in zip(q, ask)], [HW.rot(a) for a in q]

        def ok_at(open_m, some):
            v = look(bs, hand, k, open_m, DEEP_M)
            return None if v is None else {some[j] for j, y in enumerate(v.hand([xyz[a] for a in some], [Rs[a] for a in some])) if y}
        shut = ok_at(wide + CLOSED_M, list(range(len(ask))))
        if shut is None:
            return low
        room = set()
        for mm in (ad.TRIED_MM.get(k) or ()):
            left = sorted(shut - room)
            if 1e-3 * mm >= wide + 0.003 and left:
                room |= ok_at(1e-3 * mm, left) or set()
        for j in room:
            i, z = ask[j]
            out[i] = z + slack
            NEW.add((tuple(rows[i][1]), k))
    return out


def holds(sess, n) -> bool:
    """Has the search over the thing's middle named a hold for one of the hands?"""
    return on() and any(v and v[1] for (m, _h), v in (sess.__dict__.get("_turned_in") or {}).items() if m == n)
