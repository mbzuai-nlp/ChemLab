"""HOST2_CAP_TWO_WAY=1: while a cap is being screwed on, a grip that turns it back takes that turn back.

What was wrong.  The lab adds only the clockwise steps of a gripped cap that is not on yet (Matterix chemsim/caps.py ScrewCap.step, "a ratchet": made for a wrist whose fingers were still on the cap while it turned
back between two grips).  A hand that turned it counter-clockwise with regrips, the way the thread opens, earned count all the same.  Training 12-23: rinse_water_rx 216 of 450 deg after eight
calls of +250 .. +450 deg, one recap even ended OK so.  By hand (icp k 175, called as the model does) +450 deg counted 43.6 and 1.2 deg: it does not come every time.
Where it comes from is only partly known: in some grips the hand really turns clockwise by up to 8 deg and the cap with it (68 deg in 18 grips, the cap 72); half of the 43.6 deg was ONE jump of 21 deg in a closed
grip during a counter-clockwise stroke, not explained (not the swing back: the hand was clear of the cap then; not a flickering grip: tried offline).
What it costs.  A recap the right way loses what the hand turns back while it grips: 83, 94 and 111 deg over calls of -510 deg (in the last one the cap itself had turned back 109); it closed all the same.
What it does.  After the lab's own step: the cap gripped in this step and in the last, not on, its thread begun: the counter-clockwise part of the hand's turn, as the lab itself measured it, is taken off the
count, not below 0.  Between two grips nothing changes: fingers that are off, or only let go (session.CapHand._let_go), turn nothing.  Uncapping is not touched (the lab counts both ways there).
0 = as before.  The furthest-angle rule (session.CapHand.NET_TURN) is not needed with it and is off then.
The lab's helper opens and closes caps by the rule's own open / close (labtask/assist.py set_caps), without a session: this file does not run then (counted: 0 times in 27 caps)."""
from __future__ import annotations

import math
import os

ENV = "HOST2_CAP_TWO_WAY"
_MISSING = object()


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


class Row:
    """One cap of the open verb; back = rad taken off so far."""
    __slots__ = ("sem", "ch", "prev", "had", "e", "yaw", "back")

    def __init__(self, sem, ch, e):
        self.sem, self.ch, self.e, self.prev, self.had, self.yaw, self.back = sem, ch, e, sem.step, sem.__dict__.get("step", _MISSING), None, 0.0

    def step(self):
        out = self.prev()
        s, e = self.sem, self.e
        if not self.ch.closed or not bool(s._last_held[e]) or bool(s.on[e]):
            self.yaw = None
            return out
        yaw, was = float(s._last_yaw[e]), self.yaw
        self.yaw = yaw
        if was is not None:
            d, t = math.remainder(yaw - was, 2 * math.pi), float(s.twist[e])
            if d > 0.0 and t < 0.0:
                s.twist[e] = min(t + d, 0.0)
                self.back += min(d, -t)
        return out


def install(caps, e: int) -> list:
    """caps: [(ScrewCap, CapHand)] of the open verb, after every other wrapper of their step"""
    rows = []
    for sem, ch in caps:
        r = Row(sem, ch, e)
        sem.step = r.step
        rows.append(r)
    return rows


def uninstall(rows) -> None:
    """before the other wrappers are taken off"""
    for r in rows or []:
        if r.had is _MISSING:
            r.sem.__dict__.pop("step", None)
        else:
            r.sem.step = r.had
