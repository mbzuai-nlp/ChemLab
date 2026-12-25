"""HOST2_SWING_CLEAR=1: a regrip whose open hand met something while it swung back goes a few degrees off it before the hand closes again.

What was wrong.  turn(regrip=True) opens the hand, swings it back round the axis and closes for the next stroke.  Where the swing met something (the elbow a tube rack, a wrist the next bottle) it
stopped there, pressed on it, and closed; the next stroke set out with the arm still pressed, and the contact rule ended it in its first 10 steps (the force that was left chatters by more than the
level, and the path first went back to the arc's own elbow place, which lies in the obstacle).  The whole call ended with it: one stroke of 20 to 88 deg for every call of 450.  In 167 of the 1245
regrip turns of uncaps in run2, run3 and the exams (n of 12-23); tries with such a call succeeded in 16 of 70, the other tries that turned a cap in 160 of 413.  By hand (lab 2, rinse water bottle
beside the rack of 15 mL tubes): five calls in a row, 279 of 450 deg.
What it does.  After a swing that was stopped by a contact the open hand goes forward again by 8 deg of the arc, straight to the arm posture the arc has there - where it passed clear a moment before -
and, when that move is itself stopped, by 16 deg; the strokes that follow stay this side of that place.  Nothing else changes: the contact rule, its level, what a stroke is, what is told.
Both bodies (regrip.py of each).  0 = as before."""
from __future__ import annotations

import math
import os

ENV = "HOST2_SWING_CLEAR"
BACKS = (math.radians(8.0), math.radians(16.0))


def off(at, sign, lo, hi, go) -> tuple:
    """at: where the swing was stopped; sign: the way of the strokes; lo, hi: the arc's ends; go(a, b) -> (reached?, angle, steps) carries the open hand.  -> (angle, steps)"""
    steps = 0
    if os.environ.get(ENV, "0") != "1":
        return at, steps
    for back in BACKS:
        b = min(hi, at + back) if sign > 0 else max(lo, at - back)
        if sign * (b - at) < math.radians(1.0):
            break
        ok, at, n = go(at, b)
        steps += n
        if ok:
            break
    return at, steps
