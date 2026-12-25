"""HOST2_CAP_HAND_PASSES=1 (default 0): the lab's helper lays an open cap where the open hand that takes it up again passes the vessel it came from.

Why.  cap_spot._best takes the nearest free place with room for the fingers beside the cap: often straight before the vessel, 105 mm from middle to middle (lab 2, the copper standard).  A loose cap 17 mm
high is taken with the fingers forward and the palm down (the only ways in which thumb and finger meet its side); the open fingers then reach 90 mm on past the cap, 110 mm over the bench, into the
vessel.  Asked of the robot's own picture of the room there: the open hand does not stand clear 105, 120 or 135 mm straight before the bottle; it does 150 mm and more before it, and beside it
from 80 mm on (middle to middle, the cap not further in than the bottle's middle).
All own recaps of run5 (rounds 1 to 19) and run4 (rounds 36 on), all labs, by this reckoning of where the cap lay: run5 clear 146 of 249 done, not clear 65 of 166; run4 188 of
376 and 81 of 210; within one and the same vessel 18 and 7 points of the share.  Cap in the hand by the third answer: 92 against 70 % and 87 against 76 %.

A cap that the policy's own hand laid stays where it is.  Nothing is moved but the cap that the helper lays anyway; what a place has to be (flat, room, reach of one hand) is asked as before."""
from __future__ import annotations

import os

ENV = "HOST2_CAP_HAND_PASSES"
FRONT_M, SIDE_M, NEARER_M = 0.119, 0.045, 0.075          # air between the cap's middle and a thing's wall: straight on past the cap; to the side of it; to the side of the palm and the wrist behind it
HIGH_M, REACH_M = 0.060, 0.20                            # lower things are passed over; so far back from the cap the palm and the wrist are low


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def clear(xy, ahead, things) -> bool:
    """The open hand, its fingers pointing `ahead` (a level unit vector, from the body to the bench), its grip point over xy: does it pass the things [(x, y, radius)]?"""
    for x, y, r in things:
        dx, dy = x - xy[0], y - xy[1]
        f, side = dx * ahead[0] + dy * ahead[1], abs(dx * ahead[1] - dy * ahead[0]) - r
        if f - r >= FRONT_M or f + r <= -REACH_M:
            continue
        if side < (SIDE_M if f >= -0.005 else NEARER_M):
            return False
    return True


def first(rows, ahead, own, about) -> list:
    """cap_spot's rows (surface, distance, x, y, z), sorted: on each surface those first where the hand passes the vessel (own: x, y, radius, top) and what else stands about (cap_spot.things),
    then those where it passes the vessel; the nearest of them first, as before."""
    x0, y0, r0, top = own

    def rank(row) -> int:
        _low, _d, x, y, z = row
        if top - z >= HIGH_M and not clear((x, y), ahead, [(x0, y0, r0)]):
            return 2
        return 0 if clear((x, y), ahead, [(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), r) for a, b, _lo, hi, r in about if hi - z >= HIGH_M]) else 1
    return sorted(rows, key=lambda q: (q[0], rank(q)))
