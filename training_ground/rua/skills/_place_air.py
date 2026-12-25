"""(found by earlier checks): HOST2_PLACE_AIR=1 (default 0 = the words as before): the told place of a held thing, a few mm over its seat, where at the seat itself NO turn of
the hand is clear.

The text asks the turns (_facts.clear_turn) with the thing's foot at exactly its seat.  There a finger under the grip point is a few mm inside what the seat stands in, at every turn: the photometer's cell, the GC's sampler.
A few mm higher some turns are clear, and from there the thing goes in when it is let go (20:36: cuvette, yaw -90, let go 5 mm over the seat: 3 of 3; turned as it was held, let down from over it: 0 of 2).
Before, only the hand turned as it is held was asked higher (_clear_turn.ABOVE_M, from 10 mm on), and that height was told as no place.

Asked only when no turn is clear at the seat, nor beside it where the judge takes that; only the turns that are nearly clear there (move()'s own answer says how far they are inside).  The lowest height first, then the nearest turn,
asked TOUCH_M lower than told: the check lets 4 mm of overlap pass, and at places told at the very height it let pass the hand met the GC or was refused (slot 70, 21:26 to 21:45), also because a told number is rounded to 1 mm, 1 deg.
How high: an instrument's seat takes hold of a thing within 10 mm in height; run4, rounds 1 to 4: let go within 10 mm over what bore it 221 of 255 done, over 10 to 30 mm 16 of 40 (rows/HOST2_BELOW_IT.md).
Facts; no judge, no motion, no body is named here."""
from __future__ import annotations

import os

ENV = "HOST2_PLACE_AIR"
UP_M = (0.005, 0.008, 0.010)
TOUCH_M = 0.004         # the overlap that check lets pass (_twohand/around.py GOAL_DEEP_M)
BACK_MM = 15.0          # a pose this much further inside than it is lifted cannot be clear: move() counts "clear again" 6 mm off, in steps of 5, from 4 mm of overlap on


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def nearly(rows, up_m) -> list:
    """The turns worth asking up_m higher, the nearest first: at the seat the hand is only a little inside something there, or clear with no way to it."""
    def far(r):
        return 0.0 if r.get("why") == "in_the_way" else float(r["back_mm"] if r.get("back_mm") else r["mm"] if r.get("mm") is not None else 1e9) if r.get("why") == "goal_inside" else 1e9
    return [r["turn"] for r in sorted(rows, key=lambda r: abs(r["turn"])) if far(r) <= 1e3 * up_m + BACK_MM]


def find(sess, d, h, goal_w, rows) -> dict | None:
    """{turn, up_m} of the lowest height at which the hand stands clear at one of those turns and move() would go there; None: none."""
    from . import _clear_turn as CT

    turns = nearly(rows or [], UP_M[-1] - TOUCH_M)
    r = CT.beside(sess.inner, sess.bs, sess.ad, d["n"], h, [float(c) for c in goal_w], [(0.0, 0.0, u - TOUCH_M) for u in UP_M], turns) if turns else None
    return {"turn": r["turn"], "up_m": round(float(r["off"][2]) + TOUCH_M, 4)} if r and r["free"] else None


def said(sess, d, h, v, goal_w, why, there_at, xyz_of) -> str | None:
    """hand_at's line for that place, or None; the [target] line is told the same turn and height.  v: from the thing's foot to that hand's point; there_at, xyz_of: hand_at's own rounding."""
    from . import _facts as F, _fit_upright as FU

    up = find(sess, d, h, goal_w, getattr(sess, "_place_rows", None))
    if up is None:
        return None
    pose = F.turned_pose(sess, d, h, v, up["turn"], fine=True) if FU.limit(sess, d, goal_w) is not None else F.turned_pose(sess, d, h, v, up["turn"])
    if pose is None:
        return None
    off = [0.0, 0.0, up["up_m"]]
    spot = [float(a) + b for a, b in zip(there_at(sess, goal_w), off)]
    F._turn_told(sess, h, pose[0], off)
    return sentence(h, pose[0], up["up_m"], xyz_of(spot), xyz_of([float(a) + b for a, b in zip(pose[1], spot)]), why)


def sentence(h, ypr, up_m, foot, hand, why) -> str:
    """The start facts' line (rua/host2/first_text.py _place reads its first half as it reads the one of a spot beside the place)."""
    return (f"It stands upright with the {h} hand at yaw_deg {ypr[0]}, pitch_deg {ypr[1]}, roll_deg {ypr[2]}; turned so, its base centre is {1e3 * up_m:.0f} mm above its place, at {foot}, when that hand's xyz is {hand}. "
            f"With its base centre exactly at its place no turn of that hand is clear from where the robot stands (turned as now: {why}); let go {1e3 * up_m:.0f} mm above it, it comes down by itself.")


def target_words(hand, up_mm, xyz, turn) -> str:
    """The [target] line: at that point of the hand it is still in the hand and up_mm above its place."""
    return f"; it is not in its place now: it stands upright {up_mm:.0f} mm above it once the {hand} hand is at {xyz}, {turn}"
