"""HOST2_GRIP_APART=1 (default 0): a pick's facts say how much higher the finger of a closing hand presses on a standing thing than its thumb, per shape and way of
holding the hand, and what became of earlier lifts by how steep the line between the two touches stood.

Why: 804 recorded lifts of 15 mm or more from a grip of thumb and another digit on an upright thing (run3 and run4).  Where both digits push near level (under 40 deg), the
line between the touches decides: up to 30 deg from level 68 of 415 lifts lost the thing or brought it up leaning 30 deg or more, 30 to 45 deg 38 of 131, over 45 deg 42 of 75; the same in run3 and run4, palm
down and palm to the side; NMR tubes, counted apart: up to 45 deg 3 of 36, over 45 deg 28 of 68 (out of the clamp with the hand pitched 45 deg or pointing down: 25 of 25).  The pads' friction is 0.75 (37 deg): two pushes on a steeper line cannot hold each other.  A level hand (pitch 0) presses
with its finger 15 to 23 mm (nip) or 30 to 42 mm (tip) over its thumb, with pitch_deg 15 at 0 to 8 mm; that, not the pitch itself, is why level hands lost 138 of 349 first lifts and hands at 10 to 22
deg 6 of 138.  The facts named "yaw 90, pitch 0, tip z 1.050" for a 23 mm tube on the balance: lost 7 of 7 there, both digits on its wall, 36 mm apart in height (_band.py calls that height good).

Worked out from the hand's own shape (closing.meets of the body), checked against 200 recorded closings: 50 mL tube tip 42 mm (recorded 35), nip 23 (22), at pitch 15 8 (17, 2 closings) and 6 (6); 15 mL
tube nip 19 (16); NMR tube tip 24 (22), at pitch 15 -1 (-1).  No advice.  Not said: things lower than 1.2 times their width (crucibles: at the told heights a level hand lost 2 of 21, a pitched one
2 of 14) or wider than 62 mm, a thing that leans or lies in a hand."""
from __future__ import annotations

import math
import os
import re

ENV = "HOST2_GRIP_APART"
THIN_MM, WIDE_MM, TALL = 4.0, 62.0, 1.2
NEAR_ROWS = 36                                             # heights of the grip point over the middle of the piece of wall looked at (mm) among which the touches farthest from its two edges are taken


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def apart(C, shape, up, wide_mm) -> float | None:
    """How much higher (mm) the finger (the mean of two) touches a straight upright wall than the thumb; None: not both touch it.  Pure."""
    m = C.meets(shape, float(round(wide_mm)), 60.0, tuple(round(float(x) / 0.02) * 0.02 for x in up))      # the numbers _band.py asks with: worked out once for both
    best = None
    for over, row in (m or {"rows": {}})["rows"].items():
        z = {f: v[2] for f, v in row.items() if v is not None}
        if "thumb" not in z or len(z) < len(row) or abs(over) > NEAR_ROWS:
            continue
        room = 30.0 - max(abs(v) for v in z.values())
        if best is None or room > best[0]:
            f = [v for k, v in z.items() if k != "thumb"]
            best = (room, sum(f) / len(f) - z["thumb"])
    return None if best is None or best[0] <= 0.5 else float(best[1])


def slope(C, shape, up, wide_mm) -> int | None:
    """The same as deg off level of the line from the thumb's touch to the finger's (minus: the finger lower): two levels of the wall this far apart, one thing's width between them."""
    v = apart(C, shape, up, wide_mm)
    return None if v is None else int(round(math.degrees(math.atan2(v, float(wide_mm)))))


def tag(C, shape, up, wide_mm) -> str:
    """Behind a height of _band.py's or _low_now.py's list: " (slope 42)"; "" with the switch off or where it is not known.  behind() says what it means."""
    v = slope(C, shape, up, wide_mm) if on() else None
    return "" if v is None else f" (slope {v})"


def of(d, wide_mm) -> bool:
    """Is it said of this thing: standing, 4 to 62 mm wide, at least 1.2 times as tall?"""
    return not d.get("held") and float(d.get("tilt") or 0.0) < 20.0 and THIN_MM <= wide_mm <= WIDE_MM and 1e3 * abs(float(d["top"][2]) - float(d["base"][2])) >= TALL * wide_mm


def say(C, d, zz, pr, wide_mm) -> str | None:
    """"nip 1.162 (slope 3), tip 1.190 (slope -4)" of [(z, shape)] with the hand held so (pr: pitch and roll of closing.WAYS); None: the switch is off, or nothing to say of this thing: as before."""
    if not on() or not hasattr(C, "meets") or not of(d, wide_mm):
        return None
    try:
        return ", ".join(f"{k} {z:.3f}" + tag(C, k, C.up_in_hand(*pr), wide_mm) for z, k in zz)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] apart_grip: not asked: {exc!r}"[:300], flush=True)
        return None


def words() -> str:
    """What the numbers mean.  No counts of earlier lifts (they are no fact of the scene): lost 68 of 415 up to 30 deg, 38 of 131 up to 45, 42 of 75 over; things under
    8 mm wide 3 of 36 up to 45 deg, 28 of 68 over (run3 + run4).  Only behind a list that has slopes: a way of the hand that is not in the list is not named here."""
    return "slope: how many deg off level the line from the thumb's touch to the finger's is (minus: the finger lower)."


def behind(sess, cid, d, s) -> str | None:
    """The height line of a pick with what its slopes mean behind it; as it was otherwise.  one line with HOST2_GRIP_BAND; an earlier check: the slope itself, nothing to be converted."""
    if not on() or not s or " (slope " not in s:
        return s
    from . import _taking as TK                                              # HOST2_TAKE_FACTS: a pick, or a swirl, which begins with one

    if not TK.takes(sess):      # in an uncap the slopes stood and nothing said what they are; there the line is about the way down beside the bottle
        return re.sub(r" \(slope -?\d+\)", "", s)
    return s + " " + words()
