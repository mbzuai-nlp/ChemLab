"""HOST2_GRIP_WIDE=1 (default 0; only with HOST2_LEFT_BEHIND=1): the line of a pick's closing whose digits have come to stand much wider apart than the thing is wide says so,
with the count of those grips in the place of the count for all.  The other side of HOST2_GRIP_NARROW.

Such a grip has the thing by an end or a corner and not between its digits: a nip that ends at 39 mm on a lying tube 17 mm across.  Closings to the end on things up to 30 mm wide with thumb and another digit on them, and the lift
of 15 mm or more after them (run5 whole, run6 to 19:45 of 12-24; equal tries once): 10 mm or more wider than the thing left it behind 36 of 42 times (run5 15 of 19, run6 21 of 23;
lying 27 of 31, standing 9 of 11; nine kinds of things); 4 mm to either side of its width 175 of 750; 5 to 9 mm wider 18 of 57: nothing is said there.  The line had "312 of 636".  A thing's widest part counts: a funnel
held round its bowl and a syringe by its flange are no such grips.  Nor is a short thing taken by its two ends (a lying 2 mL vial, 30 mm open, came up 3 of 4 times): nothing is said there.  No advice."""
from __future__ import annotations

import os

ENV, MORE_M, TO_M, ENDS_M = "HOST2_GRIP_WIDE", 0.010, 0.0305, 0.004
LEFT = (36, 42)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def of(sess, out, thing) -> dict | None:
    """{"open_mm", "wide_mm"} of a closing that has ended MORE_M or more wider than the thing of this pick is wide, standing or lying."""
    if not on() or out.get("measured_opening_m") is None:
        return None
    from rua.skills import _facts as F

    d = F.item(sess, thing)
    if d is None:
        return None
    side = [float(c) for c in ((d["spec"] or {}).get("footprint_m") or [])[:2]]                        # a cuvette: from flat to flat, not from corner to corner
    wide, is_open = max(side) if side else 2.0 * float(d["r"]), float(out["measured_opening_m"])
    if abs(is_open - float(d["h"])) <= ENDS_M:                                                           # taken by its two ends (a lying 2 mL vial, 30 mm open): that holds
        return None
    return {"open_mm": round(1e3 * is_open), "wide_mm": round(1e3 * wide)} if 0.0 < wide <= TO_M and is_open - wide >= MORE_M - 1e-9 else None


def words(n) -> str:
    return (f"; its digits stand {n['open_mm']} mm apart on a thing {n['wide_mm']} mm across; in earlier runs {LEFT[0]} of {LEFT[1]} straight lifts from a grip {1e3 * MORE_M:.0f} mm or more wider than "
            "the thing left it behind")
