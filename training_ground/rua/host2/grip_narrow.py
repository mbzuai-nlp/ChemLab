"""HOST2_GRIP_NARROW=1 (default 0; only with HOST2_LEFT_BEHIND=1): the line of a pick's closing whose digits have come much closer to each other than the thing is wide says so, with the count
of those grips in the place of the count for all.

Such a grip has the thing beside its middle, or in between its two fingers: a pinch on a 23 mm vial that ends at 13 mm.  Closings on seven round things (12 to 30 mm wide, straight walls) and the lift of 15 mm or more after
them (run2, run3, run4 to 12-23 23:49, chord.py): up to 23 mm wide, 5 mm or more narrower than the thing: 94 of 112 left it behind (run4 43 of 45), whatever the angle they press at
(under 20 deg off level 37 of 51); every other grip on them under 20 deg: 151 of 807.  On things 28 to 30 mm wide it makes no difference (15 of 43 against 63 of 200): nothing is said.  The line had both
numbers, far apart, and beside the grip the count of all grips with three digits, 84 of 416 (GRIP_SLANT: 11 of 94): "0 % of its weight, in earlier runs 84 of 416 left it behind", lifted, lost.  No advice."""
from __future__ import annotations

import os

ENV, LEAST_M, FROM_M, TO_M, TILT_DEG = "HOST2_GRIP_NARROW", 0.005, 0.010, 0.0245, 10.0
LEFT = (94, 112)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def of(sess, out, thing) -> dict | None:
    """{"open_mm", "wide_mm"} of a closing that has ended LEAST_M or more narrower than the round, upright, straight thing of this pick is wide.  Not of a cuvette (18 mm from corner to corner, 12.5 mm
    across its flats: held at 12 mm by 13 of 13) nor of a tube taller than _band.TALL_M (the adsorption tube: a 20 mm bulb under a 12 mm stem): they are held by a narrower part."""
    if not on() or out.get("measured_opening_m") is None:
        return None
    from rua.skills import _band as GB, _facts as F

    d = F.item(sess, thing)
    if d is None or (d["spec"] or {}).get("footprint_m") or float(d["h"]) > GB.TALL_M or float(d["tilt"]) >= TILT_DEG:
        return None
    wide, is_open = 2.0 * float(d["r"]), float(out["measured_opening_m"])
    return {"open_mm": round(1e3 * is_open), "wide_mm": round(1e3 * wide)} if FROM_M <= wide <= TO_M and wide - is_open >= LEAST_M else None


def words(n) -> str:
    return (f"; its digits stand {n['open_mm']} mm apart on a thing {n['wide_mm']} mm across; in earlier runs {LEFT[0]} of {LEFT[1]} straight lifts from a grip {1e3 * LEAST_M:.0f} mm or more narrower than "
            "the thing left it behind")
