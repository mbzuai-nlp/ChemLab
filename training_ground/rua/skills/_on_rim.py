"""HOST2_RIM_TRUE (default 0): a pipette's end that stands ON a vessel's rim is told so.

"Inside" and "over the opening" went by the opening's radius and 4 mm more (the reward's slack), not by the hole and the tip's own thickness: a tip on the glass read "inside acid_2pct, 0.1 mm below its rim,
not in the draw place: 100 mm above the liquid's surface" (run6: 16 of 16 answers pressed it down, 0 of 13 such tries done).  Here: how far beside the middle it stands, how far
beside it still goes in (the mouth's radius less that of the tip's end, both the scene's own numbers), and first the place over the middle, as for a tip beside the vessel."""
from __future__ import annotations

import math
import os

ON_MM, MORE_MM = 2.5, 0.5        # so high over or under the rim's height it stands on the glass; so much beside the free room is no longer the free room (its lean, the glass's facets)


def on() -> bool:
    return os.environ.get("HOST2_RIM_TRUE", "0") == "1"


def end_r(tool_) -> float | None:
    """The radius of the thin end of a pipette (its lowest cylinder), m; None: not known"""
    c = [(float(p[1][2]) - 0.5 * float(p[2][1]), float(p[2][0])) for p in ((getattr(tool_, "spec", None) or {}).get("parts") or {}).values() if p[0] == "cyl"]
    return min(c)[1] if c else None


def add(m, tu, ph, g, work) -> dict:
    """The fields of the opening's look m that at() and words() read: beside the middle, and the room there (mm)."""
    if on() and m and getattr(tu, "verb", None) == "pipette":
        r = end_r(tu.tool)
        if r is not None:
            m["side_mm"] = 1e3 * math.dist([float(c) for c in work[:2]], [float(c) for c in g[:2]])
            m["fits_mm"] = 1e3 * max(0.0, float(tu.T.interior(ph.holder.type_id).mouth_r()) - r)
    return m


def at(m, now=None) -> bool:
    """On the glass of the rim or over it, where the look as before says "inside" or "over the opening"; never where the lab's own check says the place is right."""
    return bool(m) and "fits_mm" in m and m["off_mm"] <= 0.0 and m["up_mm"] >= -ON_MM and m["side_mm"] > m["fits_mm"] + MORE_MM and not (now and now.get("ok"))


def words(m, end, vessel, num) -> str:
    s = f"; now {end} is " + (f"on the glass of the rim of {vessel}" if m["up_mm"] <= ON_MM else f"over the glass of the rim of {vessel}, {num(m['up_mm'])} mm above it")
    return s + f", not over its opening: {num(m['side_mm'])} mm beside the middle; it goes in up to {num(m['fits_mm'])} mm beside the middle"
