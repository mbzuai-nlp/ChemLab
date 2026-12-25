"""HOST2_SWIRL_SIDE=1, default 0: how far beside its place the held vessel is, in the swirl's [target] line: "in the right hand, 36 mm above and 10 mm beside the place where it stood".

The line told the height only; a vessel 2 mm above its ring and 15 mm beside it read like one that is nearly back (recorded: tubes let go with the hand more than 5 mm beside the told place 1 of 15 done, within 5 mm 26 of
32).  The number is measured already (_now._thing side_mm: the lowest point's distance from where it stood, level).

Asked of the served policy (it_0021): NO GAIN SHOWN.  First turn after the two rounds, 89 starts x 4: right place and let go 153 of 356 as now, 130 with the sentence (paired -0.065, -0.124 to -0.006); hand
within 5 mm 231 and 243.  Low and beside, 18 starts x 8: 10 and 10 of 72.  A true fact that a fresh policy may learn from; not a repair."""
from __future__ import annotations

import os
import re

FROM_MM = 3.0                            # nearer than this it is not said: a held thing hangs a little beside its place at every lift
_STOOD = re.compile(r"((?:[\d.]+) mm (?:above|below)) where it stood")


def on() -> bool:
    return os.environ.get("HOST2_SWIRL_SIDE", "0") == "1"


def say(d: dict, s: str) -> str:
    """The sentence s of _now._stands with the level distance in it; s itself with the switch off, for a vessel in no hand (its line says the distance already) and where there is nothing to say."""
    side = d.get("side_mm")
    if not on() or side is None or float(side) < FROM_MM or not (d.get("hand") or d.get("held")):
        return s
    return _STOOD.sub(lambda m: f"{m[1]} and {float(side):.0f} mm beside the place where it stood", s, count=1)
