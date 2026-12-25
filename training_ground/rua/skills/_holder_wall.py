"""HOST2_HOLDER_WALL=1 (default 0; the simulator reads it): the line "Between the robot and X (.. heights of what lies there up to its top)" gives a rack or a tube holder by its top, not by the
bottom of its bores.

The line looks down every 10 mm and leaves out a height that one look alone has: the walls between two bores (2 to 9 mm) went, the bottoms stayed.  "from x 0.50 z 0.908 (holder_tube_shimadzu_tocl_sample)"
(water panel k 111), "from x 0.46 z 0.903 (holder_quant_r15)", where the same messages say "which reaches up to z 0.972 round it", "up to z 0.983": 134 of 159 such mentions in run6's first messages of 12-24
20:44 to 21:57.  A tube carried level at that height meets the wall.  And a bore's bottom within 12 mm of the bench was counted to the bench.
Now: a rack or holder is a stretch of its own; over it the line is looked at every 2 mm, and the highest point it meets there is said, once for the whole of it.  Measured heights only."""
from __future__ import annotations

import os

ENV, STEP_M, BEFORE_M = "HOST2_HOLDER_WALL", 0.002, 0.010


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _root(who) -> str:
    return str(who).split("/")[0]


def other(a, b) -> bool:
    """Is one of two bodies a rack or holder and the other another thing?  (A bore's bottom 3 mm over the bench was taken for more of the bench: no word of the rack.)"""
    a, b = _root(a), _root(b)
    return a != b and (a.startswith("holder_") or b.startswith("holder_"))


def tops(rows, look, x_end) -> list:
    """rows: [[x where it starts, height, body, looks]] along the line; look(x) -> (height, body): the look straight down at x; x_end: where the line ends.  Pieces of one rack or holder that follow each other become
    one, with the highest height the line meets on it; everything else as it was."""
    out = []
    for r in rows:
        if out and _root(r[2]).startswith("holder_") and _root(out[-1][2]) == _root(r[2]):
            out[-1][1], out[-1][3] = max(out[-1][1], r[1]), out[-1][3] + r[3]
        else:
            out.append(list(r))
    for i, r in enumerate(out):
        name = _root(r[2])
        if not name.startswith("holder_"):
            continue
        a, b = r[0] - BEFORE_M, out[i + 1][0] if i + 1 < len(out) else x_end
        for k in range(int(round((b - a) / STEP_M)) + 1):
            h, who = look(min(a + k * STEP_M, x_end))
            if _root(who) == name:
                r[1] = max(r[1], h)
    return out
