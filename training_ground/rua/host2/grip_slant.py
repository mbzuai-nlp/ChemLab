"""HOST2_GRIP_SLANT=1 (default 0): the line of a pick's closing on an upright thing that still stands says how far off level its digits press on it, and how often a straight lift from
a grip pressed like that left the thing behind.

The lab's record has the force of every digit on the thing.  713 closings of run3 and run4 (thumb and one more digit on an upright thing, the next move a lift of 15 mm or more; 12-23,
a record of the project): the steeper a digit presses, the more often the thing stays behind or falls.  With two digits: 80 of 449 under 20 deg, 34 of 86 from 20 to 39, 50 of 54 from 40 on
(15 of 15 in run4's first round); with three 11 of 94, 5 of 22, 3 of 8.  A 15 mL tube: 25 of 101 under 20 deg, 19 of 21 above.  Nothing told it: the line gave one share for all grips of two digits."""
from __future__ import annotations

import math
import os
import re

ENV, TILT_DEG, LEAST_N, SAY_DEG = "HOST2_GRIP_SLANT", 10.0, 0.05, 20
LEFT = {2: ((20, 80, 449), (40, 34, 86), (91, 50, 54)), 3: ((20, 11, 94), (40, 5, 22), (91, 3, 8))}      # {digits: ((steepest digit below this, left behind, of), ..)}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def slants(hits, thing) -> dict:
    """{digit: deg off level at which it presses on the thing} from the contacts of a closing (session._hits).  Pure."""
    f = {}
    for h in hits or []:
        d = re.search(r"(thumb|index|middle|ring|pinky)", str(h.get("body_link")))
        if d and h.get("other") == thing and h.get("force_on_body"):
            f[d[1]] = [a + float(b) for a, b in zip(f.get(d[1], (0.0, 0.0, 0.0)), h["force_on_body"])]
    n = {k: math.sqrt(sum(c * c for c in v)) for k, v in f.items()}
    return {k: round(math.degrees(math.asin(min(1.0, abs(v[2]) / n[k])))) for k, v in f.items() if n[k] > LEAST_N}


def of(sess, thing, on_it, out) -> dict | None:
    """For left_behind.grip: the slants of the digits on it, when the thing stands upright and the thumb and one more press on it."""
    if not on() or "thumb" not in on_it or len(on_it) < 2:
        return None
    from rua.host2.room.carry import q2R
    if float(q2R(sess.inner.pose(thing)[1])[2, 2]) < math.cos(math.radians(TILT_DEG)):
        return None
    s = slants(out.get("hit"), thing)
    return s if len(s) >= 2 and "thumb" in s else None


def words(s, digits, counted) -> str:
    """s: slants(); digits: how many are on it; counted: a closing to the end (the earlier runs' grips)."""
    top = max(s.values())
    lo = 0
    for hi, left, n in LEFT.get(digits, ()) if counted else ():
        if top < hi:
            kind = f"with its steepest digit {'under 20' if lo == 0 else '20 to 39' if hi == 40 else '40 or more'} deg off level"
            return f"; they press on it {_each(s)} off level; in earlier runs {left} of {n} straight lifts from a grip of {digits} digits {kind} left the thing behind"
        lo = hi
    return f"; they press on it {_each(s)} off level" if top >= SAY_DEG else ""


def _each(s) -> str:
    k = [d for d in ("thumb", "index", "middle", "ring", "pinky") if d in s]
    return " and ".join([", ".join(f"{s[d]}" for d in k[:-1])] + [f"{s[k[-1]]} deg"])
