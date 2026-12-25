"""HOST2_GRIP_END_FACT=1 (default 0): of a small thing held between fingertips the live line of a pick says two numbers of the grip, each only where it is so:
the hand's grip point lies past the thing's end (its axis no longer runs through that point), and the digit that presses least presses with less than 1 N.

Counted on the trained model's own picks that came off and the walk after them (run2, run3, pair test, exams; things under 50 mm wide): grip point past the end: lost 28 of 151, else 73
of 1,052; least digit under 1 N: 17 of 70, else 90 of 1,172.  Bottles: next to never.  No verdict is said: most such grips held."""
from __future__ import annotations

import math
import os

ENV, WIDE_M, LIGHT_N = "HOST2_GRIP_END_FACT", 0.050, 1.0
TIPS = ("tip", "nip", "pinch", "tripod")                               # the shapes that hold between fingertips


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def of(d, shape) -> dict | None:
    """d: _now._pick's line (at = base, top, r, hand, hands with grip and on = [[part, N]]); shape: that hand's.  {"past_mm": over the end, "end": "top" | "base", "least": [digit, N]}, None: nothing to say."""
    if not on() or not d.get("hand") or not d.get("top") or shape not in TIPS or not 0.0 < 2.0 * float(d.get("r") or 0.0) < WIDE_M:
        return None
    row = next((h for h in d.get("hands") or [] if h["hand"] == d["hand"]), None)
    ax = [float(q) - float(p) for p, q in zip(d["at"], d["top"])]
    length = math.hypot(*ax)
    if row is None or length < 1e-6:
        return None
    along, out = sum((float(g) - float(p)) * a for g, p, a in zip(row["grip"], d["at"], ax)) / length, {}
    past = max(along - length, -along)
    if past >= 0.0005:                                                 # it is said in whole millimetres: never "0 mm past"
        out = {"past_mm": 1e3 * past, "end": "top" if along > length else "base"}
    digits = [x for x in row.get("on") or [] if "palm" not in x[0]]
    if len(digits) >= 2:                                               # one digit alone is no grip between fingertips: what else holds it is not known here
        least = min(digits, key=lambda x: x[1])
        if least[1] < LIGHT_N:
            out["least"] = [least[0], float(least[1])]
    return out or None


def words(k) -> str:
    if not k:
        return ""
    s = f"; the hand's grip point is {max(1, round(k['past_mm']))} mm past its {k['end']} end" if k.get("past_mm") else ""
    return s + (f"; {k['least'][0]} presses on it with {k['least'][1]:.1f} N" if k.get("least") else "")
