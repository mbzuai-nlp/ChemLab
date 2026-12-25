"""(20:25: what is it that loses the NMR tubes?): HOST2_ALONG_FACT=1 (default 0): the ways of holding a hand in which thumb and finger come together ALONG the length of a thin standing
thing, one above the other, are not in a pick's list of heights any more, where another way remains.  Nothing is said of it: a first version had the sentence "Thumb and finger come together along its length, one above
the other, not on two sides of it: tip with fingers forward-down, palm down; .." behind the list, and the policy did what it named: 9 of 11 first replies to recorded messages, 0 of 10 with the list alone
(it_0008; "the advised approach for a slim vertical tube", it wrote).

Why: with the fingers down the line on which tip and nip close runs 20 to 24 deg off the vertical, that of tip with the fingers forward-down (pitch 45) 23.  The list for an NMR tube in the hood's clamp ended "fingers down, palm back: tip 1.048, nip 1.114", the left hand's lowest height, and the head of low_line says "close on a thing 5 mm across any way round".  run3 and run4, first closing with thumb and finger on a standing tube: fingers down 1 of 16
picked up (the fingers "stop on it" 30 to 50 mm open, the tube falls at the first lift), tip at pitch 45 2 of 19, nip at pitch 45 (66 deg off, it stays in the list) 5 of 5, palm to the side with tip 31 of 37.  How far apart the two press in the other ways is HOST2_GRIP_APART's to say.

Worked out from the hand's own pads (closing._pad): a body whose closing has none keeps its list.  Which things (run3 and run4, first closing under 30 deg off the thing's length): NMR tubes 3 of 37 picked up, 15 and 50 mL tubes 0 of 10 (closed across 120 of 176).
Short ones keep their list: 2 mL vials, cuvettes, 20 mL vials (32 to 77 mm tall) 6 of 8, and their first replies take such a way in 3 of 213.

=2: as 1, and the ways in which the thumb passes beside a thing this thin (up to 10 mm) and the finger alone comes to press on it: nip with the palm to the side, the way named as the LOWEST
for an NMR tube in a clamp ("palm right: nip 1.162, tip 1.190").  run3 and run4, closings with the grip point within 5 mm of a standing tube's axis: nip from the side had thumb
and finger on it 1 of 37 times (the finger alone 33), tip 41 of 45.  From the hand's own shape (closing.meets): for 5 and 7 mm nip's thumb meets nothing at any height there; from 10 mm on it does.
Hands pitched more than 27 deg keep their list: the shape says the same of nip at 45 deg, the records do not (both 5 of 9)."""
from __future__ import annotations

import functools
import math
import os

ENV, THIN_M, ALONG_DEG, NEARLY_SHUT, LEVEL = "HOST2_ALONG_FACT", 0.010, 30.0, 0.8, 0.45
TALL_M, WIDE_M = 0.100, 0.032                                          # and what is at least this tall and at most this wide: 15 and 50 mL tubes, Autosorb tubes


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


@functools.lru_cache(maxsize=None)
def line(C, shape) -> tuple | None:
    """The unit vector from the thumb's pad to the finger's (the middle of two), hand frame of the left hand, nearly shut; None: the body does not say."""
    pad, spec = getattr(C, "_pad", None), getattr(C, "S", None)
    if pad is None or spec is None or shape not in getattr(spec, "SHAPES", {}):
        return None
    f = getattr(spec, "OPPOSING", {}).get(shape)
    if f is None:                                                      # power and pinch: thumb against two fingers, nothing this thin stays in them (closing.slips)
        return None
    try:
        p = [[float(c) for c in pad(shape, NEARLY_SHUT, k)] for k in ("thumb", *f)]
    except Exception:  # noqa: BLE001 - a shape with no closing of its own
        return None
    v = [sum(q[i] for q in p[1:]) / len(f) - p[0][i] for i in range(3)]
    n = math.hypot(*v)
    return tuple(c / n for c in v) if n > 1e-6 else None


def long(wide_m, tall_m=0.0) -> bool:
    return wide_m <= THIN_M or wide_m <= WIDE_M and tall_m >= TALL_M


def beside(C, shape, up, wide_m) -> bool:
    """=2: does a closing hand held so have its finger alone on an upright thing this wide, its thumb beside it?"""
    if os.environ.get(ENV, "0") != "2" or wide_m > THIN_M or abs(float(up[0])) > LEVEL or not hasattr(C, "meets") or shape not in getattr(getattr(C, "S", None), "SHAPES", {}):
        return False
    m = C.meets(shape, float(round(1e3 * wide_m)), 60.0, tuple(round(float(x) / 0.02) * 0.02 for x in up))
    r = list((m or {}).get("rows", {}).values())
    return any(v for row in r for k, v in row.items() if k != "thumb") and not any(row.get("thumb") for row in r)


def out(C, shape, up, wide_m, tall_m=0.0) -> bool:
    """Is this way left out?  up: the vertical in the hand's frame (closing.up_in_hand, or the third row of its turn; the left and the right hand's differ in y: 8 deg at most here).  Never with the switch at 0."""
    return along(C, shape, up, wide_m, tall_m) or beside(C, shape, up, wide_m)


def along(C, shape, up, wide_m, tall_m=0.0) -> bool:
    v = line(C, shape) if on() and long(wide_m, tall_m) else None
    return v is not None and abs(sum(a * float(b) for a, b in zip(v, up))) >= math.cos(math.radians(ALONG_DEG))


def said(text, C, shapes, wide_m, tall_m) -> str:
    """(run4: 29 of 35 closings of nip from the side on an NMR tube had the finger alone on it, under "tip and nip close on a thing 5 mm across any way round"): of a thing some of whose ways
    are left out of the list the words "any way round" are not true; they go, nothing comes in their place."""
    if not on() or not any(out(C, k, C.up_in_hand(p, r), wide_m, tall_m) for k in shapes for _w, p, r in C.WAYS):
        return text
    return text.replace(" any way round", "", 1)
