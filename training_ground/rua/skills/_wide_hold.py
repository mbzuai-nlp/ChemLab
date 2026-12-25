"""HOST2_WIDE_HOLD=1 (default 0): a pick of a standing round thing 80 mm wide or more: where its middle has to be for a closing hand's thumb and fingers to face each other on it,
and up to which height of the hand its fingers stay on its upright wall.

Why.  A litre bottle is 101 mm across.  The text says "grip point", the policy sends that to the bottle's middle (58 of 59 recorded grips within 15 mm): as power closes the fingers meet the bottle first, push it 14 to
29 mm and stop 113 to 126 mm apart, in front of its widest part.
By hand (slot 65, 12-24 19:22 to 20:41), a full bottle (1482 g), palm left or right, both hands, 95 to 150 mm over its base, how much further out from the palm than the grip point its middle was:
0 to 14 mm 1 of 10 held, 17 mm 7 of 9 (the 2 lost 140 mm over its base), 20 to 30 mm 8 of 9 (the lost one 140 mm over it), 36 mm 1 of 2.  Pinch, coming in from the side the palm faces, 0 to 8 mm: 6 of 6; at 150 mm over the base 0 of 2.
An almost empty bottle (499 g) up to 130 mm over its base: 8 of 8, wherever its middle was; at 150 and 155 mm the upper finger stood on its shoulder, 39 deg off level: 1 of 5.
Records (run5, run6; the two samples), 101 mm bottles in power from the side: over 130 mm lost 22 of 26, up to 130 mm 15 of 33; 86 and 91 mm bottles: middle under 5 mm out 20 of 103, 15 mm and more 2 of 33.
A full 91 mm jar (1097 g; lab 3, 22:20 to 22:30): power 24 mm out 6 of 6, its middle at the grip point 2 of 5; pinch 5 mm out 3 of 3.
A hand that did not know what the switch says (101 mm bottles, power from the side): with it 5 of the 5 it closed on them held for 5 s, without it 0 of 5; pinch 0 of 5 with and without it: it came
straight along its fingers and pushed the bottle: so the sentence on pinch.
Things under 80 mm: the fingers push them into place and they stay (the count): nothing said.
Said: where this hand holds such a thing and how far up its wall is straight, no counts, no advice.  A body whose closing module has no wide_out: nothing."""
from __future__ import annotations

import math
import os

ENV = "HOST2_WIDE_HOLD"
WIDE_MM, LEANS_DEG, SHAPES = 80.0, 3.0, ("power", "pinch")
SIDE = (("left", 90.0), ("right", -90.0))                  # palm left / palm right with the fingers forward: the hand's roll (either hand)
PUSHES_MM = 95.0                                           # pinch opens 126 mm: of 8 pinches that came straight along their fingers to a 101 mm bottle (3 of an earlier check, 5 of the blind hand) 7 pushed it 53 to 93 mm, 1 stopped at its wall
SAME_MM = 5.0                                              # a litre bottle's straight wall is 94 mm across below and 98 mm under its shoulder
EDGE_M = 0.003                                             # a finger's touch this near to the end of the upright wall is on the end (as _band.UNDER_MM)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def upright_to(sess, d) -> float | None:
    """How far above its base (m) its wall has its full width, measured on the thing in the scene (_widths.measure, four rays a height); None: not known."""
    from . import _widths as W

    kept = sess.__dict__.setdefault("_wide_wall", {})
    if d["n"] not in kept:
        prof = W.measure(sess, d) or []
        full = max((w for _s, w in prof), default=0.0)
        at_full = [s for s, w in prof if full > 0.0 and w >= full - 1e-3 * SAME_MM]
        kept[d["n"]] = None if not at_full else float(d["h"]) if at_full[-1] >= float(d["h"]) - 0.006 else at_full[-1] + 0.5 * W.STEP_M
    return kept[d["n"]]


def touches(C, shape, wide_mm) -> tuple | None:
    """(lowest, highest) touch of its digits on an upright wall, mm over the grip point, palm to the side."""
    m = C.meets(shape, float(round(wide_mm)), 170.0, tuple(C.up_in_hand(0.0, -90.0)))
    z = [v[2] for v in ((m or {"rows": {}})["rows"].get(0) or {}).values() if v is not None]
    return (min(z), max(z)) if len(z) >= 2 else None


def line(sess, cid, d) -> str:
    """The sentences behind a pick's lowest heights; "" where there is nothing to say."""
    if not on() or (getattr(sess, "step", None) or {}).get("verb_class") != "pick" or d.get("held") or not d.get("r") or 2e3 * float(d["r"]) < WIDE_MM or float(d.get("tilt") or 0.0) >= LEANS_DEG:
        return ""
    if (d.get("spec") or {}).get("footprint_m"):          # not round
        return ""
    from . import _facts as F

    C, wide = F.closing(sess), 2e3 * float(d["r"])
    if C is None or not hasattr(C, "wide_out") or not hasattr(C, "meets"):
        return ""
    T = C.low_table()
    mids = {s: m for s in SHAPES if T.get(s, {}).get("opens_mm", 0.0) >= wide + 3.0 and (m := C.wide_out(s, wide)) is not None}
    if not mids:
        return ""
    b, top = F.at(sess, d["base"]), F.at(sess, d["top"])
    y = lambda s, roll: b[1] - math.copysign(1e-3 * mids[s], roll)                                                     # palm left faces +y: its middle is on that side of the grip point  # noqa: E731
    out = (f" A closed hand holds something {wide:.0f} mm across with its middle further out from the palm than the grip point: " + ", ".join(f"{s} {m:.0f} mm" for s, m in mids.items())
           + f" (measured on bottles 91 and 101 mm across). For {cid}, fingers forward, that is the grip point at y " + "; ".join(", ".join(f"{y(s, roll):.3f} ({s})" for s in mids) + f" with the palm {n}" for n, roll in SIDE)
           + f". With the grip point at y {b[1]:.3f}, its own middle, power's fingers meet it first and push it away.")
    if "pinch" in mids and wide >= PUSHES_MM:
        out += " Pinch moved straight along its fingers pushes something this wide in front of it; from the side the palm faces its open fingers pass round it."
    try:
        up = upright_to(sess, d)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] wide_hold: not measured: {exc!r}"[:300], flush=True)
        up = None
    hi = {s: t[1] for s in mids if (t := touches(C, s, wide)) is not None}
    if up is not None and hi and b[2] + up < top[2] - 0.005:
        out += (f" Its wall goes straight up to z {b[2] + up:.3f} and narrows above that; with the palm left or right the upper finger is still on the straight part with the grip point up to "
                + ", ".join(f"z {b[2] + up - 1e-3 * h - EDGE_M:.3f} ({s})" for s, h in hi.items()) + ".")
    return out


def behind(sess, cid, d, s) -> str | None:
    """_facts.low_line's line with the sentences behind it; as it was otherwise."""
    if not on() or not s:
        return s
    try:
        return s + line(sess, cid, d)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] wide_hold: not asked: {exc!r}"[:300], flush=True)
        return s
