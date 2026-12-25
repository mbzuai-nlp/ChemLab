"""HOST2_GLASS_OR_CAP=1 (default 0): a pick of a standing bottle with its cap on: which part of it the closing digits meet, the glass or the cap, behind the line that says
how low an open hand gets there.

Why.  That line names a height for every way of the hand alike.  Of 754 recorded closings of thumb and a finger on capped bottles in picks (run2, run3, run4, all labs) 362 had the thumb or every finger on
the cap; 20 of the 79 lifts out of such a grip took the bottle along, 302 of 334 with thumb and a finger on the glass.  With the palm down at the heights named a finger comes down on the cap's top edge
(6 of 209 closings had a finger on the glass), with the palm to the side the two sides are met below the cap (209 of 216 where the numbers here say so).
Worked out from the hand's own shape (bodies/<body>/parts_met.py), no advice.  Not said: vessels up to 32 mm wide (the HOST2_GRIP_BAND has them), open ones, leaning ones, what stands in a rack or an
instrument, and the hand 45 deg down (there the numbers are right in 10 of 15 only).  A body without parts_met.py says nothing."""
from __future__ import annotations

import importlib
import os

ENV, WIDE_MM = "HOST2_GLASS_OR_CAP", 32.0
SHAPES = ("pinch", "power")
SIDE, OVER = "palm sideways", (("palm down", "fingers forward, palm down"), ("pitch 15", "the same with pitch_deg 15"), ("pointing down", "fingers down"))


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def note(d, shape, way, z) -> None:
    """The lowest height the line names for a shape and a way of the hand."""
    if on():
        d.setdefault("_named", {})[(shape, way)] = float(z)


def behind(sess, cid, d, s):
    """low_line's sentence with this one behind it."""
    if not on() or not s or (getattr(sess, "step", None) or {}).get("verb_class") != "pick":
        return s
    try:
        t = line(sess, cid, d)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] glass_or_cap: not asked: {exc!r}"[:300], flush=True)
        t = ""
    return f"{s} {t}" if t else s


def line(sess, cid, d) -> str:
    from . import _facts as F

    C, cap, lows = F.closing(sess), d.get("cap"), d.get("_named")
    if C is None or not lows or not cap or not cap["on"] or d.get("held") or 2e3 * float(d["r"]) <= WIDE_MM:
        return ""
    try:
        PM = importlib.import_module(C.__name__.rpartition(".")[0] + ".parts_met")
    except ImportError:
        return ""
    foot, lo, top = (F.at(sess, p)[2] for p in (d["base"], cap["lo"], cap["hi"]))
    from . import _shoulder as SH                                                            # HOST2_CAP_SHOULDER: the glass as it is, not one cylinder up to the cap
    ol = SH.outline(sess, d, int(round(1e3 * (lo - foot))))
    return words(C, PM, cid, foot, lo, top, 1e3 * float(d["r"]), 1e3 * float(cap["r"]), lows, *((ol,) if ol else ()))


def words(C, PM, cid, foot, cap_z, top, glass_mm, cap_mm, lows, outline=None) -> str:
    up = {w: tuple(round(float(x), 3) for x in C.up_in_hand(p, r)) for w, p, r in C.WAYS}
    mm = lambda z: int(round(1e3 * (z - foot)))                         # noqa: E731

    def met(shape, way, a, b):
        return PM.both_on_glass(shape, up[way], round(glass_mm, 1), round(cap_mm, 1), mm(cap_z), mm(top), a, b, *((outline,) if outline else ()))
    side, none, over = {}, [], []
    for s in SHAPES:
        z = lows.get((s, SIDE))
        if z is None or mm(z) > mm(top):
            continue
        sure = met(s, SIDE, mm(z), mm(top))[1]
        n = next((i for i, ok in enumerate(sure) if not ok), len(sure))
        if n:
            side.setdefault(round(foot + 1e-3 * (mm(z) + n - 1), 3), []).append(s)
        else:
            none.append(s)
    for way, say in OVER:
        v = [s for s in SHAPES if (s, way) in lows and not any(met(s, way, mm(lows[(s, way)]), mm(lows[(s, way)]))[0])]
        if v:
            over.append((say, v))
    if not side and not over:
        return ""
    from . import _cold as CR                                                                # HOST2_COLD_READ: that height is over the end of the glass: why it can be
    t = f"Its cap begins at z {cap_z:.3f}, the glass is below. "
    low = " (they press under the grip point)" if CR.on() and any(z >= cap_z for z in side) else ""                                  # (21:22: no rates of earlier lifts here; they stand at the top of this file)
    if len(side) == 1 and not none and over and {tuple(v) for _s, v in over} == {tuple(next(iter(side.values())))}:      # the same shapes everywhere are named once
        z, v = next(iter(side.items()))
        k = [x for x, _v in over]
        level = "palm down (level or pitch_deg 15)" if OVER[0][1] in k and OVER[1][1] in k else "palm down" if OVER[0][1] in k else "palm down with pitch_deg 15" if OVER[1][1] in k else ""
        say = " or ".join(x for x in (level, OVER[2][1] if OVER[2][1] in k else "") if x)
        return (f"{t}In {' and '.join(v)}: fingers forward, palm left or right, thumb and a finger both close on the glass{low} with the grip point at z {z:.3f} or lower; "
                f"at the lowest heights named above, {say}, the thumb or every finger closes on the cap instead.")
    if side:
        t += "Fingers forward, palm left or right: the thumb and a finger both close on the glass" + low + " with the grip point no higher than " + ", ".join(f"z {z:.3f} ({' and '.join(v)})" for z, v in side.items())
        t += f"; {' and '.join(none)}: at no height. " if none else ". "
    if over:
        t += f"At the lowest height named above the thumb or every finger closes on the cap instead: {'; '.join(x + ' (' + ' and '.join(v) + ')' for x, v in over)}."
    return t.strip()
