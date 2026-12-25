"""swirl: the container is in the hand (from the start, or fetched: 0 .. 0.3), its path widens to the judge's least span and its turns add up
to the judge's number (0.3 .. 0.85), then it ends where the judge wants it (held upright, or back on its place: 0.85 .. 0.95).  Tilted past
the judge's limit once: the verb is lost, half."""
from __future__ import annotations

import os

from rua.skills import _reward as RW
from rua.skills.swirl import judge as J

FIRST_TURNS = 0.25


def lies(inner, n, held) -> bool:
    """HOST2_PHI_SWIRL=1 (default 0): out of the hand and not standing.  Taken up as it lies it is tilted past the judge's limit, so this swirl is lost like a tilted one.
    Before, five vials lay there with all their turns made and read .93 .. .95 to the end, 56 answers, 0 of 5 done."""
    return os.environ.get("HOST2_PHI_SWIRL", "0") == "1" and not held and RW.standing(inner, n) != "up"


@RW.judged("swirl")
def phi(inner, ctx, r):
    w = ctx["swirl_watch"]
    near_, d = RW.reach(ctx, "item", RW.item_dist(inner, w.n))
    held, held0 = bool(r.get("held")), bool(r.get("held_at_start"))
    turns, span = RW.clip(float(r.get("revolutions") or 0.0) / w.REVS_MIN), RW.clip(float(r.get("span_mm") or 0.0) / w.SPAN_MIN_MM)
    base = 0.1 if held0 else (0.3 if held else (0.2 if RW.touch_item(ctx, w.n)[0] > 0.0 else 0.18 * near_))
    wide = span * RW.clip(turns * w.REVS_MIN / FIRST_TURNS) if J.STROKES else span          # 12-23: a path that is only wide is a carry (10 mm of it paid 0.055)
    made = 0.1 * wide + 0.9 * turns * span
    p = base + (0.85 - base) * made
    if made >= 1.0 and not held0 and r.get("off_rest_mm") is not None:
        p = 0.85 + (0.1 if not held else 0.05) * RW.near(1e-3 * float(r["off_rest_mm"]), 0.3)
    if held0 and not held:
        p *= 0.3 if RW.standing(inner, w.n) == "up" else 0.0
    if float(r.get("max_tilt_deg") or 0.0) >= w.TILT_MAX_DEG or (not held0 and lies(inner, w.n, held)):
        p *= 0.5
    return RW.out(p, "swirl" if held or made > 0.0 else "reach", hand_m=d, turns=r.get("revolutions"), span_mm=r.get("span_mm"),
                  max_tilt_deg=r.get("max_tilt_deg"), off_rest_mm=r.get("off_rest_mm"))
