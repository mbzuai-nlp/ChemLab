"""pour: the lip of the held source comes over the receiver's opening (0 .. 0.35, half of it over the last 12 cm), the tilt nears the one at which the
liquid starts to run (up to 0.2 more, by how near the lip is to the opening: nothing from NEAR_M on), then the amount that went in over the amount asked, by the
judge's own liquid model (0.55 .. 0.95).  Spilled liquid does not come back: half.  The source out of the hand: a fifth of its place, on the floor nothing (HOST2_PHI_HARM=1:
and three fifths of it more, by the share that is already in: the liquid stays where it is)."""
from __future__ import annotations

import math

from rua.skills import _reward as RW

OVER_MM = 60.0            # the lip anywhere from the rim to this far above it is "over" the opening
NEAR_M = 0.06             # 12-22: a tilt counts while the lip is this near.  The lip moves as the hand turns: counted only over a mouth 8 mm wide, every
#                           first tilt lost what the way there had earned and nothing between was worth anything


def onset_rad(PC, pr, left_m3) -> float:
    """The smallest tilt at which less than left_m3 stays in the source (the liquid model's own retained volume)."""
    lo, hi = 0.0, math.pi
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if PC.retained_m3(pr, mid) >= left_m3 else (lo, mid)
    return hi


@RW.judged("pour")
def phi(inner, ctx, r):
    from matterix_tasks.chemlab_embodied import pour_check as PC

    if ctx.get("plunger_watch") is not None:            # HOST2_SYRINGE_PLUNGER: a syringe emptied by its plunger; leaning earns nothing there
        from rua.host2 import syringe_plunger as SPL

        return SPL.phi(inner, ctx, r)
    w = ctx["pour_watch"]
    sa, ta = inner.scene.assets[w.src], inner.scene.assets[w.tgt]
    pr, op = PC.profile(sa), PC.opening(ta)
    near_, dh = RW.reach(ctx, "item", RW.item_dist(inner, w.src))
    if pr is None or op is None:
        return RW.out(0.1 * near_, "reach", hand_m=dh)
    p, q = inner.pose(w.src)
    tp, tq = inner.pose(w.tgt)
    from . import true_mouth as TM
    if TM.on():                                                                              # over the mouth where that is now, as the judge then counts
        tp = TM.centre(tp, tq, float(op[0]) - RW.base_offset(inner, w.tgt))[0]
    lip, th = PC.lip_point(pr, p, q, RW.base_offset(inner, w.src))
    rim = float(tp[2]) - RW.base_offset(inner, w.tgt) + op[0]
    hz, up = math.dist([float(c) for c in lip[:2]], [float(c) for c in tp[:2]]), float(lip[2]) - rim
    d = math.hypot(max(0.0, hz - 0.8 * op[1]), max(0.0, -up, up - 1e-3 * OVER_MM))
    over = 0.5 * (RW.near(d, RW.start(ctx, "over0", d)) + RW.fine(d))
    held = RW.in_hand(ctx, w.src) is not None or (ctx.get("hold_watch") is not None and bool(r.get("still_held")))
    want = float(r.get("want_ml") or r.get("fill_ml") or 0.0)
    into, spilled = float(r.get("into_opening_ml") or 0.0), float(r.get("spilled_ml") or 0.0)
    left = float(r.get("left_in_source_ml") if r.get("left_in_source_ml") is not None else (r.get("fill_ml") or 0.0))
    v = 0.35 * over + (0.2 * RW.fine(d, NEAR_M) * RW.clip(th / max(1e-3, onset_rad(PC, pr, left * 1e-6), math.radians(float(r.get("lies_deg") or 0.0)))) if left > 0.0 else 0.0)
    if want > 0.0 and into > 0.0:
        got = into / want
        v = RW.moved(v, got if got <= 1.0 else 2.0 - got, 0.55, 0.95)
    if spilled > float(r.get("drop_ml") or PC.DROP_ML):                                   # and only as much as can still be poured: all of it beside is worth nothing (was 0.04 more than not pouring)
        v *= 0.5 * (RW.clip((into + left) / want) if want > 0.0 else 1.0)
    first = (r.get("first_flow") or {}).get("lip_above_rim_mm") if RW.HIGH else None
    high = first is not None and float(first) > PC.LIP_MAX_MM > 0.0                       # HOST2_PHI_HARM=2: POURED_FROM_TOO_HIGH for good; read .95 with all of it in.  A steep held start (HOST2_START_HELD) begins 183 mm over the rim, 200 is the limit
    if high:
        v *= 0.5
    stage = "too_high" if high and held else "flow" if into > 0.0 else ("tilt" if d <= 0.0 else "over")
    if not held:
        how = RW.standing(inner, w.src)
        done = RW.clip(into / want) if RW.HARM and want > 0.0 else 0.0                    # 2 of 2 mL in, the empty vial dropped after it: read .19, less than a vial held over the mouth and never tilted far enough (.55 at most)
        v, stage = (0.6 * done if how == "floor" else 0.2 + 0.6 * done) * v, "let_go"
    return RW.out(v, stage, over_m=d, across_m=hz, above_rim_m=up, tilt_deg=math.degrees(th), into_ml=into, want_ml=want, spilled_ml=spilled,
                  hand_m=dh)
