"""pick: a hand's mouth - the point its fingers close on - comes to the item (0 .. 0.16, half of it over the last 12 cm), the item stands between the thumb
and a finger (0.22), the hand touches it from two sides (0.30), has it by the body's own grip rule (0.5), and the item leaves what it stood on
(0.5 .. 0.95 over LIFT_M).  Held clear of everything = the judge's success.
Touching it from one side alone is worth nothing of its own: a palm on the cap or a finger that pushes the item along is worth what the way to the
mouth is worth.  An item knocked over while no hand has it: half of what the reading before the fall was worth (at most of the hand's part: 0.15), and AGAIN of
the way a hand comes nearer to it from then on (it can be picked up as it lies); one on the floor nothing.  (12-22: the way to a grip leads through touching it.  Of the 96 picks of run1 and its exam that touched it
81 knocked it over, 2 gripped it; with 0.36 for an open hand round it and 0.01 for a fallen one, staying away was the best answer until 36 of 100 closings
end in a grip, now until 13.)
An open vessel tilted in the step so far that what it holds runs out (the judge's `spill`: the largest tilt so far): the hand's part (0.30) and of the grip's 0.20 the share that stays in; the last part
(0.5 .. 0.95) is paid only where the judge would let the pick end."""
from __future__ import annotations

from rua.skills import _reward as RW
from rua.skills._spill import spill, stays

LIFT_M = 0.03             # off its support by this much = as lifted as this measure can tell
REACH, BETWEEN, OPPOSED = 0.16, 0.06, 0.08
FELL = 0.5                # an item knocked over keeps this share of what the reading before the fall was worth
AGAIN = 0.4               # ... and gets this share of what the hand's part has grown by since the first reading after it (never for the fall itself)


@RW.judged("pick")
def phi(inner, ctx, r):
    n = RW.CH.scene_name(inner, ctx["container"])
    z = RW.low_z(inner, n)
    z0 = RW.start(ctx, "low0", z)          # 12-22: by its lowest point; by its origin a bottle on its side with two fingers on it counted as lifted (0.90)
    b = RW.item_box(inner, n)
    dist = RW.mouth_dist(inner, n)
    near_, d = RW.reach(ctx, "item", dist)
    mid = max([RW.between(h, b) for h in ctx["hands"]] or [0.0])
    share, f = RW.touch_item(ctx, n, n + "_cap", centre=None if b is None else b[0])
    opposed = RW.clip(2.0 * share - 1.0)                                                # 0 = one side only, 1 = from opposite sides
    h = RW.in_hand(ctx, n)
    lift = RW.clip((z - z0) / LIFT_M)
    how = "up" if h is not None else RW.standing(inner, n)
    how0 = RW.start(ctx, "stood0", how)
    sp = spill(inner, n, ctx) if h is not None else None
    if sp and sp["spills"]:
        hands = REACH + BETWEEN + OPPOSED
        p, stage = hands + (0.5 - hands) * stays(sp), "spills"
    elif h is not None and r.get("by_tongs") is False:       # (rua/host2/tongs_out.py, HOST2_TONGS_TIE): a bare hand has it in the furnace, or brought it out: no lift is paid
        p, stage = REACH + BETWEEN + OPPOSED, "by_hand"
    elif h is not None:
        p, stage = 0.5 + 0.45 * lift, "lift"
    else:
        p = REACH * 0.5 * (near_ + RW.fine(9.9 if d is None else d)) + BETWEEN * mid + OPPOSED * opposed
        stage = "touch" if opposed > 0.0 else "between" if mid >= 0.99 else "reach"
    if how == "floor":
        p = 0.0
    elif how == "lying" and how0 == "up":
        p = FELL * ctx["mem"].get("stood", 0.0) + AGAIN * max(0.0, p - RW.start(ctx, "fallen0", p))
    else:
        ctx["mem"]["stood"] = min(p, REACH + BETWEEN + OPPOSED)
        ctx["mem"].pop("fallen0", None)                    # taken up again and lost again: a new fall
    return RW.out(p, stage, hand_m=d, between=mid, touch_n=f, touch_share=share, gripped=h is not None, lift_m=z - z0, tilt_deg=RW.tilt_deg(inner, n),
                  **({"runs_out_ml": sp["runs_out_ml"]} if sp else {}))
