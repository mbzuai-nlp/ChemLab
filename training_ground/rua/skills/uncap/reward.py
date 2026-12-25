"""uncap: a hand's mouth - where its digits close - comes to the cap (0 .. 0.12, half of it over the last 12 cm), the cap stands between two digits
that close towards each other (0.15), they close round it (.. 0.20), grip it (0.30; where the thread rule counts the grip 0.35), the thread's counted turn over the turn that frees it
(0.35 .. 0.75), the cap is off (0.8; no more while it is on the mouth), comes down to where it can be put (0.8 .. 0.9); the judge's success = put down, the container where it
stood.  The cap on the floor or the container knocked over: the verb is lost, 0.4.  The grip is the big step (12-22: with 0.32 for digits
closed round the cap and 0.35 for the grip, stopping a millimetre before the cap was the best-paid answer; 89 of 310 tries tipped the bottle)."""
from __future__ import annotations

import math
import os

from rua.skills import _reward as RW
from rua.skills._spill import stays

LADDER = 0.25             # HOST2_PHI_RIGHTED: what standing again is worth in a try that BEGAN with the container lying
SHUT = 0.75               # closed to less than this share of a thing's width: the thing is not between the fingers (pads give a little and stand
                          # askew on a round thing, so a real grip reads somewhat under the width)
BESIDE_M = 0.012          # the line between the digits passes this far beside the cap: it does not stand between them at all
PUT_FROM_M = 0.3          # height over what is under the cap from which its way down is measured


def closed_round(h, box, width, open0) -> tuple:
    """(the thing stands between two digits of this hand 0 .. 1, how far they have closed round it 0 .. 1): from the opening the hand had when the verb
    began down to the thing's width.  A hand closed further than the thing is wide has it not in it: (0, 0).  A hand that does not say where its
    digits end: by the distance of its mouth from the thing's middle."""
    if h.opening < SHUT * width:
        return 0.0, 0.0
    mid = RW.between(h, box, fade=BESIDE_M) if h.pairs else RW.clip(1.0 - RW.box_dist(h.mouth, *box) / (0.5 * width + BESIDE_M))
    return mid, mid * RW.clip((open0 - h.opening) / max(open0 - width, 0.01))


def cap_hand(inner, ctx, cap, reach_to, round_to, grip_to) -> tuple:
    """(what the hands alone are worth, a hand grips the cap, terms): a hand's mouth comes to the cap (0 .. reach_to), the cap stands between two digits
    and they close round it (.. round_to), it is gripped (grip_to).  Contact alone is worth nothing (12-22: any touch paid 0.30 of the 0.35 a
    grip pays, so a finger pushed against the cap was the best-paid act, and it tips the container over; closing round the cap paid nothing)."""
    box = RW.item_box(inner, cap)
    dist = RW.mouth_dist(inner, cap)
    near_, d = RW.reach(ctx, "cap", dist)
    mid = shut = 0.0
    if box is not None:
        width = 2.0 * float(max(box[2]))
        for h in ctx["hands"]:
            m, c = closed_round(h, box, width, max(RW.start(ctx, ("open0", h.name), h.opening), width + 0.02))
            mid, shut = max(mid, m), max(shut, c)
    terms = dict(hand_m=d, between=mid, closed_round=shut, touch_n=RW.touch_item(ctx, cap)[1])
    if RW.in_hand(ctx, cap) is not None:
        return grip_to, True, terms
    return reach_to * 0.5 * (near_ + RW.fine(9.9 if d is None else d)) + (round_to - reach_to) * (0.4 * mid + 0.6 * shut), False, terms


def height_over_support(inner, cap):
    """The cap's lowest point over the furniture under it (m), or None when the scene cannot say."""
    p, q = inner.pose(cap)
    low = RW.CH.lowest_z(RW.CH._local_corners(inner, cap), p, q)
    s = RW.CH.support_under(inner, cap, p, low) if low is not None else None
    return None if s is None or s[0] is None else max(0.0, low - float(s[0]))


def fallen(inner, ctx, r, tipped, hand, tw, need):
    """HOST2_PHI_RIGHTED=1 (default 0): the phi of a container that lies, or None when it stands (or was opened standing and fell then: lost, as
    ever).  Without it lying is .4 of what the same hand would be worth at a standing one, and taking the container up and turning it paid nothing: phi +.00 in 14 of 14 tries that had it in
    the hand again; only standing gave it back.  Two cases, both read from the state alone, so throwing it over and setting it up again earns nothing:
    - it stood when the try began: the .4 rises to 1 with the way back (RW.righting): small, since a standing untouched one is worth little itself;
    - it LAY when the try began (the start word mishap): 0 .. LADDER along the way back, and everything a standing one is worth comes on top (`phi`).
    Turning or taking off the cap of a lying container earns nothing in either case (it was .4 for the open one, its contents on the bench)."""
    mem = ctx["mem"]
    if not tipped and not (mem.get("opened_lying") and (r.get("spill") or {}).get("spills")):
        mem["tw_stood"], mem["off_stood"] = tw, not r["cap_on"]
        return None
    if tipped and not r["cap_on"]:
        if mem.get("off_stood"):
            return None
        mem["opened_lying"] = True                       # (HOST2_UNCAP_SPILL: what ran out is not brought back by standing it up: the same worth as lying)
    way = RW.righting(inner, ctx, ctx["container_scene"], r["container_tilt_deg"], also=(r["cap_body"],)) if r["cap_on"] else 0.0
    if mem.get("lay0"):
        return LADDER * way
    p = RW.moved(min(hand, 0.35), min(tw, mem.get("tw_stood", 0.0)) / need, 0.35, 0.75)
    return p * (0.4 + 0.6 * way)


def off_its_place(inner, ctx, r, p) -> float:
    """HOST2_PHI_UNCAP=1 (default 0): the cap is off and the container stands, let go, somewhere else than it stood (the judge's CONTAINER_MOVED): .75 .. .80, more the nearer
    it is.  Before, .90 as at its place: taking it back paid nothing, 68 answers in 19 tries, 6 of them done.  In a hand it is worth what it was, so taking it up pays and setting it down elsewhere does not."""
    x, y = (float(c) for c in inner.pose(RW.CH.scene_name(inner, ctx["container"]))[0][:2])
    x0, y0 = RW.start(ctx, "stood_xy", (x, y))
    if os.environ.get("HOST2_PHI_UNCAP", "0") != "1" or not r.get("container_moved") or r.get("container_held"):
        return p
    return min(p, 0.75 + 0.2 * max(0.0, p - 0.8) + 0.03 * RW.clip(1.0 - math.dist((x, y), (x0, y0)) / 0.1))


@RW.judged("uncap")
def phi(inner, ctx, r):
    o = _phi(inner, ctx, r)
    if RW.RIGHTED and ctx["mem"].get("lay0") and o["stage"] not in ("lying", "not_available") and not (o["stage"] == "spills" and ctx["mem"].get("opened_lying")):
        o["phi"] = LADDER + (1.0 - LADDER) * o["phi"]                    # it lay when the try began and stands now
    return o


def _phi(inner, ctx, r):
    if r.get("cap_on") is None or r.get("cap_xyz") is None:
        return RW.missing()
    cap = r["cap_body"]
    if os.environ.get("HOST2_PHI_UNCAP", "0") == "1":
        off_its_place(inner, ctx, r, 0.0)                # where it stood when the verb began
    hand, grip, seen = cap_hand(inner, ctx, cap, 0.12, 0.20, 0.35)
    tm = r.get("thread_model") if isinstance(r.get("thread_model"), dict) else {}
    need, tw = float(tm.get("unscrew_deg") or 90.0), float(r.get("cap_twist_deg") or 0.0)
    terms = dict(seen, gripped=grip, twist_deg=tw, need_deg=need, cap_on=bool(r["cap_on"]), tilt_deg=r.get("container_tilt_deg"))
    tipped = float(r.get("container_tilt_deg") or 0.0) > RW.CH.TIP_KNOCK_DEG
    if RW.RIGHTED:
        RW.start(ctx, "lay0", tipped)
        p = fallen(inner, dict(ctx, container_scene=RW.CH.scene_name(inner, ctx["container"])), r, tipped, hand, tw, need)
        if p is not None:
            return RW.out(p, "spills" if (r.get("spill") or {}).get("spills") else "lying", **terms)
    if (r.get("spill") or {}).get("spills"):             # HOST2_UNCAP_SPILL: opened, tilted, and some ran out: this uncap cannot be done any more
        return RW.out(0.4 * (0.5 + 0.5 * stays(r["spill"])), "spills", **terms)
    if r["cap_on"]:
        if grip and r.get("cap_gripped") is False:
            hand = 0.30                                  # held, but beside its axis: a grip the thread rule does not count (the outcome says by how much)
        p = RW.moved(hand, tw / need, 0.35, 0.75)
        return RW.out(0.4 * p if tipped else p, "twist" if tw > 1.0 else ("grip" if grip else "reach"), **terms)
    if r.get("cap_on_floor") or tipped:
        return RW.out(0.4, "lost", **terms)
    h = height_over_support(inner, cap)
    p = 0.8 + (0.1 * RW.near(h, PUT_FROM_M) if h is not None else 0.0)
    if not r.get("cap_in_hand"):
        p = 0.9
    if r.get("cap_on_mouth"):
        p = 0.8                                          # off its thread and still on the mouth: nothing of the way to where it is put
    if os.environ.get("HOST2_PHI_UNCAP", "0") == "1":
        p = off_its_place(inner, ctx, r, p)
    return RW.out(p, "put_down", cap_over_m=h, **terms)
