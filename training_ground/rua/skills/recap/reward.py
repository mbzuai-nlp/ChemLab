"""recap: a hand's mouth - where its digits close - comes to the loose cap (0 .. 0.08), the cap stands between two digits (0.10), they close round it
(.. 0.14), grip it (0.26), the cap comes to the mouth of the container (0.26 .. 0.6 in the hand, a third of that when it only lies nearer), sits on
the thread (0.65), the counted turn (0.65 .. 0.85), on (0.9); success = on, let go, the container where it stood.  A container knocked over or the
cap on the floor: 0.4 of it."""
from __future__ import annotations

import math
import os

from rua.host2 import cap_thread as CT
from rua.skills import _reward as RW
from rua.skills._spill import stays
from rua.skills.uncap.reward import cap_hand


def seat(inner, n):
    """(where the cap's origin sits when it is on (env frame), the thread model) of container n."""
    import torch

    e = int(getattr(inner, "env_index", 0))
    pr = inner.P(f"{n}/ScrewCap")
    with torch.inference_mode():
        p, _q = pr.seat_pose_w()
        return [float(p[e, k]) - float(inner.env.scene.env_origins[e][k]) for k in range(3)], pr


WRONG_UP_DEG = 60.0       # leaning more than this the cap cannot go onto the mouth as it is held (the [target] line's own number)


TAKES_DEG = 20.0          # the thread's start takes a cap that leans up to this (the lab's own number, _cap_over.LEVEL_DEG)


def top_up(tilt_deg) -> float:
    """Pure.  How much of a cap's way to the mouth counts, by its lean.  HOST2_RECAP_TOP_UP=1: all of it up to WRONG_UP_DEG, nothing beyond.  =2: all of it up to TAKES_DEG and
    from there less by the degree, nothing from WRONG_UP_DEG on: of the recaps that held the cap 20 .. 60 deg askew within 150 mm of its seat 4 of 33 were done, at .53 of phi, under 20 deg 187 of 296 at .49; and
    with 1 the last degree before 60 paid .39 at once, for a cap that still does not go on."""
    v = os.environ.get("HOST2_RECAP_TOP_UP", "0")
    if tilt_deg is None or v not in ("1", "2"):
        return 1.0
    if v == "1":
        return 0.0 if float(tilt_deg) > WRONG_UP_DEG else 1.0
    return RW.clip((WRONG_UP_DEG - float(tilt_deg)) / (WRONG_UP_DEG - TAKES_DEG))


def wrong_up(tilt_deg) -> bool:
    """HOST2_RECAP_TOP_UP=1 (2) and the cap leans so far that it cannot go on: neither its way to the mouth nor a place on the thread counts for it."""
    return os.environ.get("HOST2_RECAP_TOP_UP", "0") in ("1", "2") and tilt_deg is not None and float(tilt_deg) > WRONG_UP_DEG


def on_thread(tilt_deg, tw) -> bool:
    """Near enough to its seat the cap is on the thread unless it leans too far for that; one that has been turned on it is on it (2)."""
    return not wrong_up(tilt_deg) and (top_up(tilt_deg) >= 1.0 or tw > 1.0)


def cap_lean(r):
    """The cap's lean from the vertical (=2: beyond its container's own) while that stands; None (nothing said) when the container is knocked over: a cap on the thread of a lying bottle lies with it."""
    lean, own = r.get("cap_tilt_deg"), float(r.get("container_tilt_deg") or 0.0)
    if own > RW.CH.TIP_KNOCK_DEG:
        return None
    # a container held in the other hand may lean itself; a cap that sits true on it leans with it (the least angle the two can have between them)
    return max(0.0, float(lean) - own) if lean is not None and os.environ.get("HOST2_RECAP_TOP_UP", "0") == "2" else lean


def carried(grip, hand, way, tilt_deg) -> float:
    """Pure.  What the loose cap's way to the mouth is worth.  12-24 (HOST2_RECAP_TOP_UP=1, default 0): only a cap whose top is up comes nearer to being on; one that is
    open side up or on its side is worth what holding it is (0.21 in a hand, 0.05 less than top up), wherever it is held.  Before, 0.26 .. 0.6 by the distance alone: held wrong way up over the
    mouth it was paid 0.50 (run5) and 0.54 (run6) at the median, 278 answers, and turning it over, which needs free air before the chest, took phi away in 11 of 17."""
    if wrong_up(tilt_deg):
        return 0.21 if grip else hand
    s = top_up(tilt_deg)
    if s < 1.0:
        return 0.21 + s * (0.05 + 0.34 * way) if grip else hand + s * 0.12 * way
    return 0.26 + 0.34 * way if grip else hand + 0.12 * way


@RW.judged("recap")
def phi(inner, ctx, r):
    if r.get("cap_on") is None or r.get("cap_xyz") is None:
        return RW.missing()
    n, cap = RW.CH.scene_name(inner, ctx["container"]), r["cap_body"]
    at, pr = seat(inner, n)
    d = math.dist(r["cap_xyz"], at)
    d0 = RW.start(ctx, "seat0", d)
    hand, grip, seen = cap_hand(inner, ctx, cap, 0.08, 0.14, 0.26)
    need = math.degrees(float(getattr(pr.cfg, "screw_rad", math.pi / 2)))
    tw = -min(0.0, float(r.get("cap_twist_deg") or 0.0))
    lost = 0.4 if float(r.get("container_tilt_deg") or 0.0) > RW.CH.TIP_KNOCK_DEG or float(r["cap_xyz"][2]) < 0.30 else 1.0   # uncap's floor line
    if (r.get("spill") or {}).get("spills"):             # HOST2_RECAP_SPILL: some ran out in this step: this recap cannot be done any more
        lost = 0.4 * (0.5 + 0.5 * stays(r["spill"]))
    terms = dict(seen, gripped=grip, cap_to_seat_m=d, twist_deg=tw, need_deg=need, cap_on=bool(r["cap_on"]))
    if r["cap_on"]:
        return RW.out(0.9 * lost, "release", **terms)
    if d < CT.limit_m(inner, n, pr.cfg) and on_thread(cap_lean(r), tw):                                   # on the thread (HOST2_CAP_THREAD: the lab counts from there too)
        return RW.out((0.65 + 0.2 * RW.clip(tw / need)) * lost, "twist", **terms)
    p = carried(grip, hand, RW.way(d, d0), cap_lean(r))
    return RW.out(p * lost, "carry" if grip else "reach", **terms)
