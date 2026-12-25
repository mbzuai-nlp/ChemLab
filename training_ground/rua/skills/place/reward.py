"""place: how near the item's base is to the asked spot, across and in height (0 .. 0.6 while a hand has it, half of it over the last 12 cm), inside the
place's own tolerance (0.7, .. 0.78 on the last LEVEL_M down to it), standing on something there (0.8), out of the hand there (0.9); the judge's success = it stands there upright, let go.
Let go elsewhere: less than in the hand, and a hand coming back to it counts; lying: a fifth, and a little more while a hand is at it (it can be taken
up again); on the floor: nothing.  Held askew it is worth less, from LEANS_DEG on 0.4 of what it is upright (still more than lying): it cannot be let go
like that.  12-22, the untrained 27B: 9 of 10 items it was handed it carried 26 .. 91 deg askew (1 done, by luck), the 10th upright, done in 4 moves."""
from __future__ import annotations

import math
import os

from rua.skills import _reward as RW
from rua.skills._spill import spill, stays

UPRIGHT_DEG = 15.0        # the location rule's own tilt limit (executor.where)
LEVEL_M = 0.025           # ... and its height limit
LEANS_DEG, ASKEW = 45.0, 0.6      # 12-22: were 90, 0.3: 26 deg, let go at the place, fell over, and had cost 0.03; 74 deg on the way there cost 0.05


def tolerance(inner, n, t) -> float:
    """The location rule's horizontal tolerance at target t (rua.skills.place.facts.place_tolerance: the rule the model is told)."""
    try:
        from rua.skills.place.facts import place_tolerance

        return place_tolerance(t.kind, float(RW.spec_of(inner, n).get("radius_m") or 0.03), getattr(t, "item_rot_w", None) is not None,
                               (getattr(t, "grasp", None) or {}).get("seat_tol_m"))
    except Exception:  # noqa: BLE001
        return 0.04


def askew_deg(inner, n, t) -> float:
    """How far the item leans from the way it rests at target t, as executor.where measures it: from upright, or from the place's own orientation (item_rot_w).  12-22:
    at a place with an orientation of its own any lean was worth as much as none: tubes carried 58 deg askew into a rack."""
    from rua.skills.place.facts import rest_axis

    a = rest_axis(t)
    if a is None:
        return RW.tilt_deg(inner, n)
    x, y, z, w = (float(c) for c in inner.pose(n)[1])
    b = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(p * q for p, q in zip(a, b))))))


def seat_at(inner, ctx, n, t):
    """The seat at target t (place/facts.py seat_of), looked for once a step."""
    from rua.skills.place.facts import seat_of

    m = ctx["mem"]
    if m.get("seat_for") != (n, getattr(t, "key", None)):
        try:
            m["seat"] = seat_of(inner, n, t)
        except Exception:  # noqa: BLE001 - no scene behind it (tests), another build
            m["seat"] = None
        m["seat_for"] = (n, getattr(t, "key", None))
    return m["seat"]


RIM_M = 0.04              # HOST2_PHI_PLACE: what has to be over a seat's own height before it can come over the seat from beside it
WALL_M = 0.01             # ... counted from this far beside the seat on


def detours() -> bool:
    """HOST2_PHI_PLACE=1 (default 0).  (1) An instrument's own seat (a hole) is come into from above: beside it at its own height the way up over its edge is still to
    be made.  Before, the straight line counted: 15 tries stood 5 .. 40 mm beside the autosampler's or the photometer's opening, low, at .46 .. .50 of phi, 2 of them were done; right over it, higher, 5 of 7
    at .43.  (2) Let fall onto its place (the judge's HOST2_SET_DOWN) it is worth what a thing let go elsewhere is, until it has been taken up again: it read .90 to the end, 0 of 6 took it up."""
    return os.environ.get("HOST2_PHI_PLACE", "0") == "1"


def over_the_edge(across, up, tol) -> float:
    """Pure.  Metres still to be raised before a thing beside a seat can come over it."""
    return max(0.0, RIM_M - max(0.0, up)) * RW.clip((across - tol) / WALL_M)


def let_fall(ctx, r, n) -> bool:
    """The step's thing was let fall and has not been taken up again since (rua/host2/let_fall.py)."""
    return r.get("fell_mm") is not None or bool(((ctx.get("let_fall") or {}).get(n) or {}).get("owed"))


CARRY = 0.6               # the carry's share: what is left to earn for a vessel out of which something ran in this step, and of that half by the share that stayed in


@RW.judged("place")
def phi(inner, ctx, r):
    o = way_there(inner, ctx, r)
    sp = spill(inner, RW.CH.scene_name(inner, ctx["container"]), ctx)          # 12-23: the judge's reading (the largest tilt of the step): such a place cannot be done any more
    if sp and sp["spills"]:
        o.update(phi=min(o["phi"], CARRY) * (0.5 + 0.5 * stays(sp)), stage="spills")
        o["terms"]["runs_out_ml"] = sp["runs_out_ml"]
    return o


def elsewhere(r) -> bool:
    """Does it stand at another named place, as the judge reads it?  12-23 (HOST2_PHI_HARM=1): an acid bottle 42 mm off on the neighbouring place of the balance bench, inside the
    50 mm of its own, read .90 for three turns (live, slot 84 k 196); 23 of 2,499 places of run2 and run3 ended not done at .85 and more."""
    at, want = r.get("where"), r.get("want")
    return isinstance(at, dict) and isinstance(want, dict) and "robot" not in at and any(at.get(k) != want.get(k) for k in want)


def way_there(inner, ctx, r):
    cid = ctx["container"]
    n = RW.CH.scene_name(inner, cid)
    want = (ctx.get("plan") or {}).get("to")
    try:
        t = inner.scene.target(dict(want), cid) if want else None
    except Exception:  # noqa: BLE001
        t = None
    near_, dh = RW.reach(ctx, "item", RW.item_dist(inner, n))
    if t is None:
        return RW.out(0.0, "carry", hand_m=dh)
    p, g = RW.base_point(inner, n), [float(c) for c in t.rest_w]
    across, up = math.dist(p[:2], g[:2]), float(p[2]) - g[2]
    d = math.hypot(across, up)
    if detours() and getattr(ctx.get("tongs"), "TX", None) is None:
        s_ = seat_at(inner, ctx, n, t)
        if s_ is not None and s_["off"] < 0.002:
            d += over_the_edge(across, up, s_["across"])
    d0 = RW.start(ctx, "carry0", d)
    tilt = RW.tilt_deg(inner, n)
    off = askew_deg(inner, n, t)
    slot = getattr(ctx.get("tongs"), "TX", None)          # 12-22: a furnace slot is judged finer (rua/isaac/tongs_rua.py: 8 mm, 4 mm): let go 9 .. 40 mm off it paid 0.9 and is MISPLACED
    lean = float(getattr(slot, "LEAN_DEG", None) or UPRIGHT_DEG)          # (HOST2_FURNACE_PLACE_MM above 8 only): at the muffle furnace's hearth the judge's own 6 deg, not the location rule's 15
    tol, level_m = slot.PLACE_TOL[:2] if slot is not None else (tolerance(inner, n, t), LEVEL_M)
    from rua.host2 import true_seat as _TS                # (HOST2_TRUE_SEATS=1 only): a seat's own numbers, the judge's
    tol, level_m, lean = _TS.tighten(inner, n, t, tol, level_m, lean, want, slot)
    level = 1.0 - ASKEW * RW.clip((off - lean) / (LEANS_DEG - lean))
    seat = None if slot is not None else seat_at(inner, ctx, n, t)
    if seat is not None and seat["off"] < 0.002:          # 12-22: an instrument's own seat takes the item from 5 mm, 10 mm on; the 40 mm here paid 0.78 for a tube that fell when let go
        tol, level_m = min(tol, seat["across"]), min(level_m, seat["along"])
    there = across <= tol and abs(up) <= level_m and not (RW.HARM and ((r.get("clip") or {}).get("in_clip") is False or elsewhere(r)))      # let go 20 mm beside the stage's clip read .90
    inside = getattr(slot, "stands_inside", None)         # (HOST2_FURNACE_PLACE_MM above 8 only): the judge's chamber rule (rua/host2/furnace_place.py): beyond the old 8 mm only wholly inside the chamber
    if there and inside is not None:
        try:
            there = bool(inside(across, p)[0])
        except Exception:  # noqa: BLE001 - not readable: the old number
            there = across <= slot.OLD_M
    h = RW.in_hand(ctx, n)
    fell = there and detours() and let_fall(ctx, r, n)
    carry = 0.5 * (RW.near(d, d0) + RW.fine(d))          # 12-22: over the whole way alone the last 3 cm were worth 0.05
    terms = dict(across_m=across, above_m=up, tilt_deg=tilt, hand_m=dh, in_hand=h is not None)
    if h is not None:
        if fell:                                      # in the hand again, not yet off the place: no more than it is worth once it is lifted
            return RW.out(0.5 * level, "set", **terms)
        if there:                                     # held by the body's own rule = nothing else carries it; gripped only = it stands
            # 12-22: a vial let go 2 cm over its place fell over (live, 0.70 -> 0.11), set down it stood; the way from there to there was worth nothing
            return RW.out((0.7 + 0.08 * RW.clip(1.0 - abs(up) / level_m) if h.holding == n else 0.8) * level, "set", **terms)
        return RW.out(CARRY * carry * level, "carry", **terms)
    how = RW.standing(inner, n)
    if how == "lying" and RW.lies_as_asked(inner, n, cid, want):          # it lies because its place asks it to
        how = "up"
    if how != "up":
        # the nine turns the 27B went after its fallen vial all read 0.11
        return RW.out(0.0 if how == "floor" else (0.12 + 0.06 * RW.fine(9.9 if dh is None else dh)) * carry, "fallen", **terms)
    if there and not fell:
        falls = RW.clip((off - lean) / lean)
        return RW.out(0.9 * (1.0 - 0.5 * falls), "release", **terms)           # let go while it leans: on its way down, less than still in the hand
    touch = RW.touch_item(ctx, n, n + "_cap")[0] > 0.0
    return RW.out((0.35 + 0.1 * near_ + (0.05 if touch else 0.0)) * carry, "let_go", **terms)
