"""where a thing counts as placed at a SEAT, by the seat's own size.  HOST2_TRUE_SEATS=1; default 0 = the lab's one number for every kind of place.

The lab's location rule (executor.where) gives every place that is no pad 40 mm sideways, 25 mm in height and 15 deg.  On a shelf that is right.  A seat is smaller: a photometer's well is
16 mm wide, and a cuvette that stood 21 to 40 mm from it, on the floor beside it, counted as placed (run2 3 of 13, run3 5 of 5): a trained policy finds that.  With the setting on:

1. A seat of an instrument that takes hold of what is put into it (a well, a port, a clamp, a joint: rua/skills/place/facts.py seat_of) counts from where it takes hold: the build's own
   numbers, 5 mm sideways, 10 mm in height, 10 deg unless the seat has others.  Not where the place's point and the seat's lie apart (an Autosorb's ports, 25 mm): the location rule stays.
2. A round plate that carries by itself (DISCS: a balance's pan, a hot plate): the thing's whole foot on the plate, for a foot too wide for that its middle within half the plate's radius
   (it stands safely and clear of the chamber's walls; METTLER TOLEDO gives the XPR204E's eccentricity deviation as at most 0.3 mg); within 10 mm in height; and flat (5 deg) if it is a
   thing that stands by itself: leaning on the draft shield it is not weighed.
3. BEDS: a bed the asset gives no wall for, by its connections' own size.
Pads, shelves, drawers, racks, clamps (HOST2_CLAMP_TRUE=1: a tube in a clamp by the clamp's own take, clamp_reach.py) and tube holders are not touched, nor what has a finer rule of its own (the muffle furnace's hearth: 25 mm, the project's; the MiniFlex's clip; Luer
ports), nor a place where the thing rests turned.  It only ever makes a number smaller, never larger.

One function, limits(), for the judge, the first message, the live line and the reward."""
from __future__ import annotations

import math
import os

DISCS = {("mt_xpr204e", "pan"): (0.045, "pan"), ("ika_plate_rctdigital", "plate"): (0.0675, "plate")}      # radius (m) of the plate in the asset's own shape (controls/model.urdf; slots_index radius_m)
FOOT_M = {"haldenwanger_crucible_79mf6": 0.0152, "duran_watch_glass_60mm": 0.0117}      # the foot of a thing that is much narrower below than above (its own collision shape, lowest 1.5 mm); others: the catalogue's radius
BEDS = {("cytiva_nanoassemblrignite", "cartridge"): (0.008, "its inlets sit on connectors 8 mm wide")}
UP_M, FLAT_DEG, SAME_M = 0.010, 5.0, 0.002


def on() -> bool:
    return os.environ.get("HOST2_TRUE_SEATS", "0") == "1"


def _slot(to) -> tuple:
    return str((to or {}).get("instrument") or ""), str((to or {}).get("slot") or "")


def _loc(t, to) -> dict:
    return to or getattr(t, "world_loc", None) or {}


def disc(radius_m, foot_m) -> float:
    """How far from a plate's middle a thing with this foot may stand (m)."""
    return max(radius_m - foot_m, 0.5 * radius_m)


def foot_of(asset, radius_m) -> float:
    return next((v for k, v in FOOT_M.items() if str(asset or "").endswith(k)), float(radius_m))


def limits(inner, n, t, to=None) -> dict | None:
    """The seat's own limits for thing n at target t: {"side", "up" (m), "lean" (deg), "why"}; None: the location rule as it is."""
    if not on() or t is None or getattr(t, "item_rot_w", None) is not None:
        return None
    to = _loc(t, to)
    key = _slot(to)
    if key in DISCS or key in BEDS:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        asset = (getattr(inner.scene, "assets", None) or {}).get(n)
        sp = X.asset_spec(asset) if asset else {}
        flat = FLAT_DEG if sp.get("stands_upright", True) else None
        if key in BEDS:
            return {"side": BEDS[key][0], "up": UP_M, "lean": flat, "why": BEDS[key][1]}
        r, name = DISCS[key]
        return {"side": disc(r, foot_of(asset, sp.get("radius_m") or 0.03)), "up": UP_M, "lean": flat, "why": f"the {name} is a round plate, {1e3 * r:.0f} mm from its middle to its edge" if flat else None}      # (a tube stands in the basket on the pan)
    from rua.host2 import clamp_reach as CR

    if (c := CR.seat(inner, n, t)) is not None:                    # (HOST2_CLAMP_TRUE=1 only): a bench clamp, from where its jaws close on what a hand brings (tubes)
        return c
    from rua.host2 import xrd_stage as XG

    if XG.on() and XG.is_stage(to):
        return None
    from rua.skills.place.facts import seat_of

    q = seat_of(inner, n, t)
    if q is None or q["off"] >= SAME_M:
        return None
    return {"side": q["across"], "up": q["along"], "lean": q["deg"], "why": None}


def tighten(inner, n, t, side, up, lean, to=None, tongs=None) -> tuple:
    """(side m, up m, lean deg) as they stood, each made smaller where the seat's own is smaller.  tongs: a furnace slot with its own finer rule (its step's tongs): untouched."""
    if not on() or tongs is not None:
        return side, up, lean
    try:
        q = limits(inner, n, t, to)
    except Exception as exc:  # noqa: BLE001 - not readable: the location rule, for the judge and the texts alike
        print(f"[rua] true_seat: {exc!r}"[:300], flush=True)
        q = None
    if q is None:
        return side, up, lean
    return min(side, q["side"]), min(up, q["up"]), lean if q["lean"] is None else min(lean, q["lean"])


def words(inner, n, t, cid, to=None) -> str | None:
    """Why the number is what it is, for the first message; an instrument's hold has its own line there (seat_line)."""
    q = limits(inner, n, t, to) if on() else None
    if q is None or not q["why"]:
        return None
    return f"At this place {q['why']}: {cid} counts as placed there by the numbers above, not further off."


def check(inner, ctx, n, want) -> dict | None:
    """The judge's word: how the thing stands to its seat's own limits, {"in_seat", "side_mm", "up_mm", "lean_deg", "limits"}; None: no such seat, the location rule has judged it."""
    if not on() or getattr(ctx.get("tongs"), "TX", None) is not None:
        return None
    t = inner.scene.target(dict(want), ctx["container"]) if want else None
    if t is None:
        return None
    from rua.skills import _reward as RW
    from rua.skills.place.reward import askew_deg

    q = limits(inner, n, t, want)
    if q is None:
        return None
    p, g = RW.base_point(inner, n), [float(c) for c in t.rest_w]                # as the live line and the reward measure it
    side, up, lean = math.dist(p[:2], g[:2]), float(p[2]) - g[2], askew_deg(inner, n, t)
    most = 15.0 if q["lean"] is None else q["lean"]
    return {"in_seat": side <= q["side"] and abs(up) <= q["up"] and lean <= most, "side_mm": round(1e3 * side, 1), "up_mm": round(1e3 * up, 1), "lean_deg": round(lean, 1),
            "limits": [round(1e3 * q["side"], 1), round(1e3 * q["up"], 1), round(most, 1)]}


RULE = " At an instrument's own seat (a well, a port, a balance's pan) the facts give smaller numbers, for the height and the lean too: those judge it."


def rule() -> str:
    """RULE, with the clamps named where they go by their own take too (HOST2_CLAMP_TRUE=1)."""
    from rua.host2 import clamp_reach as CR

    return RULE.replace("a port, ", "a port, a clamp, ") if CR.on() else RULE
