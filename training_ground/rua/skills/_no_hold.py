"""HOST2_LOST_LYING=1 (default 0): a pick whose own thing lies where NO hand of this body can take it up again counts it as lost for good, as one on the floor.

Why: of 449 picks of run3 and run4 whose thing came to lie 162 had it in a hand again.  102 of them were NMR tubes: 7 again, and their failed tries used 916 more turns, a third of all turns after a fall
.  The body's own shape says why (_band.across): thumb and finger of the G1-D's hand meet on the two sides of a thing that lies on a flat surface from 8 mm thickness on; of a thinner one at
no height, the ends of the digits stand on the surface first.  With room under it, over an edge or a gap, a digit gets round it: such a one is not counted (rays down from its axis).

The rule asks no name: thickness, tilt and air of the thing, and the thinnest lying thing THIS body's hand closes on.  A body whose closing does not say: no rule.
Read by the simulator (the reading of the turn gets "no_hold") and by the DRIVER (step_session.lost_what: the turns HOST2_LOST_TURNS gives after a loss): it must stand in the plan too."""
from __future__ import annotations

import functools
import math
import os

ENV = "HOST2_LOST_LYING"
FLAT_DEG = 3.0            # this near to level: it lies along its whole length, not over a rim
ROOM_M = 0.005            # so much air under its wall somewhere and a fingertip gets round it there
LONG = 3.0                # longer than thick by this much: a rod or a tube (a plate, a dish: not asked)
MOST_MM = 20              # thicker things are never asked


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


@functools.lru_cache(maxsize=None)
def thinnest(C) -> int | None:
    """mm: the thinnest round thing on a flat surface on whose two sides thumb and finger of this body meet, in any of its shapes and ways to hold the hand; None: the body does not say."""
    from . import _band as B

    if not hasattr(C, "meets") or not hasattr(C, "WAYS"):
        return None
    return next((w for w in range(2, MOST_MM + 1) if any(B.across(C, s, up, w) for _w, up in B._ways(C) for s in B.SHAPES)), None)


def air(sess, it) -> float:
    """m: the most room under the wall of a lying thing, along its length (world rays straight down from its axis)."""
    import numpy as np

    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    o, a, b, r = np.asarray(OB.env_origin(sess.inner), float), np.asarray(it["base"], float), np.asarray(it["top"], float), float(it["r"])
    skip, most = CL._skip(sess.inner, (it["n"], f"{it['n']}_cap")), 0.0
    for t in np.linspace(0.04, 0.96, 12):
        h = CL.first_other(CL._rays(a + t * (b - a) + o, np.array([0.0, 0.0, -1.0]), 0.10), skip)
        most = max(most, (0.10 if h is None else float(h[0])) - r)
    return most


def add(sess, d, room=air) -> None:
    """d["no_hold"] = its thickness (mm): the own thing of a pick lies flat, in no hand, too thin for this hand to close on there."""
    from . import _facts as F

    if d.get("kind") != "pick" or d.get("how") != "lying" or d.get("hand") or d.get("held") or abs(float(d.get("tilt") or 0.0) - 90.0) > FLAT_DEG or not d.get("name"):
        return
    it, C = F.item(sess, d["name"]) or {}, F.closing(sess)
    if not it.get("r") or C is None or float(it.get("h") or 0.0) < LONG * 2.0 * float(it["r"]):
        return
    cap = it.get("cap") or {}
    wide, least = 2e3 * max(float(it["r"]), float(cap.get("r") or 0.0) if cap.get("on") else 0.0), thinnest(C)
    if least is not None and wide < least - 0.5 and room(sess, it) < ROOM_M:
        d["no_hold"] = round(wide, 1)


def lost(verb_class, row, begin=None) -> str:
    """The driver's words for it, "" when there is none (or it lay so before the first turn)."""
    now = row.get("now") or {}
    if not on() or verb_class != "pick" or not now.get("no_hold") or now.get("hand") or now.get("held") or ((begin or {}).get("now") or {}).get("no_hold"):
        return ""
    return f"{now.get('name') or 'the thing'} lies flat, {now['no_hold']:.0f} mm thick: thumb and finger meet on its sides at no height there"


def rule(verb_class) -> str:
    return " or lies flat where it is too thin for thumb and finger to meet on its sides" if on() and verb_class == "pick" else ""


def again(row) -> str:
    """What is said when a loss is none any more: a hand has it, or (this rule) it does not lie so any more."""
    now = row.get("now") or {}
    return "a hand has it again" if not on() or now.get("hand") or now.get("held") or now.get("kind") != "pick" else f"{now.get('name') or 'it'} does not lie so any more"
