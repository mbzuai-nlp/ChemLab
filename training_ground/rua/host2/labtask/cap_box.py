"""HOST2_CAP_HAND_BOX=1 (default 0): of the free places for a loose cap (cap_spot._best) those come first where the hand that takes the cap up again meets nothing else: no rack, no tool, no other vessel.

Why.  The finder asks for room round the cap and for the palm behind it, and cap_passes.py (HOST2_CAP_HAND_PASSES) for the vessel the cap came from.  A tool in a rack is no vessel: nobody asks for it.  Lab 5's
reactor room, the spent-catalyst jar on P2: the place the text names lies 105 mm from the jar and 55 mm from the tool rack's wall; when the hand goes down for the cap, the root of its
index finger meets the tweezers in the rack, both times; once two fingers instead of three took the cap, it sat askew and the jar fell over.  Asked of the room there: the first three of 22 places have the
tweezers in the hand's way, 12 have nothing in it, the nearest of those 135 mm from the jar.
What it asks.  The open hand's room as measured for cap_passes.py (119 mm past the cap's middle, 45 mm to each side, from 60 mm over the surface up), as one box, of the physics: every body in it counts but the
robot, the cap, its own vessel and the pads.  Only the order of the places changes: none is taken away, so where all are in something's way the nearest is named as before.  A cap that a hand laid stays."""
from __future__ import annotations

import math
import os

ENV = "HOST2_CAP_HAND_BOX"
TOP_M = 0.25                                                          # so high over the surface the hand's back and the wrist are above everything the digits could meet


def room_rule(name: str) -> bool:
    """Whether the file of the room that is open names this rule for loose caps: "cap_rules": ["from_stand", "hand_box", "apart"] (asked for by an earlier check).  The three were counted in lab 5's
    reactor room only, so they hold there with their settings at 0, and in no other room; a setting at 1 is every room, as before."""
    from ..room import carrier as C

    return name in ((C.STATE.get("inv") or {}).get("cap_rules") or ())


def on() -> bool:
    return (os.environ.get(ENV) or "0").strip() not in ("0", "") or room_rule("hand_box")


def counts(path, n) -> bool:
    """Whether a body met in the box is in the hand's way: not the robot, not the cap, not its own vessel, no pad."""
    p = str(path)
    end = p.rsplit("/", 1)[-1]
    return bool(p) and "/robot" not in p.lower() and "pad_" not in end and not any(end == q or end.endswith("_" + q) for q in (str(n), f"{n}_cap"))


def in_box(x, y, z, ahead, n) -> bool:
    """Whether something else stands in the room of a hand over a cap at (x, y) on a surface at z (world), its fingers pointing `ahead` (level unit vector)."""
    import carb
    import omni.physx

    from . import cap_passes as CP

    met, yaw = [], math.atan2(ahead[1], ahead[0])

    def hit(h):
        met.append(counts(h.rigid_body or h.collision, n))
        return not met[-1]                                            # one is enough
    omni.physx.get_physx_scene_query_interface().overlap_box(
        carb.Float3(CP.FRONT_M / 2, CP.SIDE_M, (TOP_M - CP.HIGH_M) / 2),
        carb.Float3(x + ahead[0] * CP.FRONT_M / 2, y + ahead[1] * CP.FRONT_M / 2, z + (TOP_M + CP.HIGH_M) / 2),
        carb.Float4(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)), hit, False)
    return any(met)


def first(rows, ahead, n, meets=in_box) -> list:
    """cap_spot's rows (surface, distance, x, y, z): on each surface those first where the hand meets nothing else; else the order as it came."""
    return sorted(rows, key=lambda q: (q[0], meets(q[2], q[3], q[4], ahead, n)))
