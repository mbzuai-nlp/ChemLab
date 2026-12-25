"""HOST2_HELD_SOLID=1 (default 0: as before): what a hand holds goes round the robot's own body too.

The body's own links pass through each other in the simulator, but for the pairs worldcontact.solid_pair names (one arm against the other, a hand against torso and head).  The way finder took the thing in a
hand for a part of that hand: the chassis, the column, the waist and the arm that carries it were nothing to go round.  A held thing is a body of its own and does meet them.  Lab 3, a crucible carried from
beside the robot to bench_pad:P4 (run4, run5, whole runs of 12-24): of the ways with a detour of 0.43 m or more 3 of 4 lost it and it lay on the chassis, of the others 0 of 12; asked 24 times with other
seeds the finder led it 11 mm into the waist joint once and 4 mm once; run so, it was pressed out of the fingers there with 14 N (1 of 1).

How: the link a held thing hangs on carries a mark (a string equal to the link's name); solid(link, link) sees it."""
from __future__ import annotations

import os

BODY = (("Pitching_", "waist"), ("Yaw_Link", "waist"), ("LZ_", "column"), ("AGV", "chassis"), ("Agv", "chassis"), ("Left_Wheel", "chassis"), ("RIght_Wheel", "chassis"), ("Caster", "chassis"),
        ("Lidar", "chassis"), ("Body_Depth", "torso"), ("logo", "torso"), ("pelvis", "pelvis"), ("waist", "waist"))


def on() -> bool:
    return os.environ.get("HOST2_HELD_SOLID", "0") == "1"


class Hangs(str):
    """The name of the palm link, for the rows of what hangs on it; equal to the link's own name everywhere else."""

    __slots__ = ()


def solid(pair):
    """pair(link, link) of the body, and for a held thing (its link is marked): every link but the hand and the wrist that carry it."""
    def f(a, b) -> bool:
        ha, hb = isinstance(a, Hangs), isinstance(b, Hangs)
        if ha != hb:
            h, o = (a, b) if ha else (b, a)
            s = h.split("_")[0]
            if not o.startswith((s + "_hand", s + "_wrist")):
                return True
        return pair(str(a), str(b))
    return f


def fit(body: dict) -> dict:
    """A Finder's body with the mark in it (nothing changes with the switch at 0, or on a body whose links all pass through each other)."""
    if not on() or body.get("solid") is None:
        return body
    return {**body, "solid": solid(body["solid"]), "palms": {s: (Hangs(p[0]), *p[1:]) for s, p in body["palms"].items()}}


def part(link: str) -> str:
    """A link that has no hand or arm in its name, in the model's words; '' for any other name."""
    return next((f"the robot's {w}" for k, w in BODY if link.startswith(k)), "") if on() else ""


def carrier(sc, l, p):
    """of a held thing and the arm that carries it the arm's link is the one that meets and the held thing is "the thing": the stop read "in its way: crucible_1" with crucible_1 in
    that very hand.  Said the other way round: (the arm's part in words, the held thing's row name); None: not such a pair."""
    from .worldcontact import own_part

    i = sc.ids[p]
    if not on() or not isinstance(i, str) or not i.startswith("held ") or i not in sc.links:
        return None
    a, h = sc.links[l], str(sc.on[sc.links.index(i)])
    return (own_part(a) or a.replace("_link", ""), i) if not a.startswith("held ") and a.split("_")[0] == h.split("_")[0] else None
