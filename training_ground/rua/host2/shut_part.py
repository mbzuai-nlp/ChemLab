"""(PLGA k 53): HOST2_SHUT_PART=1 (default 0; read by the simulator): what stands in a way is said by the PART of an instrument, when that is a door, lid, sash, .. of it.

Why.  A pipette into the vial on the balance's pan, the balance's roof shut (door_top at 0 mm).  All four tries of run6 were lost: 79 times the stop said "in its way: mt_xpr204e" or "7 mm inside mt_xpr204e",
the start "mt_xpr204e is over hs_vial_20ml_1 now", never that it is the roof.  The model took it for the rack or for the whole balance, and nobody opened it.  By hand the step goes with the roof pushed back.
The name was lost on the way: every link of such an instrument hangs under its base in the scene (.../base_link/door_top), the names for the text take the scene's key or the first part under it (base_link).

Said here: "door_top of mt_xpr204e", the very words of the start's line "door_top of mt_xpr204e: at 0 mm now (fully open = 150 mm)".  Things go on being compared by the instrument's name (worldcontact.Named:
only an answer that leaves the simulator says the longer one).  A fact, no advice; no judge, no planner, nothing moved."""
from __future__ import annotations

import os
import re

ENV = "HOST2_SHUT_PART"
_NOT_A_LINK = ("geometry", "collisions", "collision", "visuals", "mesh", "meshes", "looks", "base_link")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def part(path) -> str:
    """The moving part a body's prim path names: '/World/envs/env_0/mt_xpr204e/Geometry/base_link/door_top' -> 'door_top'; '' for the instrument's own body and for anything without such a part."""
    from rua.skills._facts import MOVABLE

    ps = [x for x in str(path or "").split("/") if x]
    i = next((k for k, x in enumerate(ps) if x.startswith("env_")), None)
    if i is None:
        return ""
    return next((x for x in ps[i + 2:] if x.lower() not in _NOT_A_LINK and re.match(rf"(?:{'|'.join(MOVABLE)})(?:_|\d|$)", x.lower())), "")


def words(path, name) -> str:
    """'door_top of mt_xpr204e', or the name alone."""
    p = part(path) if on() and name else ""
    return f"{p} of {name}" if p and p not in str(name) else str(name)


def namer(fn):
    """fn (prim path -> the name things are compared by) whose names also know their part's words; off: fn itself."""
    if not on():
        return fn
    from rua.bodies._twohand.worldcontact import Named

    def name(path):
        n = fn(path)
        own = str(getattr(n, "owner", "") or n or "")               # furniture without a scene key has a raw short name ("collisions/mesh_0") and its owner's beside it
        w = words(path, own) if own and "/" not in own else own
        if not n or w == own:
            return n
        out = Named(n)
        out.owner = w
        return out
    return name


def told(now):
    """The reading the [target] line is worded from (the "now" of POST /rua/x/reward), with the longer names: that route is made after the one place where an answer passes worldcontact.said
    (host2/host.py), so under a stop that said "7 mm inside door_top of mt_xpr204e" the [target] line said "8 mm inside mt_xpr204e" (hand play of 12-24 21:11).  Off: as it is."""
    if not on():
        return now
    from rua.bodies._twohand.worldcontact import said

    return said(now)


def first_path(hits, skip) -> str:
    """The body's path of the hit that isaac/clearance.first_other names: hits = [(distance, body, collider)]."""
    for _, body, coll in sorted(hits):
        path = body or coll
        if not any(path.startswith(p) or str(coll).startswith(p) for p in skip if p):
            return str(path)
    return ""
