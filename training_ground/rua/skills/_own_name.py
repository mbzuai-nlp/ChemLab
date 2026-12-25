"""HOST2_OWN_NAME=1 (default 0): the start facts leave out of their rays only the thing they speak of, not every thing whose name begins with its name.

rua/isaac/clearance.py first_other leaves a hit out when its path begins with the thing's path.  rose_bengal_1mm_b begins with rose_bengal_1mm: the bottle that stands 85 mm beside it (29 mm from wall to
wall) was in no line of its uncap: "Free space around rose_bengal_1mm: +y 58 mm (bottle_100ml_1), -x+y 167 mm (..); the other directions more than 400 mm".  Both tries of run4's round 3 whose hand came
"palm left", as the facts say a hand has room, met that bottle's cap with the palm three times and more (slot 37 and 48, k 36).  The same for nmr_tube_1 (nmr_tube_10) and qtube15_1 (qtube15_10, _11):
all the pairs of labware there are in the seven scenes looked at.  Benches, pads, instruments and the robot (whose path is given as a beginning on purpose) stay as they are."""
from __future__ import annotations

import os
import re

ENV, WARE = "HOST2_OWN_NAME", "Labware_"
_REST = re.compile(r"(?:_cap)?(?:/|$)")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def own(path, prefix) -> bool:
    """Is this body or collider part of the thing at ``prefix`` (its cap counts, as before)?"""
    path, prefix = str(path), str(prefix)
    if not path.startswith(prefix):
        return False
    return WARE not in prefix.rsplit("/", 1)[-1] or _REST.match(path[len(prefix):]) is not None


def install() -> None:
    """clearance.first_other asks own() when the switch is 1; that file itself stays as it is (the code number covers it).  Once a process."""
    from rua.isaac import clearance as CL

    was = CL.first_other
    if getattr(was, "own_name", False):
        return

    def first_other(hits, skip_prefixes):
        if not on():
            return was(hits, skip_prefixes)
        for d, body, coll in sorted(hits):
            path = body or coll
            if any(own(path, p) or own(coll, p) for p in skip_prefixes if p):
                continue
            return float(d), CL.body_label(path, coll)
        return None

    first_other.own_name = True
    CL.first_other = first_other
