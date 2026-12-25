"""HOST2_RACK_OUT=1 (default 0): how far a thing that stands in a rack or a holder must rise until its base is out of it: in the first message ("which reaches up to z 1.060 round it, 117 mm over
its base", as the place's line has had it) and, while a hand has it up, how much of that is left ("its base is still 67 mm below the top of holder_hood_nmr_clean").

Before: the rack's top and the base's height stood in two lines and the lift was not told.  run3 + run4, first upward move after the first closing on such a thing, things that stand 60 mm or deeper
: out in this one move, 65 of 79 picks done; less, 107 of 206; the hood's NMR rack (117 mm) 4 of 5 and 9 of 60.  Not the same tries, so no proof of a cause."""
from __future__ import annotations

import os

UP_MM, ASIDE_MM = 3.0, 40.0                              # told from this rise on, and while it is over its own cell


def on() -> bool:
    return os.environ.get("HOST2_RACK_OUT", "0") == "1"


def first(sess, cid, rim, z0) -> str:
    """Behind "which reaches up to z .. round it" of a standing thing's own line; kept for the lines after each turn."""
    if not on():
        return ""
    ctx = getattr(sess, "ctx", None)
    if isinstance(ctx, dict):
        ctx["rack_out"] = {"cid": cid, "name": rim["name"], "z": float(rim["z"])}
    return f", {1e3 * (rim['z'] - z0):.0f} mm over its base"


def still(sess, d) -> dict | None:
    """The part of that rise that is left while a hand has the thing up."""
    k = (getattr(sess, "ctx", None) or {}).get("rack_out") if on() else None
    if not k or k["cid"] != d["name"] or not (d.get("hand") or d.get("held")) or d["up_mm"] < UP_MM or d["side_mm"] > ASIDE_MM:
        return None
    mm = 1e3 * (k["z"] - float(d["at"][2]))
    return {"name": k["name"], "mm": mm} if mm >= 1.0 else None


def words(k) -> str:
    return f"; its base is still {k['mm']:.0f} mm below the top of {k['name']}" if k else ""
