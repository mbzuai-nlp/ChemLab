"""HOST2_HANG_REACH=1 (default 0): from where the two tube clips of the NanoAssemblr Ignite take a tube, in the holder's own numbers.

Why.  The place line gives the lab's location rule (40 mm sideways, 25 mm in height, 15 deg, at the base); the clip takes a tube only by its TOP: 5 mm beside its axis, 8 mm under to 12 mm over its
point, 10 deg (the build's occupant_follow, read here, not copied).  By hand 12-24 11:36: let go 7.5 mm beside and 3 mm over the place, leaning 10 deg, all inside the told numbers, the tube fell.
The same finding, words and pattern as the gas sorption analyser's ports (skills/_cell_port.py, _seat_reach.py).  A fact, no judge changed, no advice."""
from __future__ import annotations

import math
import os

ENV, IIDS, FAR_M = "HOST2_HANG_REACH", ("cytiva_nanoassemblrignite",), 0.06
AFTER = "HOST2_CLIP_AFTER"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def after() -> bool:
    """(HOST2_CLIP_AFTER=1, default 0; needs HOST2_HANG_REACH): the clip's own numbers also when no hand holds the tube any more, with whether the clip holds it now; and the clip is no
    flat place for _let_go.py (how far the hand can open there).  run6 since the second change: ten placings with a hold that fits, every one brought the tube to 0.2 to 1.3 mm of the clip and
    then opened with the shape open (thumb and index on the instrument at 97 mm): 1 done; four of them, 4.2 to 4.8 mm beside and held by nothing, were called done: the line had only "4.8 mm sideways
    (asked: at most 40)" left."""
    return on() and os.environ.get(AFTER, "0") == "1"


def holds(inner, n) -> bool | None:
    """Does such a clip hold the thing n now, by the build's own holder?  None: it does not say."""
    from rua.host2 import cell_fit as CF

    f = CF.holder_of(inner)
    if f is None or not hasattr(f, "joints"):
        return None
    j = (f.joints or {}).get(n)
    return bool(j and j.get("on") and f.slots[j["slot"]].get("iid") in IIDS)


def seats(inner) -> list:
    """The hanging seats of these instruments as the holder has them now (executor's frame): [{"point", "up", "across_m", "down_m", "up_m", "tilt_deg"}]."""
    from matterix_tasks.chemlab_embodied import occupant_follow as OF

    from rua.host2 import cell_fit as CF

    f, out = CF.holder_of(inner), []
    for s in (f.slots if f is not None else ()):
        if s.get("iid") not in IIDS or not s.get("hang"):
            continue
        pl, Rl = f._link(s)
        out.append({"point": tuple(float(c) for c in OF._add(pl, OF._mv(Rl, s["p_link"]))), "up": tuple(float(c) for c in OF._mv(Rl, s["up_link"])),
                    "across_m": OF.HANG_ACROSS_M, "down_m": OF.HANG_ALONG_DOWN_M, "up_m": OF.ALONG_UP_M, "tilt_deg": OF.HANG_TILT_DEG})
    return out


def seat_at(inner, t, h) -> dict | None:
    """The seat a thing h high hangs from at the target t; None: no such seat there."""
    if (getattr(t, "world_loc", None) or {}).get("instrument") not in IIDS:
        return None
    rest = [float(c) for c in t.rest_w]
    off = lambda s: math.dist([a - h * b for a, b in zip(s["point"], s["up"])], rest)
    s = min(seats(inner), key=off, default=None)
    return s if s is not None and off(s) <= FAR_M else None


def line(sess, t, cid, d, rest, at) -> str | None:
    """The first message's sentence for a place step into such a clip; None otherwise."""
    if not on():
        return None
    h = float(d["h"])
    s = seat_at(sess.inner, t, h)
    if s is None:
        return None
    base = [a - h * b for a, b in zip(s["point"], s["up"])]
    return (f"The clip takes {cid} only by its top, and only once no hand holds it: its top at {at(sess, s['point'])} (its base centre then at {at(sess, base)}), no more than {1e3 * s['across_m']:.0f} mm "
            f"beside the clip's axis, no more than {1e3 * s['down_m']:.0f} mm under or {1e3 * s['up_m']:.0f} mm over that point, tilted less than {s['tilt_deg']:.0f} deg. Let go anywhere else it is not held there.")


def reach(sess, d, t) -> dict | None:
    """For the [target] line (skills/_seat_reach.py text): the same numbers and where the top is now."""
    from rua.skills import _facts as F

    it = F.item(sess, d["name"])
    s = seat_at(sess.inner, t, float(it["h"])) if it else None
    if s is None:
        return None
    v = [float(a) - float(b) for a, b in zip(it["top"], s["point"])]
    over = sum(a * b for a, b in zip(v, s["up"]))
    return {"top": True, "in_hand": False, "what": "clip", "side": 1e3 * s["across_m"], "down": 1e3 * s["down_m"], "up": 1e3 * s["up_m"], "deg": float(s["tilt_deg"]), "at": F.at(sess, s["point"]),
            "now": [1e3 * math.sqrt(max(0.0, sum(c * c for c in v) - over * over)), 1e3 * over]}
