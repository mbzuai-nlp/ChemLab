"""HOST2_FLAT_FACT=1, default 0: how wide a flat thing that is not round is for a hand.

Every size of the text is a radius: of a plate that is the half of its diagonal.  The XRD sample plate (50 x 35 x 2 mm) was told as "61 mm across", and "power and pinch open wider than its 61 mm, tip (51 mm)
and nip (46 mm) not".  By hand it is taken in tip across its 35 mm side (4 of 4: open 51 mm, closed at 34 mm, grip point 2 to 3 mm over its top); the model, told that tip does not fit, closed pinch and
power above it on the bench: run3 0 of 4, run4's first two rounds 1 of 3.  With the switch: its two sides and how the long one lies, the hand's shapes and heights for the side it is taken across.
Only things at most 15 mm tall whose sides differ by 4 mm or more by the lab's catalogue, and not the small boats (_boat.py has them).  Free room, places, judge: as before."""
from __future__ import annotations

import os

import numpy as np

FLAT_M, DIFFER_M = 0.015, 0.004


def on() -> bool:
    return (os.environ.get("HOST2_FLAT_FACT") or "0") not in ("0", "")


def _size(sess, d):
    """(x, y, z) of the thing by the lab's catalogue in m, along its own axes; None: not in it."""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    t = (X.labware_index().get(sess.inner.scene.assets[d["n"]]) or {}).get("type_id")
    z = (X.chemlab_catalog().get(t) or {}).get("size_m")
    return tuple(float(c) for c in z[:3]) if z and len(z) >= 3 else None


def sides(sess, d) -> tuple | None:
    """(long side, width across it, height in m, direction of the long side in the env frame) of a flat thing that is not round; None: anything else, or the switch off."""
    if not on() or d.get("cap") is not None or getattr(sess, "boat", None) is not None or not 0.0 < float(d.get("h") or 0.0) <= FLAT_M:
        return None
    try:
        z = _size(sess, d)
        if z is None or abs(z[0] - z[1]) < DIFFER_M:
            return None
        k = 0 if z[0] > z[1] else 1
        return z[k], z[1 - k], float(d["h"]), np.asarray(d["R"], float)[:, k]
    except Exception:  # noqa: BLE001 - facts are an aid
        return None


def across(sess, d) -> float | None:
    """The side it is taken across, m."""
    s = sides(sess, d)
    return None if s is None else s[1]


def size(sess, d) -> str | None:
    """'50 x 35 mm, 2 mm tall, its long side along [0.0, 1.0]' in place of '61 mm across, 2 mm tall'."""
    s = sides(sess, d)
    if s is None:
        return None
    from . import _facts as F

    a, w, h, v = s
    v = F.way(sess, v)
    v = [c * (1.0 if (v[0] if abs(v[0]) > 0.5 else v[1]) >= 0 else -1.0) + 0.0 for c in v]
    return f"{1e3 * a:.0f} x {1e3 * w:.0f} mm, {1e3 * h:.0f} mm tall, its long side along [{v[0]:.2f}, {v[1]:.2f}]"


def near_top(sess, d) -> bool:
    """Is "a few mm under its top" still in the thing?  Not in a plate 2 mm thick: that sentence is left out then."""
    from ._top_ways import LEAST_M

    return sides(sess, d) is None or float(d["h"]) > 2.0 * LEAST_M


def no_inside(sess, name, inn) -> tuple | None:
    """(long side, width) in mm of a flat thing that is not round and has no inside in the lab's catalogue: the lab then reckons with the circle round its corners, and "its narrowest inside 58 mm across" was said of
    a plate of 50 x 35 mm.  None: anything else, or the switch off."""
    if not on() or name is None or inn.box or not str(getattr(inn, "source", "")).startswith("asset estimate"):
        return None
    try:
        z = _size(sess, {"n": name})
        return None if z is None or z[2] > FLAT_M or abs(z[0] - z[1]) < DIFFER_M else (1e3 * max(z[:2]), 1e3 * min(z[:2]))
    except Exception:  # noqa: BLE001 - facts are an aid
        return None


def no_inside_words(cid, flat, r_mm) -> str:
    """'; it is 50 x 35 mm, the circle named reaches past it on every side.'  Pure."""
    a, w = flat
    past = " on every side" if r_mm > 0.5 * a else " on its two long sides" if r_mm > 0.5 * w else None
    return f"; {cid} is {a:.0f} x {w:.0f} mm" + (f": a circle of {r_mm:.0f} mm round its axis reaches past it{past}." if past else ".")
