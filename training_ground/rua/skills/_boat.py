"""12-23 (HOST2_BOAT_FACT, default 0): what the text of a pick or place says of a small boat the lab's own arm moves with tweezers (sess.boat, rua/isaac/boat_rua.py).

As it was: twelve to fifteen lines on the tweezers in the words of the old arm (its hand turned four ways for each wall, four racks), nothing on how the boat lies, and in the last half sentence that
the hand's own hold counts as well.  The same boats were taken by this hand with its fingertips, judged OK a dozen times (lab3); with the tweezers never.  In the exam of 12-23 no boat was picked up by
either model (0 of 18): both went for the tweezers.  With the switch: how the boat lies, how wide it is ACROSS (the lines above count its diagonal), and that the hand's own hold counts.  The tweezers
are left out (14:14: out of the text unless a hand has done it); a hand that takes them all the same gets the old lines of the place.  The judge is not touched."""
from __future__ import annotations

import math
import os


def on() -> bool:
    return (os.environ.get("HOST2_BOAT_FACT") or "0") not in ("0", "")


def _n(v, k=2) -> str:
    return f"{float(v):.{k}f}"


def _size(b):
    """(long side, width, height) of the boat's outside in m and its mass in kg, by the lab's catalogue; the scene's walls where the catalogue has no size."""
    size = mass = None
    try:
        from matterix_tasks.chemlab_embodied import crosswalk as X

        e = X.chemlab_catalog().get(b.type) or {}
        size, mass = e.get("size_m"), e.get("total_mass_kg")
    except Exception:  # noqa: BLE001
        pass
    if not size or len(size) < 3:
        return None, mass
    return tuple(float(c) for c in size[:3]), mass


def across(sess, cid) -> float | None:
    """The boat's width across its long side in m, when cid is the boat of this pick and the switch is on; None: any other thing, measured as before."""
    b = getattr(sess, "boat", None)
    if b is None or not on() or getattr(b, "error", None) or getattr(b, "verb", None) != "pick" or getattr(b, "cid", None) != cid:
        return None
    try:
        size, _mass = _size(b)
        return min(size[:2]) if size else None
    except Exception:  # noqa: BLE001 - facts are an aid
        return None


def _pick(b, sess) -> list:
    from . import _facts as F

    size, mass = _size(b)
    _o, yaw, _R = b.inner._boat_pose(b.obj)
    L = []
    if size:
        a, w, h = size
        d = (math.cos(yaw), math.sin(yaw), 0.0)
        if w > a:
            a, w, d = w, a, (-d[1], d[0], 0.0)
        d = F.way(sess, d)
        d = [c * (1.0 if (d[0] if abs(d[0]) > 0.5 else d[1]) >= 0 else -1.0) + 0.0 for c in d]
        L.append(f"{b.cid} lies with its long side ({a * 1e3:.0f} mm) along [{_n(d[0])}, {_n(d[1])}]; across that it is {w * 1e3:.0f} mm wide and {h * 1e3:.0f} mm tall"
                 + ("" if mass is None else f", {float(mass) * 1e3:.1f} g") + ".")
    L.append(f"{b.cid} between the hand's own fingers and off its support counts as picked up.")
    return L


def lines(sess, old) -> list:
    """The boat's lines of a pick or a place; old = the function that writes them as before (switch off, a boat in the tweezers' tips, anything not as expected)."""
    b = getattr(sess, "boat", None)
    if b is None or not on() or getattr(b, "error", None) or getattr(b, "obj", None) in (getattr(b.inner, "boat_hold", None) or {}):
        return old(sess)
    if b.verb == "place":
        return [] if b.inner.held(b.obj) and not b.used else old(sess)          # in the hand's own fingers: a place like any other, its own lines say all of it
    try:
        return [x for x in _pick(b, sess) if x]
    except Exception:  # noqa: BLE001 - facts are an aid
        return old(sess)
