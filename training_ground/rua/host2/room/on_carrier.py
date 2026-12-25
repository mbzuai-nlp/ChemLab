"""HOST2_ON_CARRIER=1 (default 0): the place on top of another container is where that container stands, not where it should stand.

Why.  A place like "filter_flask_1:top" (a funnel on a filter flask, a reflux tube on a flask) is worked out by the lab from the middle of the carrier's own place.  A hand may set the carrier
down up to 40 mm beside that middle and is judged right; the place on top of it then stays where it was: 12-24, by hand, the flask stood 28 mm beside the middle of its slot, the funnel's
place, its live line, its reward and the helper's own setting down were all told 28 mm beside the flask's mouth, and the lab's hold (5 mm, at the mouth itself) could not take it.
Here the place moves along with its carrier, in the plane and in height, for the text, the judge (same 40 mm, 25 mm, 15 deg, now round the real mouth), the reward and the helper alike.
Left as it is: a carrier within SAME_M of its place, one that is not at its place at all (in a hand, fallen: further than the lab's own place rule), and seats beside the carrier's axis (a rack's)."""
from __future__ import annotations

import copy
import math
import os

ENV, SAME_M, FAR_M, HIGH_M, AXIS_M, LEAN_DEG = "HOST2_ON_CARRIER", 0.001, 0.040, 0.025, 0.005, 10.0


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def shift(rest, under, base) -> tuple | None:
    """(dx, dy, dz) in m by which a seat at `rest`, worked out from a carrier standing at `under`, moves with the carrier whose base is at `base`; None: nothing to move."""
    if math.dist(rest[:2], under[:2]) > AXIS_M:
        return None
    d = tuple(float(b) - float(u) for b, u in zip(base, under))
    side = math.hypot(d[0], d[1])
    return None if side > FAR_M or abs(d[2]) > HIGH_M or (side < SAME_M and abs(d[2]) < SAME_M) else d


def moved(inner, target0, loc, t):
    """The target t of loc = {"on": carrier} at the carrier as it stands; t itself where nothing is to be moved."""
    from rua.skills import _reward as RW

    sc, c = inner.scene, loc["on"]
    n = (getattr(sc, "containers", None) or {}).get(c)
    under = sc.loc_now(c) if n is not None else None
    ut = target0(dict(under), c) if under else None
    if ut is None or float(inner.tilt_deg(inner.pose(n)[1])) > LEAN_DEG:
        return t
    d = shift([float(x) for x in t.rest_w], [float(x) for x in ut.rest_w], [float(x) for x in RW.base_point(inner, n)])
    if d is None:
        return t
    t = copy.copy(t)                                                             # the lab keeps its targets: never changed in place
    t.rest_w = tuple(float(a) + b for a, b in zip(t.rest_w, d))
    return t


def off(inner) -> None:
    """Comes off before anything else wraps scene.target again (a second room on the same scene)."""
    sc = inner.scene
    sc.target = getattr(sc.target, "_on_carrier", None) or sc.target


def install(inner) -> bool:
    """Once per room, after everything else that wraps scene.target; True: installed now."""
    off(inner)
    sc = inner.scene
    if not on():
        return False
    target0 = sc.target

    def target(loc, cid=None, *a, **k):
        t = target0(loc, cid, *a, **k)
        if t is None or not isinstance(loc, dict) or not loc.get("on"):
            return t
        try:
            return moved(inner, target0, loc, t)
        except Exception as exc:  # noqa: BLE001 - the lab's own place then
            print(f"[rua] on_carrier: {exc!r}"[:300], flush=True)
            return t

    target._on_carrier = target0
    sc.target = target
    return True
