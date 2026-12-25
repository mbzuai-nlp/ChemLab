"""HOST2_NEAR_FELT, the host's half (the rule: bodies/unitree_g1d_dex3/near_felt.py): the vessels round the robot that a hand could push over: they stand, in no hand, and nothing stands round
their foot (a tube in its rack or a vial in an instrument's hole leans 5 to 10 deg there and cannot go over: free_thing.py).  Looked at once per place: kept until the vessel has moved."""
from __future__ import annotations

import math
import os

ENV = "HOST2_NEAR_FELT"
FAR_M, MOVED_M = 1.6, 0.002                   # from the robot's middle; a place is new from here on


def names(sess) -> tuple:
    """The scene names; (): off, or nothing there"""
    if os.environ.get(ENV, "0") != "1" or os.environ.get("HOST2_THING_FELT", "0") not in ("1", "2"):
        return ()
    from rua.isaac import checks as CH
    from rua.skills import _facts as F
    inner, out = sess.inner, []
    seen = sess.__dict__.setdefault("_near_free", {})
    try:
        from rua.isaac import observe as OB
        x0 = [float(a) - float(b) for a, b in zip(sess.bs.root_p, OB.env_origin(inner))]
    except Exception:  # noqa: BLE001
        x0 = None
    for cid in list(getattr(inner.scene, "containers", None) or {}):
        try:
            n = CH.scene_name(inner, cid)
            p, q = inner.pose(n)
            p = [float(c) for c in p]
            if x0 is not None and math.dist(p[:2], x0[:2]) > FAR_M or float(inner.tilt_deg([float(c) for c in q])) > 20.0 or inner.held(n):
                continue
            was = seen.get(cid)
            if was is None or math.dist(was[0], p) > MOVED_M:
                d = F.item(sess, cid)
                top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
                was = seen[cid] = (p, not (d["r"] < 0.03 and F.holder_top(sess, d["base"], top, d["r"], (n, f"{n}_cap")) is not None))
            if was[1]:
                out.append(n)
        except Exception:  # noqa: BLE001 - this one is not felt, never the end of a motion
            continue
    return tuple(out)


def tell(sess) -> None:
    """session.act, before the body moves"""
    if sess.bs is not None:
        sess.bs.felt_near = names(sess)
