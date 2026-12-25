"""HOST2_THING_FELT, the host's half (the rule itself: bodies/unitree_g1d_dex3/thing_felt.py): which thing can be pushed over at all in the call that begins.

The container the open step works on, in no hand and not lying, with nothing that stands round it.  A tube in its rack or a vial in an instrument's pocket leans 5 to 10 deg in its hole and cannot go over:
of run4's 341 done picks 10 had such a lean on the way (racks 7, the GC's pocket 2, a cell 1) and none of the 32 falls was there.  "Round it" as the text means it with "stands in ..,
which reaches up to z .." (skills/_facts.py holder_top)."""
from __future__ import annotations

import os

from rua.host2 import screw_upright as SU

ENV = "HOST2_THING_FELT"


def name(sess, was) -> str | None:
    """was: session._item_now() at the call's start.  The scene name of the thing the body feels; None: nothing to feel."""
    if os.environ.get(ENV, "0") not in ("1", "2") or not was or was.get("held") or float(was.get("tilt") or 0.0) > 45.0:
        return None
    from rua.skills import _facts as F
    try:
        d = F.item(sess, was["name"])
        n, top = d["n"], d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
        return None if d["r"] < 0.03 and F.holder_top(sess, d["base"], top, d["r"], (n, f"{n}_cap")) is not None else n
    except Exception:  # noqa: BLE001 - the rule stays off for this call, never the end of a motion
        return None


def slim(sess, was) -> bool:
    """Taller than twice its width (HOST2_TOP_FELT): a 2 mL vial 2.7, a 20 mL one 3.8, a cuvette 3.6; a 100 mL bottle 1.9, a crucible 0.8."""
    from rua.skills import _facts as F
    try:
        d = F.item(sess, was["name"])
        top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
        return sum((float(a) - float(b)) ** 2 for a, b in zip(top, d["base"])) ** 0.5 > 4.0 * d["r"] > 0.0
    except Exception:  # noqa: BLE001 - then the lean alone, as without the switch
        return False


def tell(sess, was) -> None:
    """session.act, before the body moves: the body knows the thing of this call."""
    if sess.bs is not None:
        sess.bs.felt = name(sess, was)
        SU.tell(sess)                                                                               # (HOST2_SCREW_UPRIGHT=5,KIND,..)
        sess.bs.felt_uncap = (getattr(sess, "step", None) or {}).get("verb_class") == "uncap"      # (HOST2_NIP_CAP_LIGHT=2, lets_go.press_wide)
        if sess.bs.felt and os.environ.get("HOST2_TOP_FELT", "0") == "1":
            sess.bs.felt_slim = slim(sess, was)
