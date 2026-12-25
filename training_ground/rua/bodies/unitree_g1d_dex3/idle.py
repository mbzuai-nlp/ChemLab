"""HOST2_IDLE_ARM=1, default 0: the empty other arm comes in before a leaf that is swung meets it.

A turn's plan looks at the turning hand against the robot's own other arm, head, trunk and chassis, and at the leaf against head and trunk (led.py, leafway.py); the other arm was not looked at against the
leaf.  It hangs where the last motion left it, before the breast, and goes along with the waist: the leaf met it in 24 of run5's first 480 door tries (a diffractometer's door 44 of 69 deg, a cupboard's, a
fridge's), 7 of them lost.  A hand that holds something or is on something fixed stays where it is.  What the arm does is what tuck() does, by the same way finder, and the outcome says so."""
from __future__ import annotations

import os

import numpy as np

from .leafway import ROOM_M


def on() -> bool:
    return os.environ.get("HOST2_IDLE_ARM", "0") == "1"


def met(ses, side, joints, q0, Q, leaf, per) -> int | None:
    """The point of the way (0 = where it stands) at which the leaf comes to the other arm, elbow to fingertips; None: it does not.  per: the share of the whole turn from one point to the next."""
    from .led import _spheres

    other = "right" if side == "left" else "left"
    sp = {k: v for k, v in _spheres().items() if k.startswith(other)}
    for i, x in enumerate(Q):
        T, _ = ses.K.fk(dict(q0, **{n: float(v) for n, v in zip(joints, x)}), list(sp))
        if any(leaf.gap(i * per, v[:, :3] @ T[k][0].T + T[k][1], v[:, 3]) < ROOM_M for k, v in sp.items()):
            return i
    return None


def comes_in(ses, side, joints, Q, share, leaf) -> str | None:
    """Before a planned swing (Q: its points, share: of the whole turn): the other arm, when it is empty and the leaf would meet it, is tucked -> what is said of it; None: nothing was in the way."""
    other = "right" if side == "left" else "left"
    if leaf is None or len(Q) < 2 or ses.gripped(other) or ses.holding(other) or ses.on_fixed(other):
        return None
    i = met(ses, side, joints, ses.qdict(ses.tgt), Q, leaf, share / (len(Q) - 1))
    if i is None:
        return None
    o = ses._do_tuck({"hand": other})
    ses.log(f"idle arm: the leaf would meet the {other} arm at point {i} of {len(Q) - 1}: tuck {o['status']}")
    return f"the {other} arm came in first (the leaf would have met it)" if o["status"] == "reached" else f"the {other} arm, which the leaf would meet, did not come in: {o.get('message')}"
