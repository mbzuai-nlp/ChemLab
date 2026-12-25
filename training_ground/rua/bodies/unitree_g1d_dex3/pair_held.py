"""HOST2_PAIR_HELD=1 (default 0): to a hand's MOTION a closed vessel that it has between thumb and fingers, the one on the glass, the other on the screwed-on cap, is a thing in the hand.

gripped() asks for thumb and finger on ONE body (a hand on the cap of a standing bottle grips the cap), so for such a grip the motion had nothing in the hand: the way finder took the vessel for an obstacle and
the contact rule its weight for something met.  run4, all labs, moves of a hand whose state just before said "X with its cap is between them": 119, 12 stopped by X or its cap itself ("in its way: nmr_tube_5_cap;
no way around was found": a lift straight up with the tube 45 mm out of its rack), 36 led round it (up to 0.26 m).  Only the motion reads this: the finder's held things
(around.look), the contact rule's (session._run) and the speed of a hand with something in it.  gripped(), holding(), every judge, the state's words and the turn of a cap stay as they are."""
from __future__ import annotations

import os

import numpy as np

from . import spec as S

FINGERS = ("index", "middle")


def on() -> bool:
    return os.environ.get("HOST2_PAIR_HELD", "0") == "1"


def of(ses, side) -> str | None:
    """What this hand moves: the thing it grips, else (switched on) the closed vessel between its thumb and its fingers."""
    g = ses.gripped(side)
    if g is not None or not on():
        return g
    try:
        return ses._contact_memo("pair_held", side, lambda s: _pair(ses, s))
    except Exception:  # noqa: BLE001 - no reading: as before
        return None


def _pair(ses, side) -> str | None:
    for n in ses.obj_names:
        cap = f"{n}_cap"
        if n.endswith("_cap") or cap not in ses.obj_names:
            continue
        k = ses.obj_names.index(n), ses.obj_names.index(cap)
        f = {d: [float(np.linalg.norm(sum(ses.f_mat[ses.si[l], i] for l in ls))) for i in k] for d, ls in ses.finger_links[side].items()}
        fingers = [max(f[d][i] for d in FINGERS if d in f) for i in (0, 1)]
        if any(f["thumb"][i] >= S.HOLD_FINGER_N and fingers[1 - i] >= S.HOLD_FINGER_N for i in (0, 1)) and _on(ses, n, cap):
            return n
    return None


def _on(ses, n, cap) -> bool:
    """The cap is on its thread (the lab's own word where there is one, else by where it is)."""
    if getattr(ses, "cap_on_thread", None) is not None:
        return bool(ses.cap_on_thread(cap))
    from . import around as AW
    return AW._cap_sits(ses, n)
