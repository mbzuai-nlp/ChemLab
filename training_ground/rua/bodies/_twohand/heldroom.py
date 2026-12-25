"""The thing in the hand needs room too, where a start is looked for (HOST2_START_HELD=1, default 0).

The starts that begin with something in the hand asked whether the arm and the hand stand clear, not whether what they hold does: a litre bottle was brought over the spray dryer's feed bottle and met
the dryer's housing at 68 deg of the tilt.  move() has always counted it.  With the setting the picture the start looks at is the one move() looks at: the held thing with its cap and what is fitted on it goes
along with the palm (around.Finder.picture's `held`) and counts as inside something by move()'s own rule for a held thing (its balls are coarser than the hand's: around.py room_only).
Used by the bodies' nearstart (pours: tilting on; pipettes: over the opening) and startreach (where the robot stands for a place or a pour)."""
from __future__ import annotations

import os

import numpy as np


def on() -> bool:
    return os.environ.get("HOST2_START_HELD", "0") == "1"


def carried(ses, side, around, ask=False) -> dict:
    """picture()'s words for what this hand grips now, as the body's own move() names it: with its cap when that sits on it, and what is fitted on it.  {} = switched off, or the hand is empty.
    around: the body's around.py; ask: whoever asks has a setting of its own (tilt_clear.py: HOST2_POUR_HELD)."""
    g = getattr(ses, "gripped", None) if on() or ask else None
    h = g.get(side) if isinstance(g, dict) else g(side) if g is not None else None
    if not h:
        return {}
    prim = lambda o: v if isinstance(v := ses.objects[o], str) else v[1]      # noqa: E731 - the second body keeps (index, prim)
    fitted = [o for o in ses.fitted(h) if o in ses.objects]
    own = [prim(o) for o in (h, f"{h}_cap", *fitted) if o in ses.objects and (o != f"{h}_cap" or around._cap_sits(ses, h))]
    around.finder(ses).unseen = tuple(prim(o) for o in fitted)                # (it goes along and is not looked at: around.look)
    return {"held": {side: own}, "palm_w": {side: (getattr(around, "_world", None) or around.palm_w)(ses, side)}} if own else {}


def as_move(sc, D):
    """D (.., links, things) of a scene, the rows of a held thing as move() takes them against its limit GOAL_DEEP_M (around.py room_only)."""
    from .around import FREE_TOL_HELD_M, FREE_TOL_M, GOAL_DEEP_M

    if not sc.is_held.any():
        return D
    w = np.array(D, float, copy=True)
    h = w[..., sc.is_held, :]
    w[..., sc.is_held, :] = np.where((sc.half <= FREE_TOL_HELD_M) & (h < -sc.gate - 0.0015), h - GOAL_DEEP_M, h + sc.gate - FREE_TOL_M)
    return w


def only_inside(sc, D, wide=0.06):
    """For a search that asks for a gap round the hand: a held thing needs none, it may stand on a bench or in a slot; only what it is inside of counts."""
    from .around import GOAL_DEEP_M

    if not sc.is_held.any():
        return D
    w = as_move(sc, D)
    w[..., sc.is_held, :] = np.where(w[..., sc.is_held, :] < -GOAL_DEEP_M, w[..., sc.is_held, :], wide)
    return w
