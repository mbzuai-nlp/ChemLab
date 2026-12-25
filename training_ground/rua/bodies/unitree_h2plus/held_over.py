"""Where a hand of the H2 Plus that holds a thing has to be for that thing to stand upright at a place, as it really sits in the fingers  (asked by rua/skills/_cap_over.py, HOST2_CAP_OVER=1).

The search is the first body's file (rua/bodies/unitree_g1d_dex3/held_over.py) with this body's parts (both_hands.shared).  take(), the grip of a cap that lies on its side, is not here: its table of
grips (cap_takes.json) was measured for the other hand; without it the text says nothing of such a grip, as before."""
from __future__ import annotations

from rua.bodies.unitree_g1d_dex3 import held_over as OTHER

from . import both_hands as BH

N = BH.shared(OTHER, "held_over")
N.BH = BH
TURNS, places, upright = N.TURNS, N.places, N.upright


def look(ses, hand, p_thing, axis, goal, paths, level=False, enough=1) -> tuple:
    return N.look(BH.Here(ses, hand), hand, p_thing, axis, goal, paths, level, enough)


def over_there(ses, hand, about, axis, paths) -> tuple | None:
    return N.over_there(BH.Here(ses, hand), hand, about, axis, paths)
