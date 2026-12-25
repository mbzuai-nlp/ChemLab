"""How far a hand of the H2 Plus can open at a place, without a move  (asked by rua/skills/_let_go.py, HOST2_LET_GO_ROOM=1): the first body's file with this body's parts (both_hands.shared)."""
from __future__ import annotations

import types

from rua.bodies.unitree_g1d_dex3 import let_go as OTHER

from . import both_hands as BH

N = BH.shared(OTHER, "let_go")
N.BH = BH
N.S = types.SimpleNamespace(**{**vars(N.S), "SHAPES": {**N.S.SHAPES, "open": {"aperture": None}}})          # (the open hand has a pose, no opening)

OPEN_MM = 127          # between the thumb's pad and the index and middle finger's in the shape open (robot model)


def room(ses, hand, xyz, R, shape, open_m, names=()) -> dict | None:
    return N.room(BH.Here(ses, hand), hand, xyz, R, shape, open_m, names)
