"""How far above a level surface the grip point of the open hand is when the hand's lowest part touches it (mm), per shape and way of holding the hand:
the table LOW_MM of rua/bodies/unitree_h2plus/closing.py.  From the maker's collision meshes on the robot model, no simulator.  Prints the table.

    PYTHONPATH=. python -B -m rua.bodies.unitree_h2plus.checks.hand_low"""
from __future__ import annotations

import math

import numpy as np

from rua.bodies.unitree_h2plus import closing as CL, session as SM, spec as S
from rua.bodies.unitree_h2plus.model import kin

H = "left"


def points(m, V, shape, opening=0.0) -> np.ndarray:
    """All mesh vertices of the hand from the grasp point, hand frame; opening 0 = the shape fully open, 1 = closed."""
    a, b = S.SHAPE_Q[shape]["open"] or {}, S.SHAPE_Q[shape]["closed"]
    q = {f"{H}_{k}": a.get(k, 0.0) + opening * (b.get(k, 0.0) - a.get(k, 0.0)) for k in set(a) | set(b)}
    T = m.fk(q)
    Rp, pp = [x[0] for x in T[S.PALM_LINK.format(side=H)]]
    P = np.concatenate([(v @ T[k][0][0].T + T[k][1][0] - pp) @ Rp for k, v in V.items()]) - np.array(S.GRASP_POINT[H])
    return P @ SM.R_REF.T


def table(opening=0.0) -> dict:
    m = kin.Model()
    V = {k: m.mesh_vertices(k) for k in m.links if k.startswith(f"{H}_") and any(k.startswith(f"{H}_{f}") for f in S.FINGERS + ("hand",))}
    V = {k: v for k, v in V.items() if len(v)}
    out = {}
    for shape in CL.LOW_MM:
        P, g, row = points(m, V, shape, opening), np.array(CL.grip_from_point(shape)), {}
        for name, pitch, roll in CL.WAYS:
            R = SM.euler_H(0.0, pitch, roll)
            row[name] = int(round(1e3 * float((R @ g)[2] - (P @ R.T)[:, 2].min())))
        out[shape] = row
    return out


if __name__ == "__main__":
    for s in (0.0, 0.6):
        print("opening", s, table(s))
