"""(asked by rua/skills/_turn_over.py, HOST2_TURN_OVER=1): the first body's turn_over.py for this hand: how far it turns a cap in ONE grip at a place it is not at yet.

The places and which of them are clear and reached: held_over.py (this body's parts).  The arc: from around.arm_at's joints there (waist and arm, the nearest to the posture now) the arm's longest arc as
regrip.py solves it for a turn, as far as arm and hand are clear of the room.  Nothing moves."""
from __future__ import annotations

import copy
import math

import numpy as np

from rua.bodies.unitree_g1d_dex3 import turn_over as OTHER

from . import around as AW
from . import both_hands as BH
from . import held_over as HO
from . import regrip as RG
from . import spec as S

TURNS = OTHER.TURNS


def trunk(ses) -> list:
    """What of the posture the answer hangs on besides the hold: the pelvis' height (m), its lean (rad), the waist's joints."""
    return [float(ses.h_cmd), float(ses.hip_cmd), *(float(ses.q_cmd[ses.idx[n]]) for n in ses.waist)]


def look(ses, hand, p_thing, axis, goal, paths, level=False, turns=TURNS) -> list:
    """As the first body's: [{"turn", "D", "deg"}]."""
    here, N = BH.Here(ses, hand), HO.N
    ph, Rh = here.hand_pose(hand)
    row = N.places(ph, Rh, p_thing, axis, goal, level, turns)
    ok, _room = N._held(here, hand, [(D, p, R) for _t, D, p, R in row], paths, len(row))
    if not ok:
        ok, _room = N._held(here, hand, [(D, p, R) for _t, D, p, R in row], paths, len(row), gap=-N.MOVE_LETS_M)
    out = [{"turn": t, "D": D, "deg": None} for t, D, _p, _R in row]
    if not ok:
        return out
    fingers = {n: v for n, v in here.qdict().items() if n.startswith(f"{hand}_hand_")}
    H = BH.hand_from_here(here, hand, None, fingers, tuple(paths))
    for i in ok:
        out[i]["deg"] = swing(ses, H, hand, row[i][2], row[i][3], np.asarray(goal, float))
        out[i]["closes"] = None if out[i]["deg"] is None else H.swung[0]
    return out


def swing(ses, H, side, p, R, c) -> int | None:
    """deg of the arm's longest arc about the upright axis through c, from its joints with the grasp point at p and the palm turned R (action frame), as far as it is clear; None: it does not get there."""
    q = AW.arm_at(ses, side, p, R)
    if q is None:
        return None
    s = copy.copy(ses)
    s.q_cmd = np.array(ses.q_cmd, float)
    for n, v in q.items():
        s.q_cmd[s.idx[n]] = v
    s._hand_meas = lambda h, pt=None: s._hand_model(h, s.q_cmd, S.GRASP_POINT[h] if pt is None else pt)[:2]
    arc = RG._Arc(s, side, np.array([0.0, 0.0, 1.0]), c)
    lo, hi, path = arc.best(1.0, 2 * math.pi)
    q0 = s.q_cmd if path is None else path[-1]
    on = [(a, x) for a, x in arc.march(q0, -1.0, abs(lo))[:0:-1]] + arc.march(q0, 1.0, abs(hi)) if hi - lo > 1e-6 else [(0.0, q0)]
    base = {**H.q, **{n: float(q0[s.idx[n]]) for n in s.names if n in H.q}}
    item, room, _w = H.look().gaps(np.array([[float(x[s.idx[n]]) if n in s.idx else base[n] for n in H.joints] for _a, x in on]))
    clear, i0 = (item >= -0.001) & (room >= 0.0), int(np.argmin([abs(a) for a, _x in on]))
    if not clear[i0]:
        return None
    i = j = i0
    while i > 0 and clear[i - 1]:
        i -= 1
    while j < len(on) - 1 and clear[j + 1]:
        j += 1
    H.swung = max(0, round(math.degrees(-float(on[i][0])))), max(0, round(math.degrees(float(on[j][0]))))      # (closing side, opening side, as startreach.own_swing)
    return round(math.degrees(abs(on[j][0] - on[i][0])))
