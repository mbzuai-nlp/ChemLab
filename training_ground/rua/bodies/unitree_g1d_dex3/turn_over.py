"""(asked by rua/skills/_turn_over.py, HOST2_TURN_OVER=1): how far this hand turns a cap in ONE grip about the upright axis when it stands with the cap at a place it is not at yet, or
round a cap that stays where it is, turned otherwise.

Reckoned, not assumed: the places are held_over.py's (the thing's middle at the goal, its axis upright, the hand turned with it), those in the room and out of reach are left out by its own look, and from each of
the others the arm's longest arc is startreach.own_swing(): the joints move() itself would arrive with from the posture the robot has now, the arc regrip.py solves for a turn, as far as it is clear of the room.
Nothing moves.

How near it comes to the number the state then tells (regrip.room): 117 moves of run5 and run6 that brought a held cap over its mouth, asked from the trunk and the hand of the message before (the elbow not known
there, the room not counted): 74 within 8 deg, 87 within 16, the middle difference 0.  Asked from the START of the step it is not good enough (190 grips: 70 within 12): the trunk that will have gone to the
bench for the cap is not known then.  That is why it is told only of a hand that has the cap."""
from __future__ import annotations

import numpy as np

from . import held_over as HO

TURNS = (0, 30, -30, 60, -60, 90, -90)             # deg about the upright axis from how the hand is turned now, or upright from now


def trunk(ses) -> list:
    """What of the posture the answer hangs on besides the hold: column (m), lean and turn (rad)."""
    q = ses.qdict(ses.tgt)
    return [float(q[n]) for n in ses.torso]


def look(ses, hand, p_thing, axis, goal, paths, level=False, turns=TURNS) -> list:
    """[{"turn", "D", "deg"}]: deg None: the hand has no room there, or does not get there.  All in the action frame; paths: the prims of the thing in the hand."""
    from . import startreach as SR

    ph, Rh = ses.hand_pose(hand)
    row = HO.places(ph, Rh, p_thing, axis, goal, level, turns)
    ok, _room = HO._held(ses, hand, [(D, p, R) for _t, D, p, R in row], paths, len(row))
    if not ok:
        ok, _room = HO._held(ses, hand, [(D, p, R) for _t, D, p, R in row], paths, len(row), gap=-HO.MOVE_LETS_M)
    out = [{"turn": t, "D": D, "deg": None} for t, D, _p, _R in row]
    if not ok:
        return out
    fingers = {n: v for n, v in ses.qdict().items() if n.startswith(f"{hand}_hand_")}
    H, c = SR.Hand(ses, hand, ("here", ses.root_R, ses.root_p), fingers, tuple(paths)), ses.oA + ses.RA @ np.asarray(goal, float)
    for i in ok:
        Rw = ses.RA @ row[i][3]
        deg, why = SR.own_swing(H, Rw, ses.oA + ses.RA @ row[i][2] - Rw @ np.asarray(ses.grasp_local, float), c)
        out[i]["deg"] = None if why else deg
        out[i]["closes"] = None if why else H.swung[0]
    return out
