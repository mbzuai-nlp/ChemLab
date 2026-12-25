"""(HOST2_DOOR_FACTS5; why: rua/bodies/unitree_g1d_dex3/follow.py): how far round a line this body's hand gets from a pose it is not in yet: the arc of its turn control
(tilt_room.march), from the joints the reach check finds for that pose.  Nothing moves, nothing in the way is counted."""
from __future__ import annotations

import math

import numpy as np

from . import spec as S
from .tilt_room import march

# (m, deg) that the hand may be beside its arc: session._servo's path waits only when the hand is further behind it, so a hand at the end of a joint goes on that far beside the arc, and the leaf with it.
# Against turns of 12-23 in the simulator (fridge_4c from u_m -0.36, v_m 0.42; turned, reckoned): left hand, palm right, from the shut grip 41.4 (balance), 40.1; right hand, fingers left,
# from the shut grip 24.5 (joint limit), 27.5; right hand, palm left, from 40 deg open 24.1 (joint limit), 23.5
LAG = (S.REF_LAG_M, S.REF_LAG_DEG)


def follow_deg(ses, side, xyz, R, centre, axis, deg):
    """Degrees (0 .. |deg|) of the turn by deg about axis (unit, right-handed) through centre that the hand has from its grasp point at xyz turned R (hand frame), all in the action frame; None: the arm does not
    get to that pose at all."""
    from . import around as AW
    from .session import R_REF, rot_axis, step_about

    p, H, c, k = np.asarray(xyz, float), np.asarray(R, float), np.asarray(centre, float), np.asarray(axis, float)
    x = AW.arm_at(ses, side, p, H @ R_REF)
    if x is None:
        return None
    q = ses.q_cmd.copy()
    for n, v in x.items():
        q[ses.idx[n]] = v
    sign, other = math.copysign(1.0, deg), "left" if side == "right" else "right"
    got, q1 = march(ses, side, q, lambda a: (c + rot_axis(k, sign * a) @ (p - c), rot_axis(k, sign * a) @ H), abs(float(deg)), [ses._keep(other)] if ses._stays(other) else (), LAG)
    if got <= 0.0:
        return 0.0
    R1 = ses._hand_model(side, q1, S.GRASP_POINT[side])[1]
    return round(max(0.0, min(got, sign * math.degrees(step_about(R1 @ (H @ R_REF).T, k)))), 1)      # how far the hand has turned then, not how far its path is ahead of it
