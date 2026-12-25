"""HOST2_POUR_ROOM=1: how far this arm can turn what it holds about an axis through a point: the reckoning of turn() itself (session.py _do_turn: the arm alone, then with the elbow
giving way, then with column and waist), on the body model.  Nothing moves; the room is not asked."""
from __future__ import annotations

import math

import numpy as np

from . import kin as KM, regrip, spec as S


# (deg/s, deg): the furthest that a held litre bottle (0.97 L in it) leaned past the end of a turn() before it stood.  12-23 (a record of the project, acetanilide lab, right hand, turns of 20 deg, two
# each: 30: 0.16, 0.12; 20: 0.10, 0.08; 15: 0.04, 0.09; 10: 0.03, 0.01; 5: 0.01, 0.01; it then stood within 0.04 deg of the end) and the pours of that day (30: 0.20 once; 27 turns at 2 to 5: 0.06 at most)
SWING = ((30, 0.20), (15, 0.09), (5, 0.06))
# HOST2_POUR_SWING=1 measured again, the litre leaned FORWARD over the feed bottle: turns of 0.09 and 0.11 deg at 3 deg/s went 0.17 and 0.18 past their end (54.2 and 55.1 mL of
# 50, twice WRONG_AMOUNT; the text had said 0.06 at most); to the side 0.03 (4 turns).  A turn begins at the measured hand, the joints at what was commanded: under a litre that is a small jolt.
SWING_AGAIN = ((30, 0.20), (15, 0.11), (5, 0.18))
# (HOST2_POUR_SWING_TRUE=1, with HOST2_TURN_SMALL=1) both bottles together, the furthest past the asked end: the 250 mL acid bottle held 0 to 112 mm beside the line it is turned about, 28 turns of run5, the
# rehearsal of next_h and by hand: 15 deg/s 0.20 (rehearsal, k 58: 49.5 of 45 mL, the text had said 0.09), 10: 0.13, 5 to 8: 0.10, 3: 0.05 (8 turns, 4 of them read to 0.01 deg); 30: the litre's.  Left out: 0.40 and 0.33 at 15 deg/s, two
# turns that began with the bottle pressed against the balance.
SWING_TRUE = ((30, 0.20), (15, 0.20), (10, 0.13), (5, 0.10), (3, 0.05))


def reach(ses, side, axis, centre, deg) -> float:
    """deg (> 0) of that turn the joints allow from where the hand is; reckoned once for a pose of the robot."""
    from .session import OTHER, _Task

    if deg <= 0.0:
        return 0.0
    axis, c, ang = np.array(axis, float), np.array(centre, float), math.radians(deg)
    axis = axis / np.linalg.norm(axis)
    key = (side, *np.round(axis, 2), *np.round(c, 3), round(deg), *(round(float(q), 2) for q in ses.tgt))
    memo = ses.__dict__.setdefault("_tilt_room", {})
    if key in memo:
        return memo[key]
    p0, R0 = ses.hand_pose(side)
    task = _Task(side, ses.grasp_local, p0, R0, c + KM.rot_axis(axis, ang) @ (p0 - c), KM.rot_axis(axis, ang) @ R0)

    def ref(t, s):
        Rs = KM.rot_axis(axis, s * ang)
        return c + Rs @ (p0 - c), Rs @ R0

    joints, arc = list(ses.arm[side]), ang * float(np.linalg.norm(np.cross(axis, p0 - c)))
    m = max(2, int(math.ceil(deg / S.PLAN_STEP_DEG)), int(math.ceil(arc / S.PLAN_STEP_M)))
    ok = ses._plan([task], joints, ses.qdict(ses.tgt), ref, m=m)[1]
    if ok < 1.0:
        ok = max(ok, regrip.arc_path(ses, side, task, axis, c, ang)[1])
    if ok < 1.0:
        more = [ses._keep_task(OTHER[side])] if ses.gripped(OTHER[side]) else []
        ok = max(ok, ses._plan([task] + more, ses.torso + joints + (ses.arm[OTHER[side]] if more else []), ses.qdict(ses.tgt), lambda t, s: ref(t, s) if t is task else t.ref(s), m=m)[1])
    if len(memo) > 40:
        memo.clear()
    memo[key] = float(ok) * deg
    return memo[key]
