"""HOST2_REGRIP_TRUNK, default 0: a turn with regrip where the arm alone has next to no arc left.
regrip.py solves the arc with the arm's seven joints, the trunk stands.  The move that brought the hand there used column, lean and waist too and may end with the wrist at the end of its joints: "the right
arm's joints allow only 8 deg of turning about that axis from this pose" was the first answer to 10 of 14 tries at lab 5's valves in run4 (14 refusals; 23 more in 6 uncaps), where a plain turn(),
which may use the trunk, had 90 deg.  Computed at three of these poses: the arm 12 to 56 deg, with the trunk 104 and more.  So: is the arm's arc shorter than BELOW_DEG and than what is asked, and is the other
hand free (it rides on the trunk), the arc is solved again with column, lean and waist among its joints, and taken when it is MORE_DEG longer."""
from __future__ import annotations

import math
import os

import numpy as np

from . import spec as S

BELOW_DEG, MORE_DEG = 60.0, 15.0
GOES_DEG = {S.WAIST_PITCH_JOINT: 25.0, S.WAIST_YAW_JOINT: 45.0}          # how far lean and waist may go (unbounded they went to 76 and 128 deg)


def on() -> bool:
    return os.environ.get("HOST2_REGRIP_TRUNK", "0") == "1"


def trunk_arc(ses, side, task, axis, centre):
    from . import regrip as RG

    class Trunk(RG._Arc):
        def __init__(self):
            super().__init__(ses, side, task, axis, centre)
            arm, t = self.joints, [ses.J[n] for n in ses.torso]
            self.joints, self.watch = list(ses.torso) + arm, ("left", "right")
            self.lo, self.hi, self.w = np.r_[ses.lo[t], self.lo], np.r_[ses.hi[t], self.hi], ses._cost(self.joints)      # (the column stands at its lower end as a rule: no margin there)
            at = np.array([self.q[n] for n in self.joints])
            for n, b in GOES_DEG.items():                                                       # no farther from how the body stands now: nobody looks at the room on the way
                i = self.joints.index(n)
                self.lo[i], self.hi[i] = max(self.lo[i], at[i] - math.radians(b)), min(self.hi[i], at[i] + math.radians(b))
            self.x0 = np.clip(at, self.lo, self.hi)

        def starts(self):
            return [self.x0] + [np.r_[self.x0[:len(ses.torso)], s] for s in super().starts()[1:]]
    return Trunk()


def went(ses, arc, A, Q, reach) -> dict:
    """(the model is told what the turn does with the body): how far column (m), lean and waist (deg) go over this arc, and the free hand with them; {}: the arm alone turns."""
    if not set(ses.torso) <= set(arc.joints):
        return {}
    a = np.degrees(np.asarray(A, float))
    X = np.asarray(Q, float)[(a >= min(reach) - 0.1) & (a <= max(reach) + 0.1)]
    if len(X) < 2:
        return {}
    i = {n: arc.joints.index(n) for n in ses.torso}
    col, lean, waist = X[:, [i[n] for n in ses.torso if n not in GOES_DEG]].sum(axis=1), *(np.degrees(X[:, i[n]]) for n in GOES_DEG)
    ends = lambda v, k: [round(float(v.min()), k), round(float(v.max()), k)]          # noqa: E731
    return {"trunk_went": {"height_m": ends(col, 2), "lean_deg": ends(lean, 0), "turn_deg": ends(waist, 0)}}


def longer(ses, side, task, axis, centre, now, sign, need, far=None):
    """now = (arc, (angles, joints, swivel path)) of the arm alone: the same, or the arc with the trunk."""
    from .session import OTHER

    reach = lambda g: float(max(g[0]) - min(g[0]))  # noqa: E731
    if reach(now[1]) >= min(need, math.radians(BELOW_DEG)) or ses.gripped(OTHER[side]) or ses.on_fixed(OTHER[side]):
        return now
    arc = trunk_arc(ses, side, task, axis, centre)
    got = arc.best(sign, need, **({} if far is None else {"far": far}))
    return (arc, got) if reach(got) > reach(now[1]) + math.radians(MORE_DEG) else now
