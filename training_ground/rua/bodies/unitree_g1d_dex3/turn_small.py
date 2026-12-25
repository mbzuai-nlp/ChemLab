"""12-23 an earlier check after an earlier check (HOST2_TURN_SMALL=1, default 0): a small turn goes as far as it was asked.

A loaded hand hangs a little below where its joints are told to be.  A turn takes its arc from the measured hand, and its joints were planned along that same arc, from the told joints: the first step
of the plan took the hang for a new told place, so the hand went on by the hang once more, with every call again.  A turn of many degrees gets it back on its way (the measured hand is fed back); a turn
of a tenth of a degree is over before that: a full litre leaned by 0.11 and 0.09 deg went 0.18 and 0.17 deg further, always the way the weight pulls (hold 1: 54.2 and 55.1 mL for 50), and of
782 turns with a pour's vessel in run3 + run4 those of 0.75 to 1.5 deg went 0.06 further in the middle, those from 1.5 deg up 0.03 (the count).

Here the joints' plan of a turn under UNDER_DEG starts where the joints are told to be; the arc the measured hand is held to stays the measured one."""
import math
import os

from . import kin as KM

UNDER_DEG = 2.0                        # ours: the count: from here up a turn's own feedback takes the hang out (0.03 deg left)


def on() -> bool:
    return os.environ.get("HOST2_TURN_SMALL", "0") == "1"


def arc(ses, side, axis, c, ang, ref):
    """The arc the joints are planned along: ref (from the measured hand), or for a small turn of a hand that holds no fixed thing the same turn from the pose the told joints stand for."""
    if not on() or abs(math.degrees(ang)) >= UNDER_DEG or ses.on_fixed(side):
        return ref
    p, R = ses._model_pose(ses.qdict(ses.tgt), side, ses.grasp_local)[:2]

    def told(_t, s):
        T = KM.rot_axis(axis, s * ang)
        return c + T @ (p - c), T @ R
    return told
