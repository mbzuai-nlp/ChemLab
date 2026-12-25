"""HOST2_NIP_STRAIGHT=1: the last push of a "nip" goes straight from tip to tip.

What was wrong: a closing hand that touches sets every joint's target GRIP_LEAD further "the way it was going" (session._run_fingers, close_on.close, cap_other_hand.press).  In "nip" the two far joints
(thumb_2, index_1) STRETCH while the near ones close: the same angle on both drives the thumb's tip 1.1 times as hard along the thing as into it, the index's 2.1 times (URDF); the pads hold 0.75.
So the tips slide along the thing and push it up or down, by as much as they hold it.  Rigs without a lab (a 2 ml vial in the air, its cap turned by the other hand).
Now: the force that lead stands for (NEWTON_PER_RAD, as measured in those rigs), along the line between the two tips: target = joint + J^T F / stiffness, at the pose the finger has.  No more force than before;
other shapes, thumb_0 and the middle finger as before.  Two values: 1 = only on a very light screw-cap vessel and its cap on it (light_bodies.small: the 2 ml vials; its cap alone, 0.24 g, was pressed through to 8 mm and fell out at the lift, 2 of 3), 2 = on every thing.
And the tips stay on it (settle): they meet the glass at speed, the contact rattles some 25 steps between 0 and 10 N, and the call read its forces 12 steps after the touch: on a zero it said "nothing between its
fingers" with the tips at the glass (lab 1, k 283).  Now it waits until both press for some steps in a row, and presses again if they do not.  0 (default) = as before."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_NIP_STRAIGHT"
NEWTON_PER_RAD = 50.0            # measured in the rigs: lead 0.07 rad: 3.5 N at each tip, 0.04: 1.9 N
SETTLE_ROW, SETTLE_STEPS, SETTLE_AGAIN = 8, 48, 2      # ours: both tips press for so many physics steps in a row; looked for so long; so often pressed again
JOINTS = {"thumb": ("thumb_1", "thumb_2"), "index": ("index_0", "index_1")}


def on(shape) -> bool:
    return shape == "nip" and os.environ.get(ENV, "0") in ("1", "2")


def _meant(ses, side) -> bool:
    if os.environ.get(ENV) == "2":
        return True
    from rua.host2 import light_bodies as LB
    at = getattr(ses, "cap_on_thread", None)
    on = set(dict(ses._digits_on(side)).values())
    if at is not None and any(o.endswith("_cap") and not at(o) for o in on):
        return False
    return any(LB.small(ses, o) for o in on)


def leads(ses, side, lead, S) -> dict:
    """{joint: rad past where it stands} so that the thumb's and the index's tip press straight at each other with the force that `lead` stands for"""
    q, link = ses.qdict(), {f: f"{side}_hand_{S.NIP_POINTS[f][0]}_link" for f in JOINTS}
    names = {f: [f"{side}_hand_{j}_joint" for j in js] for f, js in JOINTS.items()}
    T, _ = ses.K.fk(q, list(link.values()) + [f"{side}_hand_{j}_link" for js in JOINTS.values() for j in js])
    y = np.array([1.0, 1.0 if side == "left" else -1.0, 1.0])
    tip = {f: T[link[f]][1] + T[link[f]][0] @ (np.asarray(S.NIP_POINTS[f][1], float) * y) for f in JOINTS}
    line = tip["index"] - tip["thumb"]
    line = line / float(np.linalg.norm(line))
    out = {}
    for f, into in (("thumb", line), ("index", -line)):
        for j, n in zip(JOINTS[f], names[f]):
            R, p = T[f"{side}_hand_{j}_link"]
            arm = float(into @ np.cross(R @ ses.K.joints[n]["axis"], tip[f] - p))                                  # m: the tip's way toward the other for a radian of this joint
            out[n] = NEWTON_PER_RAD * float(lead) * arm / S.FINGER_STIFFNESS
    return out


def press(ses, side, shape, lead, fingers, S) -> bool:
    """The targets of the thumb and the index (those of them in `fingers`: they touched) go on by leads().  False: not this shape or both are not there; nothing was moved"""
    if not on(shape) or not all(f in fingers for f in JOINTS) or not _meant(ses, side):
        return False
    for n, d in leads(ses, side, lead, S).items():
        j = ses.J[n]
        ses.tgt[j] = float(np.clip(ses.q[j] + d, ses.lo[j], ses.hi[j]))
    return True


def settle(ses, side, shape, lead, S) -> int:
    """After press(): on until both tips press on it for SETTLE_ROW steps in a row; if they do not within SETTLE_STEPS, pressed again from where they are.  -> physics steps"""
    steps, row = 0, 0
    for again in range(SETTLE_AGAIN + 1):
        for _ in range(SETTLE_STEPS):
            ses._step()
            steps += 1
            f = ses.finger_force(side)
            row = row + 1 if min(f["thumb"], f["index"]) > S.FINGER_CONTACT_N else 0
            if row >= SETTLE_ROW:
                return steps
        if again < SETTLE_AGAIN:
            for n, d in leads(ses, side, lead, S).items():
                j = ses.J[n]
                ses.tgt[j] = float(np.clip(ses.q[j] + d, ses.lo[j], ses.hi[j]))
    return steps


def ratio(ses, side, lead_of: dict, S) -> dict:
    """{finger: push along the thing / push toward the other tip} of these joint leads (a test's and a table's number)"""
    q = ses.qdict()
    T, _ = ses.K.fk(q, [f"{side}_hand_{j}_link" for js in JOINTS.values() for j in js])
    y, out = np.array([1.0, 1.0 if side == "left" else -1.0, 1.0]), {}
    tip = {f: T[f"{side}_hand_{S.NIP_POINTS[f][0]}_link"][1] + T[f"{side}_hand_{S.NIP_POINTS[f][0]}_link"][0] @ (np.asarray(S.NIP_POINTS[f][1], float) * y) for f in JOINTS}
    line = (tip["index"] - tip["thumb"]) / float(np.linalg.norm(tip["index"] - tip["thumb"]))
    for f, into in (("thumb", line), ("index", -line)):
        ax = [T[f"{side}_hand_{j}_link"][0] @ ses.K.joints[f"{side}_hand_{j}_joint"]["axis"] for j in JOINTS[f]]
        col = [np.cross(a, tip[f] - T[f"{side}_hand_{j}_link"][1]) for a, j in zip(ax, JOINTS[f])]
        side_ = np.cross(ax[0], into)
        A = np.array([[into @ c for c in col], [side_ @ c for c in col]])
        F = np.linalg.solve(A.T, S.FINGER_STIFFNESS * np.array([lead_of[f"{side}_hand_{j}_joint"] for j in JOINTS[f]]))
        out[f] = abs(float(F[1] / F[0]))
    return out
