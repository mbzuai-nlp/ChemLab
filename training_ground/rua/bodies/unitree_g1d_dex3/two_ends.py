"""HOST2_POUR_TWO_ENDS=1: a vessel that the thumb's end and one finger's end alone hold.  About the line between the two ends only their friction turns it with
the hand; across that line the two bear its weight as a pair.  Recorded (run5 and the rehearsal of next_h, 279 turns of 15 deg or more in tip and nip, no contact), the
weight's torque about that line on the way against turns in which the vessel swung 10 deg or more in the fingers: under 4 mN m 7 of 193, 4 to 16 mN m 9 of 61, 16 and more 11 of 25.
By hand the 50 mL flask, 81 g, 32 mN m: the hand turned 70 deg, the flask 4; across the line it slipped 0.1 deg."""
from __future__ import annotations

import numpy as np

from . import spec as S
from .session import _np

WHOLE_HAND = ("power", "hook", "open", "point")       # the palm is on it too, or nothing is held between two ends


def hold(ses, side, name) -> dict | None:
    """{"line": unit vector from the finger's end to the thumb's (action frame), "g": what it weighs now with what is in it, "arm_mm": how far its middle of mass is from that line,
    "mNm": the weight's torque about the line once it leans 90 deg about it}; None: not held by two ends alone.  Read, nothing moves."""
    if ses.shape.get(side) in WHOLE_HAND:
        return None
    on = [f for f, n in ses._finger_on(side, name).items() if n >= S.HOLD_FINGER_N]
    table = ses._faced(side)[0]
    if len(on) != 2 or "thumb" not in on or any(f not in table for f in on):
        return None
    a, b = ses._pad(side, "thumb", table), ses._pad(side, next(f for f in on if f != "thumb"), table)
    d = float(np.linalg.norm(a - b))
    if d < 1e-4:
        return None
    line, ks = (a - b) / d, ses._parts(name)
    m = _np(ses.rv_obj.get_masses()).reshape(-1).astype(float)[ses._rperm]      # (as they are now: obj_mass is from the step's begin)
    kg = [float(m[k]) for k in ks]
    if sum(kg) <= 0.0:
        return None
    com = sum(w * np.asarray(ses.to_action(ses.obj_com(ses.obj_names[k])), float) for w, k in zip(kg, ks)) / sum(kg)
    arm = float(np.linalg.norm(np.cross(com - 0.5 * (a + b), line)))
    return {"line": [round(float(c), 3) for c in line], "g": 1e3 * sum(kg), "arm_mm": 1e3 * arm, "mNm": 9810.0 * sum(kg) * arm}
