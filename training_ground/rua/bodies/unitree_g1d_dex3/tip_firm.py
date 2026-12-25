"""HOST2_TIP_FIRM=1 (default 0): the shape "tip" (thumb and index alone) holds a thing 25 mm wide or wider with the closing lead every other shape has: about 13 N a finger in place of 5.
Why: run6, rounds 1 to 14: 34 of 66 lost pours (13 of 180 done ones) had a vessel turned 20 deg or more in the fingers or fallen out of them, nearly all held in "tip"; the lost ones of 25 mm and more: 50 mL tubes, the 50 mL flask, the crucible; slot 12 k 181: the hand over the
funnel as told, one turn about the lip as told, and the flask fell out of the hand at 89 deg.  The 5 N (spec.GRIP_LEAD_OF) were found on 12-22 on the 2 mL vial, 12 mm wide, which 13 N pushed out sideways: thin things keep them.
By hand (20:04 to 20:39, the same starts): the 50 mL flask, 67 g: 5 N out of the hand, 10 N kept twice, slid 38 deg; 81 g: 10 N out of the hand.  The full 50 mL tube: 10 N slid 15, 11 and 12 deg, 13 N not at all, 46.9 of 47 mL in.
Not a lab rule, and within the real hand's own strength (spec.py: the finger motors' 1.4 N m, 14 N and more at the pads)."""
import os

import numpy as np

from . import spec as S

WIDE_M = 0.025                         # between the pads in run6: 2 mL vials 10 to 14, 15 mL tubes 14 to 19, 20 mL vials 19 to 24 | 50 mL tubes 26 to 31, the 50 mL flask 26 to 28, crucibles 30 to 44: a limit where no kind of thing stands on both sides
FIRM_RAD = S.GRIP_LEAD_RAD              # 0.125, about 13 N; spec.GRIP_LEAD_OF["tip"] is 0.04, about 5 N


def on() -> bool:
    return os.environ.get("HOST2_TIP_FIRM", "0") == "1"


def width(ses, side) -> float:
    """Thumb pad to index pad (m).  Not ses.opening(): that measures by the shape the hand had BEFORE this closing (from open, pinch or power: to the middle of index and middle finger, 37 mm and more on a 12 mm vial)."""
    return float(np.linalg.norm(ses._pad(side, "thumb") - ses._pad(side, "index")))


def lead(ses, side, shape, was):
    """The closing lead (rad) of a digit that stands on the thing between thumb and index."""
    return max(was, FIRM_RAD) if on() and shape == "tip" and ses.gripped(side) and width(ses, side) >= WIDE_M else was


def targets(grip) -> dict:
    """The drive targets of a recorded grip (grips.json) as they are set at a hand-over; the thumb's root, which does not press, as recorded."""
    t = grip["targets"]
    if not on() or grip.get("shape") != "tip" or float(grip.get("opening_mm") or 0.0) < 1e3 * WIDE_M:
        return t
    q = grip["joints"]
    k = FIRM_RAD / S.GRIP_LEAD_OF["tip"]
    return {n: v if n.endswith("thumb_0_joint") or n not in q else q[n] + max(-FIRM_RAD, min(FIRM_RAD, k * (v - q[n]))) for n, v in t.items()}


def words() -> str:
    return ", but about 13 N on a thing 25 mm wide or wider" if on() else ""
