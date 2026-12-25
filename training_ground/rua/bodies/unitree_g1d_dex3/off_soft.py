"""HOST2_OFF_SOFT=1 (default 0): a hand that opens off a slim vessel it holds upright on its place takes its press off first, then opens slowly.

What was wrong.  hand(.., value) that opens off a vessel in its grip runs all fingers at their full rate from the place where they press.  The digit that presses harder is off last and pushes the glass over the
other's empty place.  Ester 44, a 20 mL vial on the bare pad, its cap screwed on, the other hand on its wall (tip, 11 to 13 N): opened in one call the vial went over or leaned 24 deg on the hand in 3 of 4
different plays; opened by hand in seven small steps (-0.5, -0.3, -0.15, 0, 0.1, 0.4, 1.0) it stood as it had, 0 mm (1 of 1, judge OK 03:39:12); in ONE call with this rule on: the same, 0 mm (1 of 1).  thing_felt.py's slow fingers do not help there: it feels the thing
only while no hand has it, so the hand that has it opens at the full rate.
What it does, only when hand() opens a hand that grips a vessel with a screw cap, at most SLIM_M wide, that stands within LEAN_DEG of upright: the fingers' targets come to where the digits stand
(no press left), then APART_M apart along the shape's own curve at a third of the rate, then the hand waits until the vessel stands still (lets_go.stands: 0.5 s at most); then the opening asked for, at that slow rate too.
A vessel that leans 10 deg in the grip goes over with it too (0 of 1): it is set upright first, the text names that pose.
Not touched: a hand that closes, a hand with a cap, a wider or a lying vessel, the other things a hand lets go, turn()'s own strokes (screw_upright.py), the judge, the lab's rules."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.host2 import lets_go as LG

from . import spec as S

ENV = "HOST2_OFF_SOFT"
SLIM_M, LEAN_DEG, APART_M, SLOW = 0.035, 20.0, 0.005, 1.0 / 3.0


def on() -> bool:
    return os.environ.get(ENV, "0").strip() == "1"


def vessel(ses, side) -> str | None:
    """The slim upright vessel with a screw cap this hand grips; else None.  (Not asked of ses.felt: a thing in a hand as the call begins is not felt, free_thing.py.)"""
    v = str(ses.gripped(side) or "")
    if not v or v.endswith("_cap") or v + "_cap" not in ses.obj_names or ses.opening(side) > SLIM_M:
        return None
    from . import thing_felt as TF
    _p, up = TF._pose(ses, ses.obj_names.index(v))
    return v if math.degrees(math.acos(max(-1.0, min(1.0, abs(float(up[2])))))) <= LEAN_DEG else None


def first(ses, side, shape, want_m) -> int:
    """Before hand() opens to want_m: the press off, a few mm apart, slowly, then a wait until the vessel stands.  -> physics steps (0: nothing of this rule).  The opening asked for is hand()'s own, at rate(..):
    one opening, and its answer is the call's answer also when the vessel stops it"""
    if not on() or want_m is None or want_m <= ses.opening(side) + APART_M:
        return 0
    v = vessel(ses, side)
    if v is None:
        return 0
    from . import thing_felt as TF
    k, js = ses.obj_names.index(v), [f"{side}_hand_{n}_joint" for n in S.FINGER_ORDER]
    top = lambda: (lambda p, up: np.asarray(p, float) + 0.08 * np.asarray(up, float))(*TF._pose(ses, k))          # noqa: E731
    now, w = {n: float(ses.q[ses.J[n]]) for n in js}, ses.opening(side)
    steps = ses._run_fingers("hand", side, now, shape=shape)["steps"]
    a, b = (S.shape_joint_q(side, shape, S.aperture_to_t(shape, x)) for x in (w, w + APART_M))
    apart = LG.opened(now, a, b, lambda n: (float(ses.lo[ses.J[n]]), float(ses.hi[ses.J[n]])))
    steps += ses._run_fingers("hand", side, apart, shape=shape, rate=SLOW * S.FINGER_RATE_RADS)["steps"]
    return steps + LG.stands(ses, top)


def rate(soft):
    """The rate of hand()'s own opening after first(): slow when first() did something, else None (as ever)"""
    return SLOW * S.FINGER_RATE_RADS if soft else None
