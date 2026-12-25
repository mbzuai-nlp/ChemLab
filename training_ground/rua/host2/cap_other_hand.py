"""HOST2_CAP_OTHER_HAND=1: with the vessel in the other hand, a hand that presses on the cap grips the cap.

What was wrong.  A body says what a hand grips by what thumb and finger press on; a hand that presses on a cap and on the glass under it "grips the container" (12-22 picks: a bottle lifted from above by its cap
was taken for the world, and every carry stopped).  That is right for a hand that carries the vessel by itself.  A 2 mL vial's cap is 6 mm tall: the fingertips on it touch the glass below it as well.  With the
vial in the left hand and the right hand at its cap the turn was refused what a person does (lab 1, k 160, by hand): "nothing but this hand carries vial_2ml_3: it was not opened to grip again" while
the state named the left hand as the one that has the vial, and nothing of the 68 deg turned was counted.
What it does.  A hand that presses on the cap harder than on the glass grips the cap, when thumb and one more finger of the OTHER hand press on that vessel.  One hand alone: as before.  The thread, the lab's own
rule of what turns a cap (two parts of the hand on it from opposite sides), its count (the hand's turn less the vessel's) and the judge are not touched.
Only at a very light screw-cap vessel (light_bodies.small: the 2 ml vials); at a heavier one as before.
Over the cap.  Between two grips the hand came back to where the turn BEGAN; the cap stood 3 to 5 mm aside by then (one hand holds the vial, so it gives way), the open hand swung round its own middle
against the cap and closed beside it: 2 mL vial, 0 of 4, thrown out of the other hand in the 2nd to 4th grip.  Now the hand goes over the cap as it stands: right after it opened, and again before it closes; and a
first grip more than 1 mm beside the cap's middle is taken once more, over it.  0 = as before."""
from __future__ import annotations

import math
import os

import numpy as np

from . import light_bodies as LB

ENV = "HOST2_CAP_OTHER_HAND"
LEAD_RAD = 0.04                   # ours: how far past the touch the targets go (a free thing 0.07, a cap on a vessel that stands 0.125): at the mouth of a vessel in the other hand more than about 1 N pushes the vessel over
STEP_RAD, MOST_RAD = 0.005, 0.07      # ours: closing on in a turn until it grips: a quarter of the body's own step (spec.REGRIP_TIGHTEN_RAD), at most what a free small thing gets (spec.GRIP_LEAD_OF nip)
PLACE_M, PLACE_MS, PLACE_TRIES = 0.0005, 0.02, 3      # ours: nearer than this it need not come over; further off it is no error of the arm's; how fast; how often it looks again
BESIDE_MOST_M = 0.005             # ours: a grip further beside the middle than this was meant so (a wide cap at its rim)
OPEN_M = 0.010                    # ours: the tips open to this much more than the grip was wide
OTHER = {"left": "right", "right": "left"}


FOLLOWS_MOST_M, CENTRED_M = 0.012, 0.0010      # ours: further than this the cap did not stand aside, it is lost; nearer the grip's middle than this the first grip is a centred one
CROSS_DEG, LEAST_ARC_DEG = 48.0, 40.0             # ours: the two hands' tips stand at least this much across each other in a stroke; an arc shorter than this is not cut


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def beside(arc, begin) -> float:
    """m: how far beside the cap's middle this grip stands (across the axis)"""
    d, u = begin[3] - begin[2], np.asarray(arc.axis, float) / float(np.linalg.norm(arc.axis))
    return float(np.linalg.norm(d - u * float(d @ u)))


def across(ses, side, arc, lo, hi) -> tuple:
    """The arc, cut to where the line between these two tips stands at least CROSS_DEG across the line between the other hand's.  Two tips hold a round thing firmly along their line and hardly across it:
    with both lines the same way nothing holds the vial across them (measured: +60 deg, 30 deg between the lines: the lean grew from 4 to 15 deg in 3 grips, always in the last 20 deg of the stroke)"""
    u = np.asarray(arc.axis, float) / float(np.linalg.norm(arc.axis))

    def line(s):
        table, opp = ses._faced(s)
        d = ses._pad(s, "thumb", table) - sum(ses._pad(s, f, table) for f in opp) / len(opp)
        d = d - u * float(d @ u)
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-6 else None
    mine, his = line(side), line(OTHER[side])
    if mine is None or his is None:
        return lo, hi
    good = lambda a: abs(float((_rot(u, a) @ mine) @ his)) <= math.cos(math.radians(CROSS_DEG))          # noqa: E731
    if not good(0.0):
        return lo, hi
    step, a, b = math.radians(1.0), 0.0, 0.0
    while a - step >= lo and good(a - step):
        a -= step
    while b + step <= hi and good(b + step):
        b += step
    return (a, b) if b - a >= math.radians(LEAST_ARC_DEG) else (lo, hi)


def over(ses, side, arc, begin, at, now, full, go) -> tuple:
    """The open hand over the cap as it stands now, the arc from here on round it.  begin: (hand, centre of the arc, the cap, the middle between the tips) when the turn began; full: (angles, joints, lo, hi) of the arc as the turn began: solved anew round the cap's place, cut to
    what the arm still reaches there (at the far end of the old arc, 5 mm aside, the arm stood 6 mm too low and the tips closed on the glass); go(steps, table): the arm to the arc's pose at `at`.
    -> (physics steps, angles, joints, lo, hi) or None: the cap is too far aside, or the arm reaches too little there: nothing was changed"""
    u, now = np.asarray(arc.axis, float) / float(np.linalg.norm(arc.axis)), np.asarray(now, float)
    hand = begin[0] - begin[3] + u * float((begin[3] - begin[2]) @ u)              # hand less cap, in the turn's first orientation, when the middle between the tips stands on the cap's axis
    want = now + _rot(arc.axis, at) @ hand
    if float(np.linalg.norm(want - ses.hand_pose(side)[0])) > FOLLOWS_MOST_M:
        return None
    was = arc.p0, arc.c, arc.moved
    arc.p0, arc.c, arc.moved, steps = now + hand, now, True, 0
    table = arc.table(full[0], full[1], at, full[2], full[3])
    if table[3] - table[2] < math.radians(LEAST_ARC_DEG):
        arc.p0, arc.c, arc.moved = was
        return None
    for i in range(PLACE_TRIES):
        off = want - ses.hand_pose(side)[0]
        n = float(np.linalg.norm(off))
        if n <= PLACE_M:
            break
        if i:                                                    # (what the arm still lacks is added; the first time it is simply told the place)
            arc.p0, arc.c = arc.p0 + off, arc.c + off
        steps += go(max(1, math.ceil(n / (PLACE_MS * ses.dt))), table)
    return (steps, *table)


def other_has(ses, side, vessel, least_n) -> bool:
    """thumb and one more finger of the other hand press on the vessel (the body's own rule of a grip)"""
    if not on() or vessel not in ses.obj_names or not LB.small(ses, vessel):
        return False
    ff = ses._finger_on(OTHER[side], vessel)
    return min(ff["thumb"], max(ff["index"], ff["middle"])) >= least_n


def cap_of(ses, side, on_n, least_n):
    """on_n: {thing: N of thumb and finger on it, the smaller}.  The cap this hand grips at the mouth of the vessel that the other hand has: the body's own least grip on the cap, and more than the same hand
    presses on that vessel (12-24 18:47: a grip on the glass that brushes the cap would have opened it by sliding round the glass); else None"""
    if not on():
        return None
    for c, n in on_n.items():
        if c.endswith("_cap") and n >= least_n and n > on_n.get(c[:-4], 0.0) and other_has(ses, side, c[:-4], least_n) and _at_it(ses, c[:-4]):
            return c
    return None


def _at_it(ses, vessel) -> bool:
    """the cap is on the vessel's thread or at its mouth (host2/own_bottle.py; not told: yes).  A cap that lies on the bench is a free thing: picked up as before"""
    f = getattr(ses, "cap_on_thread", None)
    return True if f is None else bool(f(vessel + "_cap"))


def has_it(ses, side, held, least_n) -> bool:
    """what this hand grips is a cap at its vessel's mouth, and the other hand's fingers have that vessel"""
    v = held[:-4] if str(held or "").endswith("_cap") else None
    return v is not None and other_has(ses, side, v, least_n) and _at_it(ses, v)


def tighten(ses, side, thing, S) -> tuple:
    """(steps, rad a step) of the turn's closing on "until it grips" """
    return (int(MOST_RAD / STEP_RAD), STEP_RAD) if thing is not None and has_it(ses, side, thing, S.HOLD_FINGER_N) else (S.REGRIP_TIGHTEN_MAX, S.REGRIP_TIGHTEN_RAD)


def press(ses, side, shape, goal, digits, S) -> bool:
    """The digits (joint names without the hand) have touched the cap: each goes LEAD_RAD further.  False: not this case, nothing was moved"""
    if not on() or shape not in ("nip", "tip") or not has_it(ses, side, ses.gripped(side) or _touched(ses, side), S.HOLD_FINGER_N):
        return False
    at = {}
    for x in digits:
        n = f"{side}_hand_{x}_joint"
        q = float(ses.q[ses.J[n]])
        at[n] = (q, 0.0 if abs(goal[n] - q) <= 1e-3 else math.copysign(1.0, goal[n] - q))
    for n, (q, d) in at.items():
        ses.tgt[ses.J[n]] = float(np.clip(q + d * LEAD_RAD, ses.lo[ses.J[n]], ses.hi[ses.J[n]]))
    return True


def _rot(axis, ang) -> np.ndarray:
    x, y, z = np.asarray(axis, float) / float(np.linalg.norm(axis))
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _touched(ses, side):
    """the cap that thumb or finger of this hand touches while the other hand has its vessel (a touch under the body's own least grip)"""
    for n in ses.obj_names:
        if n.endswith("_cap") and max(ses._finger_on(side, n).values()) > 0.02:
            return n
    return None
