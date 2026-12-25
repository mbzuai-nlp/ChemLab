"""HOST2_SCREW_UPRIGHT=1: a hand that screws a cap onto a vessel that stands free keeps the vessel standing.  Default 0.

What was wrong.  turn(regrip=True) that closes a cap (turn_follows.py goes down with it) feels nothing of the vessel under the cap.  (1) The closing.  An opening hand stops when the step's own thing leans 5 deg
(thing_felt.py), a closing one does not; and where the first closing got no grip the fingers press on up to eight times, 2 mm at the pads each, every one of them measured anew from where the last had left
the vessel: 0.4, 5, 8, 10 deg (step trace, 100 mL bottle).  In run6 18 of 391 recaps had their bottle pushed over inside such a turn, 14 of run5's 457, none of them was closed.  (2) The stroke.  The cap creeps
aside in the fingers, the vessel's foot stays or slides: 1 mm and 1 deg in the first strokes, 7 to 16 mm and 9 deg by the ninth; let go it leans on the open hand,
or the digit that still presses when the other is off flings it over: 5 deg at the end of the stroke, 10 deg 25 ms after the fingers began to open, then down (trace, thumb and middle finger, 16 N each).
What it does, only while a stroke of turn(regrip=True) screws a loose cap on (turn_follows' own conditions) and the vessel is the thing thing_felt.py feels for, or in the other hand (then nothing is felt while it closes):
  closing: one look for the whole closing, from where the vessel stood under the open hand: once it leans TILT (thing_felt's 5 deg) before the hand has the cap, the fingers go back open and it stands up; the hand
           comes over the cap where it stands now and closes once more; pushed again, the call ends with the hand open, and says so.
  stroke:  the hand gives way sideways so that the cap stays where it stood before the fingers closed (the Upright, lets_go.py value 3), and a stroke ends as soon as the vessel leans LEAN_DEG (value 4's
           limits): it is let go, stands up again, and is taken anew.
  back:    the open hand comes back over the cap where it stands now (Middle).
  opening: the digits' targets first come back to where the digits stand (no press left), then they open at a third of their rate, and the hand waits until the vessel stands still.
The thread, its count, the lab's rules and the judge are not touched.  G1-D only (regrip.py, session.py)."""
from __future__ import annotations

import math
import os

import numpy as np

from rua.host2 import cap_other_hand as OTH, grip_again as GA, lets_go as LG, light_bodies as LB

ENV = "HOST2_SCREW_UPRIGHT"
SLOW = 1.0 / 3.0                 # as thing_felt.FINGER_SLOW: the fingers that let go of a vessel that leans on them
NEAR_M, FAR_M, UP_M = 0.003, 0.045, 0.015            # ours: as far as this the cap may stand beside the open hand's middle; so far the hand comes after it, while the cap is at its height (the vessel stands)
BACK_M = 0.002                   # ours: so far may the asked shift be ahead of the hand (both ways together below spec.MOVE_POS_TOL_M, so that a stroke can arrive)
ASKEW_DEG = 20.0                 # step traces of 177 strokes (100 mL bottle, 20 mL vial, waste_aq_icpe): 11 in which the cap got more than 20 deg askew on its mouth: none turned the thread on, two turned it back,
#                                  the vessel was pushed 10 mm in each; the 166 others: 15 deg gained, 1 mm.  Let go it lies flat again
PARTS = {"1": ("closing", "stroke"), "2": ("closing",), "3": ("stroke",), "4": ("closing", "stroke", "askew"), "5": ("closing", "stroke", "askew")}      # 2 and 3: each half alone; 4: 1 and the end of a stroke at ASKEW_DEG, FAR_M: for the plays only
#                                  5: 4, but only for a vessel that the other hand holds: a bottle that stands free closes with the parts off (4 of 4 by hand) and not with them (0 of 8)
# (4, by hand 12-24 22:15, waste_aq_icpe, the hand 5 deg askew: 0 of 2, 20 and 22 grips in 190 s; not better than 1)


#                                  5,KIND,KIND: 5, and for these kinds of vessel (the lab's names, labware.NAME) also when they stand free: a light, slim 20 mL vial goes over in the stroke
#                                  (Parr 175, free on the pad, one start, the same moves: with 1 and 4 closed, 3 of 3; with 0 and 5 the vial fell over, 0 of 3), a bottle does not


def value() -> str:
    return os.environ.get(ENV, "0").split(",")[0].strip()


def named(kind) -> bool:
    """kind: labware.NAME or NAME, as the lab's table has it"""
    return bool(kind) and str(kind).split(".")[-1] in [v.strip() for v in os.environ.get(ENV, "0").split(",")[1:]]


def tell(sess) -> None:
    """free_thing.tell, before the body moves: the body knows whether the thing of this call is of a kind named here"""
    try:
        sess.bs.felt_kept = named(sess.inner.scene.assets[sess.bs.felt])
    except Exception:  # noqa: BLE001 - not in the lab's table: as without a name
        sess.bs.felt_kept = False


def part(p) -> bool:
    return p in PARTS.get(value(), ())


def vessel(held) -> str:
    return str(held)[:-4]


def free(ses, held) -> bool:
    """the cap's own vessel is the thing the step works on and stands free (host2/free_thing.py), or the other hand holds it: it creeps in that grip as it does on its foot (an earlier check, by hand: 5 deg in one
    stroke, then over)"""
    if not str(held or "").endswith("_cap"):
        return False
    if OTH.on() and LB.small(ses, held):      # 12-25: a 2 mL vial in the other hand has a rule of its own (cap_other_hand.py: that hand keeps it, this one does not give way); never both at once
        return False
    has = getattr(ses, "gripped", lambda h: None)
    alone = getattr(ses, "felt", None) == vessel(held) and (value() != "5" or getattr(ses, "felt_kept", False))
    return alone or vessel(held) in (has("left"), has("right"))


def mine(ses, held, down) -> bool:
    """down: turn_follows' Down, there only while a loose cap is screwed on"""
    return down is not None and value() in PARTS and free(ses, held)


def _deg(a, b) -> float:
    return math.degrees(math.acos(min(1.0, abs(float(np.asarray(a, float) @ np.asarray(b, float))))))


class Keep(LG.Upright):
    """The hand gives way so that the cap stays over the vessel's foot.  up0: the vessel's axis as it stood; up_now(): its axis"""

    skew = False                                                     # why leans() ended the stroke: the cap askew, not the vessel

    def __init__(self, axis, stand, dt, up0, up_now, cap_up=None):
        super().__init__(axis, stand, dt, np.asarray(up0, float) / float(np.linalg.norm(up0)))
        self.up_now, self.cap_up = up_now, cap_up

    def as_far_as(self, arc, down, p, ang):
        """12-25: the shift aside and the way down stay within BACK_M of what the hand, now at p at the arc's angle ang, has really given.  Without it both went on to their ends (12 and 10 mm) where a nearly straight
        arm could not follow, and the stroke ended "no progress: the hand stays 5 to 15 mm from the goal" (16 of 16 turns, 100 mL bottle 0.54 m before the robot and the 1 L acid bottle; 0 of 16 with this half off)."""
        gave = np.asarray(p, float) - np.asarray(arc.pose(ang)[0], float) + self.off + np.array([0.0, 0.0, arc.dz])
        d = self.off - (gave - self.axis * float(gave @ self.axis))
        d = d - self.axis * float(d @ self.axis)
        n = float(np.linalg.norm(d))
        if n > BACK_M:
            self.off = self.off - d * (1.0 - BACK_M / n)
        if down is not None and down.dz < float(gave[2]) - BACK_M:
            down.dz = min(down.base, float(gave[2]) - BACK_M)
            arc.dz = down.dz
        return self.off

    def leans(self, gone):
        """-> deg, when the stroke is to end here (gone: rad this stroke has turned), else None"""
        up = np.asarray(self.up_now(), float)
        d = _deg(up, self.up0)
        if d >= (LG.LEAN_DEG if abs(gone) >= math.radians(LG.LEAN_STROKE_DEG) else LG.LEAN_MOST_DEG):
            return d
        a = 0.0 if self.cap_up is None else _deg(self.cap_up(), up)
        self.skew = a >= ASKEW_DEG
        return a if self.skew else None


class Middle(LG.Middle):
    """The open hand comes back over the cap where it stands now.  Without it the hand swings back to the old place and its closing fingers push the vessel on, stroke after stroke (step trace, 20 mL vial, from
    the fourth grip on: 1, 2, 3, 5 mm; lean at the closing 0.3, 0.6, 4, 7 deg).  Unlike an earlier check's it follows only from NEAR_M on (less is within what the fingers take up), half the way where the arm has no
    room for all of it, and each arc is solved from the whole one, not from what the last solving left of it: each solving ends where the arm does, and after nine strokes 16 deg were left (100 mL bottle)."""

    def __init__(self, arc, cap, whole):
        """whole: (angles, joints, lo, hi) of the arc as the call began"""
        super().__init__(arc, cap)
        self.all, self.ends, self.gave = whole[:2], tuple(whole[2:]), tuple(whole[2:])

    def _walls(self, lo, hi) -> None:
        """what the loop itself took off the arc's ends since the last solving is what the hand met there: that stays off"""
        self.ends = (max(self.ends[0], lo) if lo > self.gave[0] + 1e-6 else self.ends[0], min(self.ends[1], hi) if hi < self.gave[1] - 1e-6 else self.ends[1])

    def round(self, arc, A, Q, at, lo, hi, c) -> tuple:
        """turn_follows' round_cap: the arc round the cap as it lies in the grip"""
        self._walls(lo, hi)
        r = arc.round_cap(A, Q, at, lo, hi, c)
        self.gave = r[2:4]
        return r

    def march(self, arc, at, x0, jump) -> dict:
        """{angle: joints} of the whole arc, as far as the arm goes from `at` both ways"""
        o = np.argsort(self.all[0])
        As, Qs = np.asarray(self.all[0])[o], np.asarray(self.all[1])[o]
        x0, ok = arc.solve(np.asarray(x0, float).copy(), float(at), pull=False)
        got = {float(at): x0} if ok else {}
        for way in ((1, -1) if ok else ()):
            x = x0
            for i in (range(len(As)) if way > 0 else range(len(As) - 1, -1, -1)):
                if way * (As[i] - at) <= 1e-6 or not self.ends[0] - 1e-6 <= As[i] <= self.ends[1] + 1e-6:
                    continue
                y, ok = arc.solve(x + np.clip(Qs[i] - x, -jump, jump), float(As[i]), pull=False)
                if not ok or float(np.max(np.abs(y - x))) > jump:
                    break
                got[float(As[i])] = x = y
        return got

    def over(self, arc, A, Q, at, lo, hi, now, x0, jump) -> tuple:
        """-> (angles, joints, lo, hi, how far the hand comes over)"""
        self._walls(lo, hi)
        d = np.asarray(now, float) - self.cap
        c = self.cap + d - self.axis * float(d @ self.axis)
        was = np.asarray(arc.p0, float).copy(), np.asarray(arc.c, float).copy(), arc.moved
        n = float(np.linalg.norm(c + self.hand - was[0]))
        for f in ((1.0, 0.5, 0.0) if NEAR_M < n <= (FAR_M if part("askew") else LG.MOST_M) and (abs(float(d @ self.axis)) < UP_M or not part("askew")) else (0.0,)):
            arc.p0, arc.c, arc.moved = was[0] + f * (c + self.hand - was[0]), was[1] + f * (c - was[1]), was[2] or f > 0.0
            got = self.march(arc, at, x0, jump)
            a = sorted(got)
            if a and a[-1] - a[0] >= (LG.KEEP * (self.ends[1] - self.ends[0]) if f else hi - lo) - 1e-6:
                self.gave = (max(self.ends[0], a[0]), min(self.ends[1], a[-1]))
                return np.array(a), np.array([got[k] for k in a]), *self.gave, f * n
        arc.p0, arc.c, arc.moved = was
        return A, Q, lo, hi, 0.0


def keep(ses, arc, held, up_of, stand=None):
    """At the call's begin (stand None: the cap is in the grip, its vessel stands upright or nearly so) and before every closing.  None: not this rule's"""
    if not part("stroke") or stand is None and not free(ses, held):      # asked once, at the call's begin (regrip.py's `mine`): the other hand's fingers may read 0 N for one step, that ends nothing
        return None
    v = vessel(held)
    u = np.asarray(up_of(ses, v), float)
    if stand is None:                                                # in the grip: where the mouth is over the foot when it stands along the turn's axis
        a = np.asarray(arc.axis, float) / float(np.linalg.norm(arc.axis))
        a = a if float(a @ u) >= 0.0 else -a
        lean = math.degrees(math.acos(min(1.0, abs(float(u @ a)))))
        stand, u = np.asarray(ses.turn_centre(arc.side, held), float), (a if lean < LG.LEAN_DEG else u)
    return Keep(arc.axis, stand, ses.dt, u, lambda: up_of(ses, v), (lambda: up_of(ses, held)) if part("askew") else None)


class Feel:
    """one closing, all its fingers' motions: session._run_fingers looks at ses.close_felt"""

    def __init__(self, ses, held, down, TF, side):
        self.ses, self.pushed = ses, None
        self.m = TF.start(ses) if part("closing") and mine(ses, held, down) else None
        if self.m is not None and self.m.get("near") is not None:        # HOST2_NEAR_FELT beside it, what a closing hand looks at, not what a moving one does
            self.m = dict(self.m, near=(TF.start(ses, side) or {}).get("near"))

    def __enter__(self):
        self.ses.close_felt = self.m
        return self

    def __exit__(self, *_a):
        self.ses.close_felt = None

    def saw(self, o) -> bool:
        """o: a finger motion's outcome.  True: it ended because the vessel went over"""
        if self.m is not None and o.get("contact_with") == self.m["n"] and o.get("felt"):
            self.pushed = o
        return self.pushed is not None


def skew_words(held, ends) -> str:
    """What the turn says of strokes that ended with the cap askew; ends: (degrees turned, degrees askew) of each"""
    if not ends:
        return ""
    return f"; {len(ends)} of its strokes ended early, after {LG._span([t for t, _a in ends])} deg, because {held} stood {LG._span([a for _t, a in ends])} deg askew on {vessel(held)}"


def words(side, held, o) -> str:
    f = o.get("felt") or {}
    return (f"closing again the {side} hand (on: {o.get('contact_on')}) pushed {vessel(held)} over by {f.get('deg', 0):.0f} deg before it had the cap: the fingers went back open")
