"""HOST2_TURN_LETS_GO=1: between two grips of a turn with nip the fingers let the cap go where it stands and take it again where it stands.

What was wrong.  turn(regrip=True) opens and closes two fingertips along the shape's own curve, whose middle is not where nip has a cap: its digits' targets stand 0.07 to 0.125 rad beyond the place where each
stopped.  Letting go, both digits went to the curve's middle first and took the vessel along, still pressing (step traces, 20 mL vial standing free on the hood pad: 4 N on each side falling to 0 while the vial's
foot went 5 mm along); then the hand swung back round the first grip's axis and closed there: one digit met the cap first and leaned the vial 3 deg, the grip had it aside of the axis, and the next stroke took its
foot round 18 mm; by the 2nd to 4th grip it lay: 0 of 9 by hand with the two nip holds the first message names; in run4 and the exams 38 of 57 lost uncaps of that vial on the pads fell in the turn.
What it does, for a cap held with nip.  (1) Letting go: the digits' targets first come back to where the digits stand (no press left), then both open by the same share of the shape's curve from there, and
close the same way back.  (2) The open hand waits until the vessel has stopped rocking (at most 1.5 s) and swings back round the cap as it stands now, the hand to it as in the first grip; a cap more than
MOST_M away was knocked over: as before.
Not for tip: its targets stand 0.04 rad beyond (2 mm), its own curve brings the digits opposite each other again at every closing: by hand, at its named height, 7 of 8 without this rule, 2 of 6 with it.  Power, pinch, valves, a turn
about another line than the cap's, a cap that is screwed on with HOST2_TURN_FOLLOWS (that rule has its own middle): as before.  The thread, its count and the judge are not touched.  0 = as before.
HOST2_NIP_CAP_LIGHT=1 (default 0): nip presses the cap of a vessel that stands free as hard as it presses any free thing (spec.GRIP_LEAD_OF: 0.07 rad past the touch, 3 N), not 0.125 rad (5 N): the pads never
meet a round cap quite level and opposite, and at 5 N what is left over swung a 20 mL vial's foot out from under it in the stroke (traces: 5 mm in 0.1 s).  Only what stands free: a vessel in a rack or a pocket
keeps 0.125 (what holds the vessel keeps the cap between the tips); which stand free: host2/free_thing.py, so only together with HOST2_THING_FELT.
HOST2_NIP_CAP_LIGHT=2: in an uncap pinch and power press such a cap with 0.07 rad too.  waste_aq_icpe, 42 mm cap, a light bottle on the bench: at 0.125 index and middle press 15 to 30 N each against the
thumb's 6 to 12; the thumb slips off, the fingers drive the bottle up to 33 mm along and the next grip closes beside the cap.
HOST2_TURN_LETS_GO=2: nip as with 1, and tip lets go the same way; with tip the open hand goes RISE_M straight up before it swings back and comes down again round the cap at the far end.  Why tip needs it (near.py, the body's
own digits against a 20.5 mm cap): opened by the 16 mm of REGRIP_OPEN_M nip's finger end stands 7 mm over the cap's middle, a cap that rocks upright passes under it; tip's digits only go apart, they hang
beside the cap at its own height, 9 mm off on each side, and a vial let go at a lean of 7 deg comes over by just that.  Opening wider gains 7 mm at the most (tip ends at 50 mm).
HOST2_TURN_LETS_GO=3: 2, and while it turns in tip the hand keeps the cap where it stood before it was taken (Upright: the hand gives way by what the cap has gone aside).  Without it the cap creeps 2 to 4 mm
sideways through the fingertips, the hand itself stays within 1 mm of the axis (step traces: tip 104 deg a stroke, median 3.3 mm gone, 16 of 57 strokes end with the vial leaning 4 deg or more; nip 48 deg, 1.4 mm, 44 of 267).  Of slim vessels that leaned 4 deg or more
when the thread let go 6 of 7 fell in the next two moves, of those under 4 deg 0 of 101 (run4, run5, the exams, the rehearsals of 12-24).
HOST2_TURN_LETS_GO=4: 3, and a stroke in tip ends as soon as the vessel leans LEAN_DEG: the hand opens, the vessel stands up again, and it is taken anew.  What 3 does not meet: held steep (pitch 25) or low
(under 5 mm over the cap's middle) the cap stays where it was and the foot slides out below, 5 to 12 deg in one stroke of 70, on the line between thumb and index as on a hinge.
By hand, lab 1, the vial on the hood pad, both together: see the switch's row.  G1-D only (regrip.py, session.py)."""
from __future__ import annotations

import math
import os

import numpy as np

ENV, ENV_LIGHT = "HOST2_TURN_LETS_GO", "HOST2_NIP_CAP_LIGHT"
MOST_M = 0.015                    # ours, as grip_again.py: a cap that stands this far from where the hand let it go was knocked over
RISES = ("tip",)                  # the shapes values 2 and 3 change; nip stays as with 1 (24 Dec: raised and following it lost a 15 mL tube in its holder 2 of 2, as with 1 the same calls had the cap off)
NEAR_M = 0.0005                   # ours: nearer than this the hand need not come over
KEEP, LEAST_RAD = 0.6, 0.52       # ours: (turn_follows' round_cap keeps an arc of 3/4 or more); 30 deg: two strokes of regrip.py's least
STILL_M, LOOK_S, WAIT_S = 0.0003, 0.1, 1.5


RISE_M, RISE_MS = 0.018, 0.10     # ours (value 2): tip's lowest end hangs 7 to 11 mm under the cap's middle, the cap's top is 5 mm over it, 2 mm to spare
ASIDE_MOST_M, GIVE, GIVE_MS = 0.012, 0.06, 0.05      # ours (value 3): the most the hand gives way; the share of what is left given in a physics step; no faster than this
LEANS = "leans"                   # (value 4) why a stroke ended
LEAN_DEG = 4.0                    # (value 4) 24 Dec, 208 times the fingers opened on a free 20 mL vial in the middle of a turn: under 6 deg 0 of 191 fell, from 6 deg on 8 of 17 (traces)
LEAN_MOST_DEG = 6.0               # (value 4) at once, however short the stroke (by hand: 3.6 to 8.2 deg in the first 16 deg of one)
NARROW_M = 0.022                  # (value 4) how far tip stands open on a cap, run6, 24 Dec: 20 mL vial 18.1 to 20.1 mm (19 grips), 15 mL tube 17.4 to 20.0 (43), 50 mL tube 22.4 to 34.2 (76; 8 under 28)
LEAN_GRIPS = 3                    # ours (value 4): so many grips in a row that turn it by nothing because it leans at once: this hold does not do
LEAN_STROKE_DEG = 15.0            # as spec.REGRIP_MIN_STROKE_DEG: a grip that turns less is not worth opening the hand for
TAKEN_M = 0.006                   # ours (value 3): closing fingers take a cap 2 to 4 mm aside (step traces); a centre the caller gives that lies further from the cap is not where it stood


def value() -> str:
    return os.environ.get(ENV, "0")


def shapes() -> tuple:
    """The shapes whose digits let a cap go gently"""
    return {"1": ("nip",), "2": ("nip", "tip"), "3": ("nip", "tip"), "4": ("nip", "tip")}.get(value(), ())


def on(shape, held) -> bool:
    return shape in shapes() and str(held or "").endswith("_cap")


def goes_on(shape, held, up) -> bool:
    """12-24 (the turn shared with an earlier check): does this turn (its sense about the upward line: up) put a cap on while value 4 holds it in tip?  Value 4 is for a cap that comes off: rising, giving way
    and the end at a lean are then left out, whatever leads the closing turn."""
    return value() == "4" and shape in RISES and str(held or "").endswith("_cap") and up < 0.0


def falls(ses, side, shape, held) -> bool:
    """12-24 22:10: does value 4 hold this turn in tip?  Only what it was made and played for: a slim vessel that stands free, or that the other hand holds.  In run6 it was asked of all: a 50 mL tube on the balance's pan
    leans 4 to 7 deg in the grip and never fell, 107 of its 290 strokes ended early, 20 of 42 turns gave up (4 of 21 before), 6 of 12 done against 17 of 18; an NMR tube leans 7 deg in its hole of the rack, where it
    cannot fall: 13 turns of 0 deg.  Those go as with value 1.  True for every other value and shape."""
    if value() != "4" or shape not in RISES:
        return True
    v = str(held)[:-4]
    has = getattr(ses, "gripped", lambda h: None)
    return (getattr(ses, "felt", v) == v or v in (has("left"), has("right"))) and float(ses.opening(side)) <= NARROW_M


def rises(shape) -> bool:
    return value() in ("2", "3", "4") and shape in RISES


def leans(up_now, up0, gone):
    """Value 4: -> how far the vessel leans (deg) if it is let go now, else None.  Does the vessel under the cap in the hand lean so far that it is let go now?  up_now(): its axis; up0: its axis before the hand closed (a tube leans up to 9 deg in its hole all the time); gone: what this stroke has turned it by (rad).  A cap on its
    thread leans with its vessel.  A stroke is worth LEAN_STROKE_DEG at the least, or a hold that leans it at the closing would turn nothing"""
    if value() != "4":
        return None
    a = np.asarray(up0, float) / float(np.linalg.norm(up0))
    d = math.degrees(math.acos(min(1.0, abs(float(np.asarray(up_now(), float) @ a)))))
    return d if d >= (LEAN_DEG if abs(gone) >= math.radians(LEAN_STROKE_DEG) else LEAN_MOST_DEG) else None


def _span(v) -> str:
    a, b = round(min(v)), round(max(v))
    return f"{a}" if a == b else f"{a} to {b}"


def lean_words(held, ends) -> str:
    """What the turn says of strokes that ended this way; ends: (degrees turned, degrees leaned) of each"""
    if not ends:
        return ""
    v = str(held)[:-4] if str(held).endswith("_cap") else str(held)
    return (f"; {len(ends)} of its strokes ended early, after {_span([t for t, _l in ends])} deg, because {v} leaned {_span([l for _t, l in ends])} deg in the grip from where it stood")


def stood(up_now, axis):
    """Value 4, at the call's begin, the cap in the grip already: the axis the vessel stood along: the turn's, or, when it leans more than closing fingers lean one, its own (a tube in its hole).  Else None"""
    if value() != "4":
        return None
    u, a = np.asarray(up_now(), float), np.asarray(axis, float) / float(np.linalg.norm(axis))
    return u if math.degrees(math.acos(min(1.0, abs(float(u @ a))))) >= LEAN_DEG else a


def upright(arc, held_at, dt, shape):
    """Value 3, at the call's begin: the cap stood at the centre the caller gives (the first message's place of it), else where the hand has it now.  Other values: None"""
    if value() not in ("3", "4") or shape not in RISES:
        return None
    u = Upright(arc.axis, held_at, dt)
    d = np.asarray(arc.c, float) - u.stand
    d = d - u.axis * float(d @ u.axis)
    if float(np.linalg.norm(d)) <= TAKEN_M:
        u.stand = u.stand + d
    return u


class Upright:
    """Value 3: how far the hand gives way, level, so that the cap in it stays where it stood.  stand: the cap's middle when nothing touched it; axis: the turn's"""

    def __init__(self, axis, stand, dt, up0=None):
        self.up0 = up0                                           # (value 4) the vessel's own axis as it stood before the hand closed
        self.axis, self.stand, self.most = np.asarray(axis, float) / float(np.linalg.norm(axis)), np.asarray(stand, float).copy(), GIVE_MS * dt
        self.off = np.zeros(3)

    def tick(self, cap):
        """-> what the arc is shifted by now (m)"""
        d = self.stand - np.asarray(cap, float)
        d = d - self.axis * float(d @ self.axis)
        n = float(np.linalg.norm(d))
        if n <= MOST_M:                                          # further: knocked over, nothing the hand could hold upright
            step = GIVE * d
            step *= min(1.0, self.most / max(1e-12, float(np.linalg.norm(step))))
            off = self.off + step
            self.off = off * min(1.0, ASIDE_MOST_M / max(1e-12, float(np.linalg.norm(off))))
        return self.off


def press(ses, held, light, full) -> float:
    """How far past the touch the tips' targets go on a cap: light when the body's own free thing (ses.felt) is what it sits on"""
    n = getattr(ses, "felt", None)
    return light if os.environ.get(ENV_LIGHT, "0") in ("1", "2") and n and held == f"{n}_cap" else full


def press_wide(ses, held, light, full) -> float:
    """HOST2_NIP_CAP_LIGHT=2: pinch and power on the cap of a thing that stands free, too, in an uncap only (free_thing.tell: felt_uncap).  A bottle lifted by its cap and a cap screwed on: full, not tried"""
    return press(ses, held, light, full) if os.environ.get(ENV_LIGHT, "0") == "2" and getattr(ses, "felt_uncap", False) else full


def opened(now: dict, at: dict, wide: dict, limits) -> dict:
    """The open fingers' places: each joint from where it stands by as much as the shape's curve goes between the two widths.  now: joint -> where it stands; at, wide: the curve there and wider;
    limits(joint) -> (lowest, highest).  Pure."""
    return {n: float(np.clip(q + (wide[n] - at[n] if n in wide else 0.0), *limits(n))) for n, q in now.items()}


def stands(ses, where) -> int:
    """The open hand waits until what it let go has stopped rocking (its cap goes less than STILL_M in LOOK_S), WAIT_S at most.  -> physics steps"""
    k, n, a = max(1, int(round(LOOK_S / ses.dt))), 0, np.asarray(where(), float).copy()
    while n * ses.dt < WAIT_S:
        ses._step(k)
        n += k
        b = np.asarray(where(), float).copy()
        if float(np.linalg.norm(b - a)) < STILL_M:
            break
        a = b
    return n


class Middle:
    """How the first grip had the cap: the hand's place at 0 deg of the arc from the cap's middle.  over(..) -> the arc laid so that the open hand comes to the cap, as it stands now, the same way"""

    def __init__(self, arc, cap):
        self.cap, self.axis = np.asarray(cap, float).copy(), np.asarray(arc.axis, float) / float(np.linalg.norm(arc.axis))
        self.hand = np.asarray(arc.p0, float) - self.cap

    def over(self, arc, A, Q, at, lo, hi, now, x0, jump) -> tuple:
        """-> (angles, joints, lo, hi, how far the hand goes over: 0.0 = the arc as it was).  The arc's ends lie where the arm's joints end: the same arc some mm beside may end sooner, so every place is
        solved anew and the arc ends at the last one that is reached (left out in the first trial of 12-24: the hand stood 2 to 6 mm off at the far end and dragged the cap that far in the next stroke).
        Less than KEEP or 30 deg of the arc left, or the cap further than MOST_M from where it stood before: as it was."""
        d = np.asarray(now, float) - self.cap
        d = d - self.axis * float(d @ self.axis)
        c, p0 = self.cap + d, self.cap + d + self.hand
        n = float(np.linalg.norm(p0 - np.asarray(arc.p0, float)))
        if float(np.linalg.norm(d)) > MOST_M or n < NEAR_M and float(np.linalg.norm(c - np.asarray(arc.c, float))) < NEAR_M:
            return A, Q, lo, hi, 0.0
        was = (arc.p0, arc.c, arc.moved)
        arc.p0, arc.c, arc.moved = p0, c, True
        o = np.argsort(A)
        As, Qs = np.asarray(A)[o], np.asarray(Q)[o]
        x0, ok = arc.solve(np.asarray(x0, float).copy(), float(at), pull=False)
        got = {float(at): x0} if ok else {}
        for way in ((1, -1) if ok else ()):
            x = x0
            for i in (range(len(As)) if way > 0 else range(len(As) - 1, -1, -1)):
                if way * (As[i] - at) <= 1e-6 or not lo - 1e-6 <= As[i] <= hi + 1e-6:
                    continue
                y, fine = arc.solve(x + np.clip(Qs[i] - x, -jump, jump), float(As[i]), pull=False)
                if not fine or float(np.max(np.abs(y - x))) > jump:
                    break
                got[float(As[i])] = x = y
        a = sorted(got)
        if not a or a[-1] - a[0] < max(KEEP * (hi - lo), min(hi - lo, LEAST_RAD)) - 1e-6:
            arc.p0, arc.c, arc.moved = was
            return A, Q, lo, hi, 0.0
        self.cap = c
        return np.array(a), np.array([got[k] for k in a]), max(lo, a[0]), min(hi, a[-1]), n
