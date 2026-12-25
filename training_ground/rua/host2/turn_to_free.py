"""HOST2_TURN_TO_FREE=1: a turn that asks for all a cap's thread still needs goes on until the thread lets go, and ends there.

What was wrong.  turn() counts the HAND's degrees and stops at the number that was asked, less a tolerance; the lab counts the turn of hand against container while the hand grips.  The two part by the
degrees a closing hand settles, by the tolerance (up to 3 deg) and by what the container turns along.  So a call for exactly what was missing ended at 447, 449.6 or 89.9 of 450 or 90 deg, the hand
on a cap still on its thread: of 688 such calls of the training and the exams of 12-23 63 took the cap off, 27 ended 0 to 5 deg short.  The policy read "449.7 of 450" as free, lifted, and dragged the
bottle along: 8 of the 34 failed uncaps of run3's rounds 1 to 4.  And a call for more than was missing went on after the thread had let go: it opened the hand to swing back, and the cap lay
loose on the mouth, which nobody had asked for (68 of 223).  A person feels both: the last degrees, and that the cap comes away.
What it does.  Only for a hand that grips a cap ON its thread, turned the way that opens it, about an upright axis, with at least as much asked as is missing (less the turn's own 3 deg):
  - the turn goes on past the asked number while the thread still holds and its count comes on, at most by half of what was asked or 45 deg, whichever is more;
  - it ends in the step in which the thread lets go (at the stroke's end on a body whose stroke cannot be ended), the hand closed on the cap, and the outcome says so (thread_let_go).
A turn that asks for less than is missing, the closing way, a loose cap, a knob: as before.  The thread, its count, what a grip is and the judge are not touched: nothing here writes to them.
Both bodies (regrip.py of each; plain() for a turn without regrip).  0 = as before."""
from __future__ import annotations

import math
import os

ENV = "HOST2_TURN_TO_FREE"
OVER = math.radians(2.0)          # the hand is sent this much past the count's end: with less it stops at the edge again
SHORT = math.radians(3.0)         # asked this much less than is missing still means all of it (the turn's own tolerance, spec REGRIP_TOL_DEG)
MOST, MOST_SHARE = math.radians(45.0), 0.5      # how far past the asked number at most
PLAIN = math.radians(5.0)         # a turn without regrip goes on for no more than this
TAKES_UP = math.radians(30.0)      # so far a turn is not judged by the count: the pads give way first (lab 1, hexane bottle: 12 deg of the hand and 0 counted, three times; the 2nd stroke then took the cap off)
COMES_ON = 0.25                   # past the asked number: the count must rise by this share of what the hand turns, or the container turns along and more of it is no use


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def words() -> str:
    """the fact, for the thread's line"""
    return " A turn that asks for at least all that is missing goes on until the thread lets go and ends there, the hand still closed on the cap." if on() else ""


def install(bs, sems, e):
    """bs.thread_left(cap's scene name) for the open verb: rad until its thread lets go, 0.0 once it is off, None: no screw cap of this scene.  sems: the ScrewCaps"""
    rows = {str(s.cfg.cap): s for s in sems}

    def thread_left(cap):
        s = rows.get(str(cap))
        if s is None or getattr(s, "twist", None) is None:
            return None
        return max(1e-9, float(s.cfg.unscrew_rad) - float(s.twist[e])) if bool(s.on[e]) else 0.0

    bs.thread_left = thread_left


def uninstall(bs):
    getattr(bs, "__dict__", {}).pop("thread_left", None)


class Go:
    """One turn call that is to take the cap off."""

    def __init__(self, read, cap, asked):
        self.read, self.cap, self.asked = read, cap, asked
        self.most = asked + max(MOST, MOST_SHARE * asked)
        self.first = read(cap)
        self.past = None                                     # (hand's rad, rad missing) when the hand had turned what was asked

    def left(self) -> float:
        v = self.read(self.cap)
        return 0.0 if v is None else float(v)

    def gone(self) -> bool:
        return self.left() <= 0.0

    def rest(self, done) -> float:
        """rad the hand still has to turn after `done`; 0: this turn is over"""
        m = self.left()
        if m <= 0.0 or done >= self.most - math.radians(1.0):      # (a fraction of a degree short of the end is the end: an earlier check F10)
            return 0.0
        if done < self.asked - 1e-6:
            return min(max(self.asked - done, m + OVER), self.most - done)
        if done >= TAKES_UP and self.first - m < COMES_ON * done:
            return 0.0
        if self.past is None:
            self.past = (done, m)
        elif done - self.past[0] > math.radians(20.0) and self.past[1] - m < COMES_ON * (done - self.past[0]):
            return 0.0
        return min(m + OVER + min(0.5 * TAKES_UP, max(0.0, done - (self.first - m))), self.most - done)     # with what the closing hand has lost so far

    def said(self) -> dict:
        return {"thread_let_go": True} if self.gone() else {}


def begin(bs, cap, up, asked):
    """cap: what the hand grips; up: the z of the turn's axis times its sign (+1: counter-clockwise from above, the way a cap opens); asked: rad.  -> Go, or None: the turn is made as before"""
    read = getattr(bs, "thread_left", None)
    if not on() or read is None or up < 0.7 or not str(cap or "").endswith("_cap"):
        return None
    m = read(cap)
    return None if m is None or m <= 0.0 or asked < m - SHORT else Go(read, cap, asked)


def plain(bs, a, cap, do) -> dict:
    """a turn without regrip (do(a) makes it and returns the outcome): when it ended as asked and the thread is short of its end by 5 deg at most, one short turn more"""
    n = math.sqrt(sum(float(v) ** 2 for v in a["axis"])) or 1.0
    sign = 1.0 if a["angle_deg"] >= 0 else -1.0
    go = begin(bs, cap, sign * float(a["axis"][2]) / n, math.radians(abs(a["angle_deg"])))
    out = do(a)
    if go is None or go.gone() or out.get("status") != "reached" or go.left() > PLAIN:
        return out if go is None else dict(out, **go.said())
    try:
        o = do(dict(a, angle_deg=sign * math.degrees(go.left() + OVER)))
    except Exception as exc:  # noqa: BLE001 - the H2 Plus refuses by raising: the turn stands as it was made
        if type(exc).__name__ != "Refused":
            raise
        return out
    if o.get("status") == "refused":
        return out
    td = float(out.get("turned_deg") or 0.0) + float(o.get("turned_deg") or 0.0)
    msg = f"turned {td:.1f} deg (commanded {a['angle_deg']:g})" + ("" if o["status"] == "reached" else "; " + str(o.get("message") or ""))
    return dict(o, steps=int(out.get("steps") or 0) + int(o.get("steps") or 0), sim_s=round(float(out.get("sim_s") or 0.0) + float(o.get("sim_s") or 0.0), 4), turned_deg=round(td, 2),
                commanded_deg=a["angle_deg"], message=msg, **go.said())
