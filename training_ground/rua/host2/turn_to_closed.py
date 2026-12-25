"""(cause and proposal: an earlier check): HOST2_TURN_TO_CLOSED=1: a turn that closes a cap on the vessel in the other hand ends where its thread is closed.

What was wrong.  A turn stops at the number that was asked.  A cap comes to its stop before that whenever more is asked than is missing, and the hand goes on round a cap that turns no further.  On a bottle that
stands on the bench the fingers slide round it.  A 2 mL vial between two fingertips of the other hand is not held against that: lab 1, ester step 117, by hand, 02:21: the cap stood at 341 of 360 deg, 128 deg
were asked, the thread closed after 19 and the hand went on for 109; the glass was pulled 17 mm down through the left hand's tips and leaned 45 deg.  A person feels the stop and ends there.
What it does.  Only for a hand that grips a loose cap at the mouth of the vessel that the other hand has (host2/cap_other_hand.py, so only together with HOST2_CAP_OTHER_HAND and only at a very light vessel, the 2 ml vials), turned the way that closes it, about
an upright axis: the turn ends in the step in which the thread's count is full, the hand closed on the cap, and the outcome says so (thread_closed).  A turn that asks for less than is missing ends where it was asked.
The mirror of HOST2_TURN_TO_FREE, without its going on past the asked number.  A vessel that stands on something, opening, a cap in the air, a knob: as before.  The thread, its count, what a grip is and
the judge are only read.  G1-D only.  0 = as before."""
from __future__ import annotations

import os

from . import cap_other_hand as OTH, light_bodies as LB

ENV = "HOST2_TURN_TO_CLOSED"
END = ("thread_closed", "the cap's thread is closed")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def words(vessel) -> str:
    """the fact, for the thread's line of a vessel it holds for"""
    return " With the container in the other hand a turn that closes the cap ends where the thread is closed, the hand still closed on the cap." if on() and OTH.on() and LB.known(vessel) else ""


def install(bs, sems, e):
    """bs.thread_open(cap's scene name) for the open verb: rad until its thread is closed, 0.0: closed, None: no screw cap of this scene.  sems: the ScrewCaps"""
    rows = {str(s.cfg.cap): s for s in sems}

    def thread_open(cap):
        s = rows.get(str(cap))
        if s is None or getattr(s, "twist", None) is None:
            return None
        return 0.0 if bool(s.on[e]) else max(0.0, float(s.cfg.screw_rad) + min(0.0, float(s.twist[e])))

    bs.thread_open = thread_open


def uninstall(bs):
    getattr(bs, "__dict__", {}).pop("thread_open", None)


class Go:
    """One turn call that screws a cap on, the vessel in the other hand."""
    END = END

    def __init__(self, read, cap):
        self.read, self.cap = read, cap

    def gone(self) -> bool:
        """is the thread closed?  (the name _stretch asks by)"""
        v = self.read(self.cap)
        return v is not None and v <= 0.0

    def said(self) -> dict:
        return {"thread_closed": True} if self.gone() else {}


def begin(ses, side, cap, up, least_n):
    """cap: what the hand grips; up: the z of the turn's axis times its sign (-1: clockwise from above, the way a cap closes).  -> Go, or None: the turn is made as before"""
    read = getattr(ses, "thread_open", None)
    if not on() or read is None or up > -0.7 or not OTH.has_it(ses, side, cap, least_n):
        return None
    m = read(cap)
    return None if m is None or m <= 0.0 else Go(read, cap)
