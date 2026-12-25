"""HOST2_OWN_BOTTLE=1: a hand with a cap in its fingers feels the open bottle that cap belongs to.

What was wrong.  The arm's contact stop (bodies/unitree_g1d_dex3/session.py ext_force) leaves out the container of the cap a hand grips: a vial that is lifted
by its own closed cap has the index finger on its shoulder.  It left it out as well when the cap was off and in the air: the hand pushed its own open bottle over
and the move said "reached" (the exam of 12-23: icp k 197, 227, 267, ester k 160, Parr k 48).
Now the container is left out only while the cap is on its thread: on (the lab's own state), or not higher over its seat than cap_thread.py limit_m (7 mm) and
inside the lab's own zone sideways (capture_radial_m).  Anywhere else the bottle is met like any other thing.  The contact rule's 14 N alone would not have helped:
an open 500 mL bottle tips from 2 N at its mouth, the exam's own move of Parr k 48 threw it over with 4.5 N.  So for this one bottle the body session (_own_bottle)
goes by what the touch does: 3 mm or 3 deg since the motion began, with this arm or the cap in its hand touching it, and the move stops there and names it.
G1-D only: the H2 Plus never left the container out, but has the 14 N alone.  0 = as before."""
import os

ENV = "HOST2_OWN_BOTTLE"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def install(bs, inner, sems, e):
    """bs.cap_on_thread(cap's scene name) for the open verb; sems: its ScrewCaps"""
    from . import cap_thread as CT

    rows = {str(s.cfg.cap): s for s in sems}

    def cap_on_thread(cap) -> bool:
        s = rows.get(cap)
        if s is None or bool(s.on[e]):
            return True
        up, beside, _tilt = CT.line(s, e)
        return -0.005 < up < CT.limit_m(inner, cap[:-4], s.cfg) and beside < float(s.cfg.capture_radial_m)

    bs.cap_on_thread = cap_on_thread


def uninstall(bs):
    getattr(bs, "__dict__", {}).pop("cap_on_thread", None)
