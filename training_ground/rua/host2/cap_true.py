"""HOST2_CAP_TRUE_TURN=1: a cap that is being screwed on is counted by what the CAP turns against its CONTAINER, both ways.

What was wrong.  The lab counts the hand, and of the hand only the clockwise steps (Matterix chemsim/caps.py ScrewCap.step, "a ratchet").  Turning a cap the way that opens it raised the count all the
same, in two ways (run2, 146 such calls: gain = 0.93 x what the bottle turned along + 3.1 deg x grips, R2 0.79; both shown with the lab's own class in a record of the project):
  1. at the start of a grip the closing fingers take hand and cap a few degrees back (0 to 9 deg); those counted, the 30 deg the other way after them did not;
  2. HOST2_CAP_NET_TURN holds the hand's angle still in a grip that turns back, while the lab measures it against the container: a bottle that turned along with cap and hand counted as if the cap
     had been screwed onto it, degree for degree (30 deg along = 30 deg counted; without NET_TURN 0).
And a hand that slipped over the cap was paid for its own turn.
What it does.  In every step of the lab's rule in which the cap is off, over the mouth, sits on its thread (cap_thread.limit_m above its seat or lower) and a hand grips it, now and in the step before:
count = count + the clockwise turn of the cap against the container about the container's axis since that step, not below 0.  So: the closing way adds, the opening way takes off, a hand that slips over
the cap changes nothing, a container that turns along changes nothing, a turn in the air changes nothing.  The angle is a state (the lab's own _yaw_about of the cap against the container), not a sum of
the hand's steps.  It is put in the place of the lab's number after the lab has pushed the thread's friction onto the container and before it asks whether the cap is on: one number for the closing, the
judge, the reward, the state line and the outcome.
Why only in a grip: the lab's thread joint, which holds a cap no hand grips, turns without friction, and fingers pressing on such a cap without a grip spun it by itself (run2: 21 calls, up to 5485 deg,
none of them in a grip); a real thread holds a cap that nobody turns.
What it does not touch.  Uncapping: the lab writes a cap that is on at the angle it has counted, both ways, against the container.  What a grip is, the zone, the thread's friction and joint, the closing
fingers' wait (HOST2_CAP_LET_GO), HOST2_CAP_HOLD.  A lid without a thread (cell_lid.py).  The lab's helper (labtask/assist.py set_caps) opens and closes caps by the rule's own open / close.
With it on, HOST2_CAP_TWO_WAY, HOST2_CAP_NET_TURN and the count of HOST2_CAP_THREAD do nothing, whatever they are set to.
HOST2_CAP_TRUE_TURN=2 is the same count and one thing more, between two grips (NetRow): what open fingers drag the cap back is taken off, and what they drag it on gives that back, no more
than that.  So the count is never more than what the cap has really turned on: with 1 two of the ten closings were judged OK 56 and 64 deg short of the thread's end.  The closing way without a grip
adds nothing of its own because that thread joint has no friction (run2: up to 5485 deg in a call).
0 = as before.

HOST2_CAP_FULL_IS_ON=1 (needs HOST2_CAP_TRUE_TURN=2), a switch of its own: a cap whose count is full is on.  What was wrong: the lab asks "is it turned far enough?" only in a step
in which a hand grips the cap.  Where the last degrees are those the opening fingers give back, the count (the one the judge, the state line and the reward read) got full with no hand on the cap, and nobody asked again:
"turned 360 of 360 deg closed", "459 of 450", let go, done(): CAP_OFF (run5: slot 29 calcination v95, slot 42 sensitiser v62).  Now that step does what the lab's own step does with a full count: the cap is on, on its seat.
The count itself is not touched, so nothing is on that has not turned the whole way: it is never more than what the cap has really turned.  0 = as before."""
from __future__ import annotations

import math
import os

from . import cap_real_thread as _RT

ENV = "HOST2_CAP_TRUE_TURN"
_MISSING = object()


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def net() -> bool:
    """what the cap is dragged back between two grips comes off too"""
    return os.environ.get(ENV, "0") == "2"


def full_is_on() -> bool:
    """HOST2_CAP_FULL_IS_ON: a count that gets full while no hand grips the cap closes it as one that gets full in a grip"""
    return net() and os.environ.get("HOST2_CAP_FULL_IS_ON", "0") == "1"


def more() -> str:
    """what value 2 adds to the long form of the thread rule (skills/uncap/facts.py)"""
    return "; not gripped, what fingers drag it back is taken off, and turned on again it gets back no more than that" if net() else ""


def words() -> str:
    """what counts for a cap that is put on, for the thread's lines of the facts"""
    return ("Putting a cap on, what counts is the turn of the cap itself against the container" + ("" if os.environ.get("HOST2_COLD_READ", "0") == "1" else " while a hand grips it") + ": clockwise seen from above adds, counter-clockwise takes off again, not below 0; "
            "what the hand slips over the cap and what the container turns along with it count nothing. "
            + ("What the opening or passing fingers drag the cap back between two grips is taken off too. " if net() else ""))


def _t(x):
    return x.torch if hasattr(x, "torch") else x


class Row:
    """One cap of the open verb."""
    __slots__ = ("sem", "ch", "prev", "had", "e", "lim", "at", "closing", "opening")

    def __init__(self, sem, ch, e, lim):
        self.sem, self.ch, self.e, self.lim, self.prev, self.had = sem, ch, e, lim, sem.step, sem.__dict__.get("step", _MISSING)
        self.at = None                                       # rad, the cap against the container in the last step in which a hand had it on the thread
        self.closing = self.opening = 0.0                    # rad counted / taken off (a record)

    def angle(self):
        """rad of the cap against its container about the container's axis (+ counter-clockwise from above); None: higher than the thread reaches"""
        import torch
        from isaaclab.utils.math import quat_apply

        s = self.sem
        p, q = s.seat_pose_w()
        n, c = p.shape[0], s._cap.data
        ax = quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=q.device, dtype=q.dtype).unsqueeze(0).expand(n, -1))
        if float(((_t(c.root_link_pos_w).to(p.dtype) - p) * ax).sum(-1)[self.e]) >= self.lim:
            return None
        if _RT.crossed(s, self.e):                            # HOST2_CAP_REAL_THREAD=2: askew or off the axis no thread has it either
            return None
        ref = quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=q.device, dtype=q.dtype).unsqueeze(0).expand(n, -1))
        return float(s._yaw_about(_t(c.root_link_quat_w).to(q.dtype), ax, ref)[self.e])

    def step(self):
        s, e = self.sem, self.e
        if bool(s.on[e]):
            self.at = None
            return self.prev()
        if not bool(s._last_held[e]):                         # nobody had it in the step before: the lab counts nothing in this one
            self.at = None
            out = self.prev()
            if bool(s._last_held[e]) and not bool(s.on[e]):  # .. and a hand has it now
                self.at = self.angle()
            return out
        now, was, count = self.angle(), self.at, float(s.twist[e])
        had, friction = s.__dict__.get("_thread_reaction", _MISSING), s._thread_reaction

        def then_count(engaged, held, dyaw, axis):
            friction(engaged, held, dyaw, axis)
            if not bool(engaged[e]) or bool(s.on[e]):        # out of the zone: the lab has set the count back
                return
            d = math.remainder(now - was, 2 * math.pi) if now is not None and was is not None else 0.0
            t = min(count + d, 0.0)
            if t == 0.0 and count < 0.0:
                t = -1e-6                                    # turned back to nothing: not the exact 0 by which clamps._keep_turn_while_jointed knows a count the lab threw away
            self.closing, self.opening = self.closing + max(0.0, count - t), self.opening + max(0.0, t - count)
            tw = s.twist.clone()
            tw[e] = t
            s.twist = tw

        s._thread_reaction = then_count
        try:
            out = self.prev()
        finally:
            if had is _MISSING:
                s.__dict__.pop("_thread_reaction", None)
            else:
                s._thread_reaction = had
        self.at = now if bool(s._last_held[e]) and not bool(s.on[e]) else None
        return out


def less(count, d):
    """rad: the count (0 or less) after a turn d.  Turned back to nothing it is not the exact 0 by which clamps._keep_turn_while_jointed (and step below) knows a count the lab threw away"""
    t = min(count + d, 0.0)
    return -1e-6 if count < 0.0 and t > -1e-6 else t


class NetRow(Row):
    """HOST2_CAP_TRUE_TURN=2: the net turn: also what the cap is dragged back while no hand grips it"""
    __slots__ = ("back", "dragged")

    def __init__(self, sem, ch, e, lim):
        super().__init__(sem, ch, e, lim)
        self.back = 0.0                                      # rad it was dragged back without a grip and not yet on again: the most a turn without a grip can give
        self.dragged = 0.0                                   # rad taken off without a grip (a record)

    def write(self, t):
        """the lab's count, rad (0 or less while the cap is off)"""
        tw = self.sem.twist.clone()
        tw[self.e] = t
        self.sem.twist = tw

    def shut(self):
        """HOST2_CAP_FULL_IS_ON: what the lab's own step does with a full count (caps.py ScrewCap.step, close)"""
        import torch

        s, e = self.sem, self.e
        p, q = s.seat_pose_w()
        on, n = s.on.clone(), s.closed.clone()
        on[e], n[e] = True, n[e] + 1
        s.on, s.closed, self.back = on, n, 0.0
        self.write(0.0)
        i = torch.tensor([e], device=p.device)
        s._write_cap(i, p[i], q[i])
        s.print_status(f"envs [{e}]: cap '{s.cfg.cap}' screwed on")

    def step(self):
        s, e = self.sem, self.e
        if bool(s.on[e]):
            self.at, self.back = None, 0.0
            return self.prev()
        count, before = float(s.twist[e]), bool(s._last_held[e])
        if count == 0.0 and not before:                      # nothing counted and nobody had it: nothing to add or to take off
            self.back, out = 0.0, self.prev()
            self.at = self.angle() if bool(s._last_held[e]) and not bool(s.on[e]) else None
            return out
        now, was = self.angle(), self.at
        d = math.remainder(now - was, 2 * math.pi) if now is not None and was is not None else 0.0
        had, friction = s.__dict__.get("_thread_reaction", _MISSING), s._thread_reaction

        def then_count(engaged, held, dyaw, axis):
            friction(engaged, held, dyaw, axis)
            if not before or not bool(engaged[e]) or bool(s.on[e]):       # not in a grip in both steps, or out of the zone: the lab has set the count back
                return
            t = less(count, d)
            self.closing, self.opening = self.closing + max(0.0, count - t), self.opening + max(0.0, t - count)
            self.write(t)                                    # always: the lab has put the hand's turn in

        s._thread_reaction = then_count
        try:
            out = self.prev()
        finally:
            if had is _MISSING:
                s.__dict__.pop("_thread_reaction", None)
            else:
                s._thread_reaction = had
        if bool(s.on[e]) or float(s.twist[e]) == 0.0:        # on, or never turned, or thrown back by the lab
            self.back = 0.0
        elif d != 0.0 and not (before and bool(s._last_held[e])):
            g = min(d, -count) if d > 0.0 else max(d, -self.back)
            if g != 0.0:
                self.back, self.dragged = self.back + g, self.dragged + max(0.0, g)
                self.write(less(count, g))
                if g < 0.0 and full_is_on() and -float(s.twist[e]) >= float(s.cfg.screw_rad):
                    self.shut()
        self.at = now if not bool(s.on[e]) else None
        return out


def install(inner, caps, e: int) -> list:
    """caps: [(ScrewCap, CapHand)] of the open verb, after every other wrapper of their step"""
    from . import cap_thread as _CT, cell_lid as _LD

    rows = []
    for sem, ch in caps:
        if _LD.of(sem) is not None:
            continue
        cap = str(sem.cfg.cap)
        r = (NetRow if net() else Row)(sem, ch, e, _CT.limit_m(inner, cap[:-4] if cap.endswith("_cap") else cap, sem.cfg))
        sem.step = r.step
        rows.append(r)
    return rows


def uninstall(rows) -> None:
    """before the other wrappers are taken off"""
    for r in rows or []:
        if r.had is _MISSING:
            r.sem.__dict__.pop("step", None)
        else:
            r.sem.step = r.had
