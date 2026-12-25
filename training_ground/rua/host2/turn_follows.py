"""HOST2_TURN_FOLLOWS=1: a hand that screws a cap on goes down with it.

What was wrong.  turn() carries the hand round at one height.  A cap that is screwed on sinks: 5 mm from the thread start to its seat (the lab's own joint, clamps.py), and closing fingers lift it by 2 to
4 mm as they press.  A hand that stays where it is does one of two things, both seen step by step (isoamyl_alcohol_250ml, held start, 450 deg asked):
  - early, the cap hangs 7.2 to 8.8 mm over its seat, above the thread (7 mm), and the turn counts nothing: 95 of 450 deg counted, the cap itself had turned 446;
  - later the thread pulls the bottle up to the cap: 1.4 mm off the bench it hangs in the hand and turns with it one to one (111 of 359 deg).
In run3 35 closing turns made with a hand on the cap over its bottle turned the hand 9483 deg, the cap against its bottle 6275, and 4456 counted.  A person's hand gives way downwards without a thought.
What it does.  Only while a stroke of turn(regrip=True) screws a loose cap of this scene onto its upright container, the cap within the thread's zone sideways and up to 15 mm over its seat: before each stroke turns, up to 0.75 s, and
while it turns, 24 times a second, it looks how far the cap stands above where its thread has it on a container that rests (its count, the lab's own numbers), and lowers the hand by that, 15 mm a second, as long as the cap comes along:
once the fingers have slid 2.5 mm down the cap the hand goes no lower (lower still they get under its rim and lift cap and bottle: seen once, 6 mm).  It also stops as the cap is felt to jam (6 N more from below).  Between two grips the open hand stands lower by what the cap has sunk; and each stroke goes round the axis of the cap as it lies in that
grip, not round the place where the first one had it (the bottle went 4 to 18 mm over the bench in a call, and the open hand, swinging back beside its place, brushed the cap open again).  Opening, plain turns, valves, a cap in the air: as before.  The thread, its count
and the judge are only read.  Both bodies (the H2 Plus's own three places in its regrip.py; there the limits FEEL_N and SLID_M are the G1-D's, to be measured).  0 = as before."""
from __future__ import annotations

import math
import os

ENV = "HOST2_TURN_FOLLOWS"
ENV_DOWN = "HOST2_TURN_SETS_DOWN"
HANGS_M = 0.0006                  # its container this much over where it rested: it hangs in the hand (closing fingers alone lift it 0.2 to 0.5 mm)
EVERY = 5                         # physics steps of 1/120 s between two looks (24 a second); a body whose motions steer less often than its physics steps says so (tick_s: every())
SPEED_M_S, MOST_M = 0.015, 0.010  # how fast and how far at most in one grip the hand gives way
FEEL_N = 6.0                      # this much more from below than when the grip began: the cap sits or jams; no further down, and at half as much again up (a turn stops at 14 N)
SLID_M = 0.0025                   # the hand has gone this much further down than the cap, each from its highest place in this grip: the fingers slide, no lower
WAIT = 6                          # looks (0.25 s) in which the fingers press up to their force and lift the cap; from there on the cap has to come along
SETTLE_STEPS = 90                 # at most this long (0.75 s) before a stroke turns: until the cap sits on its thread
SLACK_M = 0.0003                  # nearer than this to its thread the cap is where it should be
OVER_M = 0.015                    # higher than this over its seat the cap is not being screwed on
LEAN = math.cos(math.radians(20.0))
NEAR_M, LIFTED_M = 0.02, 0.004    # the container still stands where it was last seen to rest


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def sets_down() -> bool:
    """HOST2_TURN_SETS_DOWN=1 (needs HOST2_TURN_FOLLOWS=1): a hand in which the container hangs goes on down.  A bottle in the air has no foot, it turns along with its cap (138 step traces:
    54 % of the hand's degrees at 1 to 2 mm, 86 % over 2 mm, 3 % while it stands), and in 2046 of 2136 looks with the bottle 1 mm or more up the hand stood still, its SLID_M used up.  1: while the
    container hangs, sliding is reckoned anew at every look, so SLID_M does not hold it (MOST_M a grip does).  Five closings each way in lab 1: 11 turns against 18, along 20 % against 30 %, OK 4 of 5
    both.  No cure for every case: once the hand went all of MOST_M down and the bottle stayed 1.6 mm up, the cap leaning in the fingers."""
    return os.environ.get(ENV_DOWN, "0") == "1"


def every(bs) -> tuple:
    """(ticks between two looks, seconds a tick): a tick is a physics step, or what the body steers in."""
    dt = getattr(bs, "tick_s", None)
    return (EVERY, bs.dt) if dt is None else (max(1, round(EVERY / 120.0 / dt)), dt)


def settle_ticks(bs) -> int:
    """SETTLE_STEPS in the body's ticks."""
    dt = getattr(bs, "tick_s", None)
    return SETTLE_STEPS if dt is None else max(1, round(SETTLE_STEPS / 120.0 / dt))


def install(bs, sems, e):
    """bs.cap_height(cap's scene name) -> (z of the cap's origin, (x, y, z) of its seat, m over the seat at which its thread has it, m beside the axis), or None: on, no such cap, its container leans.
    sems: the open verb's ScrewCaps"""
    from .cap_thread import _t, _up

    rows = {str(s.cfg.cap): s for s in sems}

    def cap_height(cap):
        import torch

        s = rows.get(str(cap))
        if s is None or bool(s.on[e]) or getattr(s, "twist", None) is None or getattr(s, "_cap", None) is None:
            return None
        with torch.inference_mode():
            p, q = s.seat_pose_w()
            k = _up(q[e].tolist())
            if k[2] < LEAN:
                return None
            p, c = p[e].tolist(), _t(s._cap.data.root_link_pos_w)[e].tolist()
        d = [a - b for a, b in zip(c, p)]
        up = sum(a * b for a, b in zip(d, k))
        done = min(1.0, max(0.0, -float(s.twist[e])) / max(1e-6, float(s.cfg.screw_rad)))
        return c[2], tuple(p), float(getattr(s.cfg, "thread_start_m", 0.005)) * (1.0 - done), math.sqrt(max(0.0, sum(a * a for a in d) - up * up))

    bs.cap_height, bs.cap_rest = cap_height, {}


def uninstall(bs):
    for k in ("cap_height", "cap_rest"):
        getattr(bs, "__dict__", {}).pop(k, None)


class Down:
    """One turn call that screws a cap on.  dz: m the hand stands lower than its arc now (<= 0)."""

    def __init__(self, bs, side, cap, r):
        self.bs, self.side, self.cap, self.k = bs, side, cap, 0
        self.every, self.dt = every(bs)
        self.thread0, self.base, self.dz, self.z0, self.looks, self.sits = r[2], 0.0, 0.0, None, 0, False          # z0: the highest that hand and cap stood since this grip began
        self.see(r, gripped=True)

    def see(self, r, gripped):
        """where the container's seat is when it rests: lowest seen while it stands at this place, taken anew when no hand has the cap"""
        was = self.bs.cap_rest.get(self.cap)
        there = was is not None and math.hypot(r[1][0] - was[0], r[1][1] - was[1]) < NEAR_M and abs(r[1][2] - was[2]) < LIFTED_M
        self.bs.cap_rest[self.cap] = (r[1][0], r[1][1], min(was[2], r[1][2]) if gripped and there else r[1][2])

    def hand_z(self) -> float:
        """the hand's real height, m: what it was asked for and where the arm holds it are up to 2 mm apart"""
        return float(self.bs.hand_pose(self.side)[0][2])

    def between(self):
        """the hand is open: it stands lower by what the cap has sunk since the turn began, no more"""
        r = self.bs.cap_height(self.cap)
        if r is not None:
            self.see(r, gripped=False)
            self.base = min(0.0, r[2] - self.thread0)
        self.dz, self.z0, self.looks, self.sits = self.base, None, 0, False
        return self.dz

    def tick(self, force_up=None) -> float:
        """once a tick of a stroke with the cap in the grip; force_up(): N from below on the arm and what it holds"""
        self.k += 1
        if self.k % self.every:
            return self.dz
        r = self.bs.cap_height(self.cap)
        if r is None:
            return self.dz
        self.see(r, gripped=True)
        z0 = self.bs.cap_rest[self.cap][2]
        if r[3] > NEAR_M or r[0] - z0 > OVER_M:
            return self.dz
        gap = r[0] - (z0 + r[2])
        self.looks += 1
        f = float(force_up()) if force_up is not None else 0.0
        self.f0 = min(f, self.f0) if self.looks > 1 else f
        h = self.hand_z()
        if self.looks <= WAIT or self.z0 is None:
            self.z0 = (h, r[0])
            return self.dz
        self.z0 = (max(self.z0[0], h), max(self.z0[1], r[0]))      # what hand and cap went up together, or the fingers pushed the cap up, is no sliding on the way down
        if sets_down() and r[1][2] - z0 > HANGS_M:
            self.z0 = (h, r[0])
        slid = (self.z0[0] - h) - (self.z0[1] - r[0])
        step = SPEED_M_S * self.every * self.dt
        down = min(step, gap, max(0.0, SLID_M - slid)) * max(0.0, 1.0 - (f - self.f0) / FEEL_N) if gap > SLACK_M else 0.0
        self.dz += min(step, -gap) if gap <= -SLACK_M else 0.25 * step if f - self.f0 > 1.5 * FEEL_N else -down
        self.sits = down < 0.1 * step
        self.dz = min(0.0, max(self.dz, self.base - MOST_M))
        return self.dz


def begin(bs, side, cap, up):
    """cap: what the hand grips; up: the z of the turn's axis times its sign (-1: clockwise seen from above, the way a cap closes).  -> Down, or None: the turn is made as before"""
    read = getattr(bs, "cap_height", None)
    if not on() or read is None or up > -0.94 or not str(cap or "").endswith("_cap"):
        return None
    r = read(cap)
    return None if r is None or r[3] > NEAR_M or r[0] - r[1][2] > OVER_M else Down(bs, side, cap, r)
