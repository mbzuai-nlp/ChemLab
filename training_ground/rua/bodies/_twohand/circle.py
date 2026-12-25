"""(HOST2_CIRCLE=1, default 0; a trial in an own copy): the control circle(hand, radius_m, rounds): the hand goes round a level circle in one motion, turned as it is, and ends where it began.

Why.  A person swirls a flask with one motion of the wrist.  Here a circle was 6 to 12 moves, each from rest to rest: a swirl that was done took 32 of the step's 60 calls (median of 68), and 46 of 81 lost ones
ended because the calls were used up (run4, run5 and the rehearsal of 12-24).

What is common to every two-handed body is here: the circle, its speed, on which side of the hand its middle lies.  The body's own planner, motion loop, contact rule and look at the room carry it out
(rua/bodies/<body>/circle.py).  Nothing is written to what the hand holds: it goes round by the grip alone."""
from __future__ import annotations

import math
import os

import numpy as np

RADIUS_RANGE_M, ROUNDS_RANGE, ROUNDS_MIN = (0.005, 0.06), (-10.0, 10.0), 0.25
LONG_M = 1.5                                                           # one call goes no longer way than a move may (10 rounds of 60 mm at 0.02 m/s were 188 s in one call)
SIDES_DEG = (180.0, 90.0, -90.0, 135.0, -135.0, 0.0, 45.0, -45.0)      # where the middle lies from the hand, 180 = toward the robot, 90 = to its left; the first with a free way is taken
POINTS_A_ROUND = 24                                                    # planned points: 15 deg apart, the joints run straight between them (at 100 mm under 1 mm off the circle)
OFF_M, OFF_SHARE = 0.030, 0.5                                          # a hand further off the circle than this, or than half its radius, stops (a turn's limit; 30 mm says nothing of a circle of 12)
LOST_S = 0.1                                                           # this long in a row without the grip and the motion ends


def on() -> bool:
    return os.environ.get("HOST2_CIRCLE", "0") == "1"


def fields() -> set:
    return {"hand", "radius_m", "rounds", "speed_m_s"}           # no max_steps: the circle's own length says how long it takes


def speed(v_ms: float, acc_ms2: float, radius_m: float) -> float:
    """The speed along the circle: the move's own top speed, and no faster than the move's own acceleration bends the way (v * v / r)."""
    return min(float(v_ms), math.sqrt(float(acc_ms2) * float(radius_m)))


class Circle:
    """The way of the grip point: a level circle through p0, its middle radius_m from p0 toward side_deg; rounds > 0 = counter-clockwise seen from above.  ref(s), s 0 .. 1."""

    def __init__(self, p0, R0, radius_m, rounds, side_deg):
        a = math.radians(side_deg)
        self.p0, self.R0, self.r, self.rounds, self.side = np.asarray(p0, float), np.asarray(R0, float), float(radius_m), float(rounds), float(side_deg)
        self.mid = self.p0 + self.r * np.array([math.cos(a), math.sin(a), 0.0])
        self.a0 = a + math.pi
        self.length = 2.0 * math.pi * self.r * abs(self.rounds)

    def ref(self, s):
        a = self.a0 + 2.0 * math.pi * self.rounds * float(s)
        return self.mid + self.r * np.array([math.cos(a), math.sin(a), 0.0]), self.R0

    @property
    def points(self) -> int:
        return max(4, int(math.ceil(POINTS_A_ROUND * abs(self.rounds))))

    @property
    def off_m(self) -> float:
        return min(OFF_M, max(0.006, OFF_SHARE * self.r))


class Count:
    """How far round the hand has come (measured), and the grip on what it held when the circle began.  dt: the time between two looks (the G1-D looks every physics step, the H2 Plus every control step)."""

    def __init__(self, c: Circle, held, dt: float):
        self.lost_steps = max(1, int(math.ceil(LOST_S / dt - 1e-9)))
        self.c, self.held, self.turned, self.last, self.lost, self.far = c, held, 0.0, None, 0, 0.0

    def see(self, p, s, held_now):
        d = np.asarray(p, float) - self.c.mid
        a = math.atan2(d[1], d[0])
        if self.last is not None:
            self.turned += math.remainder(a - self.last, 2.0 * math.pi)
        self.last = a
        off = float(np.linalg.norm(np.asarray(p, float) - self.c.ref(s)[0]))
        self.far = max(self.far, off)
        self.lost = self.lost + 1 if self.held and held_now != self.held else 0
        if self.lost >= self.lost_steps:
            return ("stopped", "grip_lost", f"the hand no longer grips {self.held}")
        if off > self.c.off_m:
            return ("stopped", "no_progress", f"the hand is {1e3 * off:.0f} mm off the circle")
        return None

    @property
    def rounds(self) -> float:
        return self.turned / (2.0 * math.pi)

    def tell(self, out: dict, v: float) -> dict:
        r = self.rounds
        out.update(rounds_made=round(r, 2), commanded_rounds=self.c.rounds, radius_m=round(self.c.r, 4), circle_mid=[round(float(x), 3) for x in self.c.mid], speed_m_s=round(v, 3), off_circle_mm=round(1e3 * self.far, 1))
        if out.get("status") == "reached":
            whole = abs(self.c.rounds - round(self.c.rounds)) < 0.02
            out["message"] = f"went round {abs(r):.1f} times in a circle of {1e3 * self.c.r:.0f} mm radius" + (" and is back where it began" if whole else "")
        else:
            out["message"] = (str(out.get("message") or "") + f"; {abs(r):.1f} of {abs(self.c.rounds):g} rounds made").lstrip("; ")
        return out


class Room:
    """The look at the room a move gets before it runs (around.Finder.way, its part before any other way is looked for: the same picture, points, tables and distances), for the ways of one hand from one arm pose.
    A circle that meets something is not led round it: another side of the hand is tried."""

    def __init__(self, finder, joints, q, root, held, palm_w, q_to, asks, side):
        self.f, self.joints, self.held, self.side = finder, list(joints), held, side
        self.mv, self.sc = finder.picture(self.joints, q, root, held, palm_w, q_to, None, [side])
        self.lever = np.array([finder.b["lever"][n] for n in self.joints])
        self.ask = finder.asked_bodies(self.sc.room, asks)

    def share(self, Q):
        """(share of the way before the first point at which a move would not go on, what is there or None)"""
        from . import around as AR

        f, mv, sc = self.f, self.mv, self.sc
        X, _seg = f._dense(mv, np.asarray(Q, float), self.lever)
        Ds = sc.pairs(X[[0]])[0]
        works = np.isin(sc.lf, [mv.link[f.b["palms"][self.side][0]][0]])
        d = np.concatenate([[0.0], np.cumsum((np.abs(np.diff(X, axis=0)) * self.lever).sum(1))])
        slides = f._slides(mv, sc, X, d)
        t = f._free_table(sc, Ds)
        t[slides] = np.minimum(t[slides], -AR.FREE_TOL_HELD_M)
        hit, _l, p, gives = f._hits(mv, sc, X, t, works, self.ask)
        if not len(hit):
            mid = np.nonzero((d > AR.LEAVE_M) & (d < d[-1] - AR.LEAVE_M))[0]
            if len(mid):
                t = np.full(Ds.shape, AR.PASS_M)
                t[sc.is_held] = -sc.slim
                t[slides] = -AR.FREE_TOL_HELD_M
                t[sc.solid] = np.minimum(AR.PASS_M, Ds)[sc.solid]
                t[sc.ghost] = -1.0
                t[np.ix_(works, gives)] = -1.0
                k, _l, p, more = f._hits(mv, sc, X[mid], t, works, self.ask)
                hit, gives = mid[k], gives | more
                p = np.concatenate([np.zeros(mid[0], int), p])
        if not len(hit) and self.held and AR.TH.on():
            thin = AR.TH.through(f, mv, sc, np.asarray(Q, float), X, self.lever, Ds, slides, gives)
            if thin is not None:
                hit, _l, p = thin
        if not len(hit):
            return 1.0, None
        i = int(hit[0])
        return max(0.0, (i - 1) / max(1, len(X) - 1)), str(f.thing(sc, p[i]))


def choose(ways):
    """ways: an iterable of (Circle, share 0 .. 1 of it that the joints and the room allow, what is in the way, the way itself), looked at in the order of SIDES_DEG.  The first whole one, else the one that goes furthest."""
    best = None
    for w in ways:
        if best is None or w[1] > best[1] + 1e-9:
            best = w
        if w[1] >= 1.0:
            return w
    return best


def check(a: dict, out: dict, num, whole, spec, error) -> None:
    """contract.validate_action's part of this control."""
    out["radius_m"] = num("radius_m", a["radius_m"], *RADIUS_RANGE_M)
    out["rounds"] = num("rounds", 1.0 if a.get("rounds") is None else a["rounds"], *ROUNDS_RANGE)
    if abs(out["rounds"]) < ROUNDS_MIN:
        raise error(f"rounds must be at least {ROUNDS_MIN:g} either way, got {a['rounds']!r}")
    long = 2.0 * math.pi * out["radius_m"] * abs(out["rounds"])
    if long > LONG_M:
        raise error(f"{abs(out['rounds']):g} rounds of {1e3 * out['radius_m']:.0f} mm radius are {long:.2f} m; one call goes at most {LONG_M:g} m, that is {LONG_M / (2.0 * math.pi * out['radius_m']):.1f} rounds")


def both(held, other_held, other) -> str | None:
    """What the hand holds is held by the other hand too: the circle would pull it between the two."""
    return f"the {other} hand holds {held} too; a circle of one hand would pull it out of the other" if held and held == other_held else None


# ---- the control's words (one line for both bodies: rua/host2/manual.py serve, step_session._told)
FOR = ("swirl",)                         # the kinds of step whose text shows the control
WORDS = ("the hand goes round a level circle of radius_m ({r0:g} .. {r1:g}) in one motion, at the height it has and turned as it is, and with whole rounds ends where it began; what it holds goes along by the grip alone. rounds (default 1; {k:g} to {n:g}, at most {m:g} m of way): "
         "+ = counter-clockwise seen from above, - = the other way. speed_m_s: along the circle, as in move; a small circle goes slower. The circle's middle lies beside the hand, on a side where the room is free; with no "
         "such side nothing moves (in_the_way, IK_UNREACHABLE). Ends also: contact, grip_lost, no_progress. Outcome: rounds_made.")


def words(verb_class=None) -> dict:
    if not on() or (verb_class and verb_class not in FOR):
        return {}
    return {"circle": WORDS.format(r0=RADIUS_RANGE_M[0], r1=RADIUS_RANGE_M[1], k=ROUNDS_MIN, n=ROUNDS_RANGE[1], m=LONG_M)}
