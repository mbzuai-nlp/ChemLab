"""HOST2_PLAN_WORK=1 (default 0 = seconds of the wall's clock, as before): the way finder's limits are COUNTED WORK, not time.

Why: every limit of the finder (around.py: limit_s 1.2 s, HELD_LIMIT_S 2.4 s, PART_S, NEAR_S, CUT_S, the landing rule's share) was a number of seconds, and the finder
is a search by random samples.  The clock cut it a few milliseconds earlier or later each time, so the SAME move from the same start with the same seed ended
differently from run to run (a crucible to the balance pan, five times: 3 at the goal, 2 short; rows/HOST2_FAIR_PLAN_CLOCK.md), and differently on a faster or a
fuller machine.  For a policy that learns from what its moves do, that is noise.
What it does: `time` in around.py is the clock below.  Its seconds do not pass; they are counted: every arm pose the scene looks at (Scene.clear, Scene.pairs,
Scene.clear_at) and every step of the solver for one start (Moving.solve) counts for a fixed part of a second (the numbers below: what such a unit took, in the
mean, when the limits were set), and every look at the clock for a little, so that a loop that does none of these still ends.  The limits themselves are untouched:
1.2 "seconds" are now so many poses.  The same start gives the same counts, so the same way, on any machine, at any load.
The wall's clock is only the last emergency stop: STOP_WALL_S after a plan began every limit is over at once (said in Finder.last["stopped_by_wall"]).
plan_ms in a move's outcome is then counted milliseconds; Finder.last["wall_ms"] has the wall's.
It takes the place of HOST2_FAIR_PLAN_CLOCK when both are 1.  No simulator import; both bodies (this is the one finder of both)."""
from __future__ import annotations

import os
import threading
import time as _time            # (not as `time`: the tests' clock, rua/tests/fair_clock.py, takes every `time` of rua.bodies)

import numpy as np

# ---- numbers (ours): the part of a second that one unit of work counts for.  Measured 12-23 21:32 to 21:49 in a simulator (slot 70, lab 1, 400 plans of place tries, a guest's stopwatch
# round the four calls: a record of the project, guest_70.json): a pose of Scene.clear 28.7 microseconds on its core (by plan 27 to 32), a solver step 11.3, a distance table 865, a
# hand place 6.0; the four calls are 79 % of a plan's time, short plans and long ones alike (so x 1.26 would be the same work as a second of that core).  Set: x 1.17, 7 % more work than
# that: on 300 + 69 recorded plans of the five labs this found a way as often as the clock or more often, the same work in sum (rows/HOST2_PLAN_WORK.md).
# A pose costs the same in a small room and a large one (170 to 9070 shapes round the robot, 621 plans in the labs' collision shapes: no relation, r = -0.05).
S_CLEAR = 33.5e-6               # one arm pose looked at by Scene.clear
S_CLEAR_SHAPE = 0.0             # ... and this much more for every shape the scene has round the robot (0: see above)
S_PAIRS = 1010e-6               # ... by Scene.pairs (every distance of it)
S_CLEAR_AT = 7.1e-6             # one place of a hand looked at by Scene.clear_at
S_SOLVE = 13.2e-6               # one step of the solver for one start (Moving.solve: starts x steps asked for)
S_NEAR = 4e-9                   # one node against one node in one joint, in the table of nearest nodes (Finder._nearest; 4.4 ns in my process at 600 to 2000 nodes, not measured in a simulator)
S_READ = 20e-6                  # one look at the clock
STOP_WALL_S = 20.0              # the last emergency stop: this long on the wall after a plan began, every limit is over
JUMP_S = 1e4                    # ... by this much, at every look at the clock from then on


def on() -> bool:
    return os.environ.get("HOST2_PLAN_WORK", "0") == "1"


class Work:
    """Stands where the module `time` stood in around.py: perf_counter() is the counted work of this thread, everything else is the module's own."""

    def __init__(self):
        self._at = threading.local()

    def __getattr__(self, name):
        return getattr(_time, name)

    def at(self):
        a = self._at
        if getattr(a, "s", None) is None:
            a.s, a.depth, a.wall, a.stopped, a.units = 0.0, 0, None, False, {}
        return a

    def did(self, kind: str, units: int, each: float):
        a = self.at()
        a.s += units * each
        a.units[kind] = a.units.get(kind, 0) + int(units)

    def perf_counter(self) -> float:
        a = self.at()
        a.s += S_READ
        a.units["reads"] = a.units.get("reads", 0) + 1
        if a.stopped or (a.wall is not None and _time.perf_counter() - a.wall > STOP_WALL_S):
            a.s, a.stopped = a.s + JUMP_S, True              # at EVERY look from then on: a limit that is given its time back (the landing rule's share) is over at the next look all the same
        return a.s

    def begin(self):
        a = self.at()
        if a.depth == 0:
            a.wall, a.stopped, a.units = _time.perf_counter(), False, {}
            if a.s > 1e3:                                    # after an emergency stop the count is large: it begins anew (only differences within one plan are ever used)
                a.s = 0.0
        a.depth += 1

    def end(self) -> dict:
        """-> what the plan that ends here took (the outermost one), else {}"""
        a = self.at()
        a.depth -= 1
        if a.depth > 0:
            return {}
        out = {"wall_ms": round((_time.perf_counter() - a.wall) * 1e3), "work": dict(a.units)}
        if a.stopped:
            out["stopped_by_wall"] = True
        a.wall = None
        return out


CLOCK = Work()


def _counted(cls, name, units, each):
    f = cls.__dict__[name]
    if getattr(f, "_plan_work", False):
        return

    def g(self, *a, **k):
        CLOCK.did(name, units(self, a, k), each(self))
        return f(self, *a, **k)

    g.__name__, g.__doc__, g.__wrapped__, g._plan_work = f.__name__, f.__doc__, f, True
    setattr(cls, name, g)


def _near_counted(AR):
    """Finder._nearest (the table of the nearest nodes) does its work in numpy and only looked at the clock between its blocks of 64 nodes: with a clock that
    work alone moves, it had no limit (rua/tests/test_near_table_1223.py, with the switch on).  Here it is asked block by block and every block is
    counted: nodes x nodes x joints.  The table is the same as before, and it ends at the same kind of place (before a block, never before the first)."""
    f = AR.Finder.__dict__["_nearest"]
    orig = getattr(f, "__func__", f)
    if getattr(orig, "_plan_work", False):
        return

    def _nearest(A, fresh, ix, rate, k, till):
        fresh = np.asarray(fresh)
        nb, c, n = [], [], len(ix) * len(rate)
        for z in range(0, len(fresh), 64):
            if z and CLOCK.perf_counter() > till:
                break
            a, b = orig(A, fresh[z:z + 64], ix, rate, k, float("inf"))
            CLOCK.did("near", len(a) * n, S_NEAR)
            nb.append(a)
            c.append(b)
        if not nb:
            return orig(A, fresh, ix, rate, k, till)
        return np.concatenate(nb), np.concatenate(c)

    _nearest.__doc__, _nearest.__wrapped__, _nearest._plan_work = orig.__doc__, orig, True
    AR.Finder._nearest = staticmethod(_nearest)


def _rows(x) -> int:
    return len(np.atleast_2d(np.asarray(x)))


def install(AR):
    """Called at the end of around.py (after picture_keep's own lines).  Off: nothing is touched."""
    if not on():
        return False
    AR.time = CLOCK
    _counted(AR.Scene, "clear", lambda self, a, k: _rows(a[0] if a else k["X"]), lambda sc: S_CLEAR + S_CLEAR_SHAPE * len(getattr(sc, "shapes", ())))
    _counted(AR.Scene, "pairs", lambda self, a, k: _rows(a[0] if a else k["X"]), lambda sc: S_PAIRS)
    _counted(AR.Scene, "clear_at", lambda self, a, k: len(a[2] if len(a) > 2 else k["p"]), lambda sc: S_CLEAR_AT)
    _counted(AR.Moving, "solve", lambda self, a, k: _rows(a[0] if a else k["X0"]) * int(k.get("iters", a[4] if len(a) > 4 else 30)), lambda mv: S_SOLVE)
    _near_counted(AR)
    way = AR.Finder.__dict__["way"]
    if not getattr(way, "_plan_work", False):
        def counted_way(self, *a, **k):
            CLOCK.begin()
            try:
                return way(self, *a, **k)
            finally:
                took = CLOCK.end()
                if took and isinstance(getattr(self, "last", None), dict):
                    self.last.update(took)

        counted_way.__name__, counted_way.__doc__, counted_way.__wrapped__, counted_way._plan_work = way.__name__, way.__doc__, way, True
        AR.Finder.way = counted_way
    return True
