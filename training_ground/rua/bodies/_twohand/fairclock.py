"""HOST2_FAIR_PLAN_CLOCK=1 (default 0 = the wall's clock, as before): the way finder's time limits count the time its thread could have had a core.

Why: every limit of the finder (around.py: limit_s 1.2 s, HELD_LIMIT_S 2.4 s, PART_S, NEAR_S, CUT_S, the share of the landing rule) is read from the wall's clock.  A
thread that stands in the queue for a core loses that time: the same move from the same start, with the same seed, then ends "no way around was found" on a crowded core
and finds its way on a free one.  The idea is an earlier check's (rua/tests/fair_clock.py, for the tests); this is the same clock for the finder itself.
What it does: `time` in around.py is this clock when the switch is 1.  Its seconds are the wall's less the time this thread waited for a core (/proc: schedstat, the
second number).  Sleeping and waiting for anything else count as before.  A second of this clock lasts at most MOST seconds of the wall (a simulator that hardly
ever gets a core must still end its plan).  Where /proc has no such file it is the wall's clock.
What it does not do: a core that is slower because its twin thread or the memory is busy still does less work per second; that is not seen here.
plan_ms in a move's outcome is then counted on this clock too.
Measured 12-23 20:38 (rows/HOST2_FAIR_PLAN_CLOCK.md): run4's simulators wait 1 % of their time for a core (median; worst 14 %), so there it gives a 1.5 s
plan about 15 ms; one of eight development simulators waited 57 %, an analysis on the shared cores 80 %.  It does not make a plan end the same way every time:
the limit still cuts a search by random samples at a moment that differs from run to run (the row: the same plan five times, 3 at the goal)."""
from __future__ import annotations

import os
import threading
import time as _time            # (not as `time`: the tests' clock, rua/tests/fair_clock.py, takes every `time` of rua.bodies, and would count the waiting twice)

MOST = 4.0                                   # ours: a second of this clock lasts at most this many seconds of the wall's clock
OWED_S = 0.005                               # ours: waiting that one read could not take off (it would have run back, or under MOST) is taken off later, up to this much


def on() -> bool:
    return os.environ.get("HOST2_FAIR_PLAN_CLOCK", "0") == "1"


class Clock:
    """Stands where the module `time` stood: perf_counter() is fair, everything else is the module's own."""

    def __init__(self, most: float = MOST, wall=None, waited=None):
        self.most = float(most)
        self._wall = wall or _time.perf_counter               # (a test gives its own two clocks)
        if waited is not None:
            self._waited = waited
        self._at = threading.local()
        self.reads = 0                       # how often it was asked (the price: one read of /proc a time)

    def __getattr__(self, name):
        return getattr(_time, name)

    def _waited(self) -> float:
        """seconds this thread has stood in the queue for a core since it began"""
        a = self._at
        try:
            if getattr(a, "pid", None) != os.getpid():           # first use in this thread, or a forked child
                a.pid, a.fd = os.getpid(), os.open(f"/proc/self/task/{threading.get_native_id()}/schedstat", os.O_RDONLY)
            return int(os.pread(a.fd, 80, 0).split()[1]) / 1e9
        except (OSError, IndexError, ValueError, AttributeError):
            return 0.0

    def perf_counter(self) -> float:
        a = self._at
        now, w = self._wall(), self._waited()
        self.reads += 1
        if getattr(a, "t", None) is None:
            a.t, a.w, a.fair, a.owed = now, w, now, 0.0
            return a.fair
        d = now - a.t
        raw = d - max(0.0, w - a.w) - a.owed                 # (the two clocks are read a moment apart: what one read has too much, the next has too little)
        step = max(raw, d / self.most)
        a.owed = min(step - raw, OWED_S)
        a.fair += step
        a.t, a.w = now, w
        return a.fair


CLOCK = Clock()
