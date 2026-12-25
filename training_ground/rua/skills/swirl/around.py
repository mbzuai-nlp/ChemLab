"""(15:28: does the count credit what a hand really made?): RUA_SWIRL_AROUND=1; default 0 = as before.

What was wrong.  The count (judge.py) sums how far the direction of travel turns, and to keep strokes out and back from counting it throws away the arc driven between two strokes straight back when that arc is under
150 deg.  An arm that goes round in arcs with a sharp return of 6 mm and more between them loses real rounds that way: run4 slot 37 k 46 (tube_15ml_2), played again reading by reading: arcs of 101 and 139 deg thrown
away, 1.55 rounds credited, and there is a point the tube went round 3.8 times.  Not the width of the circle: circles of 20 and 30 mm, 4 to 12 points a round, are credited as driven.

What counts besides.  A thing has gone round when there is a point it went round: the angle in which it is seen from that point, summed with its sign, is 2 full turns and it never came nearer than 5 mm to the
point meanwhile (half the 10 mm the path has to span).  Every point of a 3 mm lattice round the path is asked.  A stroke out and back gives back the angle it made, in however many directions; so does an arc driven
to and fro; of a figure of eight, which goes round a point in each half, once this way and once that, the rounds the other way are taken off; an arc with a cut straight back to its start IS a way round.  The larger of the two counts is the number of rounds: this one does not
follow a swirl that wanders along the bench, the other one does.  Only whole rounds of it are told and paid (a straight carry is seen turning by nearly half a round from a point beside it): 0, 1, 2.
What is asked stays: 2 rounds, 10 mm both ways, under 20 deg, in the hand."""
from __future__ import annotations

import math
import os

ENV = "RUA_SWIRL_AROUND"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


class Around:
    NEAR_MM = 5.0              # half of what the path has to span (SwirlWatch.SPAN_MIN_MM)
    PITCH_MM = 3.0
    TILE = 20                  # points a side: tiles of 60 mm; those up to two tiles from where the thing is are kept
    STEP_MM = 1.0              # less is no movement
    GAP_MM = 6.0               # moved more than this while no hand carried it: what was summed before is over

    def __init__(self):
        self.last = None
        self.gap = False
        self.at = self.sum = None
        self.tiles = {}
        self.best = 0

    def lost(self):
        """No hand carries it now, or it leans too far to count."""
        self.gap = True

    def _lattice(self, x, y):
        """The points asked: the tiles round (x, y); a new one starts at 0, one far behind is given up."""
        import numpy as np

        w = self.TILE * self.PITCH_MM
        i, j = math.floor(x / w), math.floor(y / w)
        want = [(i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        if all(k in self.tiles for k in want):
            return
        n = self.TILE ** 2
        old = {k: self.sum[s * n:(s + 1) * n] for k, s in self.tiles.items()}
        keep = [k for k in old if max(abs(k[0] - i), abs(k[1] - j)) <= 2]
        keep += [k for k in want if k not in old]
        g = (np.arange(self.TILE) + 0.5) * self.PITCH_MM
        gx, gy = (a.ravel() for a in np.meshgrid(g, g))
        self.at = np.concatenate([np.stack([gx + k[0] * w, gy + k[1] * w], 1) for k in keep])
        self.sum = np.concatenate([old.get(k, np.zeros(n)) for k in keep])
        self.tiles = {k: s for s, k in enumerate(keep)}

    def put(self, x_mm: float, y_mm: float):
        import numpy as np

        p = (float(x_mm), float(y_mm))
        if self.gap:
            self.gap = False
            if self.last is not None and math.dist(p, self.last) > self.GAP_MM and self.sum is not None:
                self.sum[:] = 0.0
            self.last = None
        if self.last is None:
            self.last = p
            return
        dx, dy = p[0] - self.last[0], p[1] - self.last[1]
        l2 = dx * dx + dy * dy
        if l2 < self.STEP_MM ** 2:
            return
        self._lattice(*p)
        ux, uy = self.last[0] - self.at[:, 0], self.last[1] - self.at[:, 1]
        vx, vy = p[0] - self.at[:, 0], p[1] - self.at[:, 1]
        t = np.clip(-(ux * dx + uy * dy) / l2, 0.0, 1.0)
        self.sum += np.degrees(np.arctan2(ux * vy - uy * vx, ux * vx + uy * vy))
        self.sum[(ux + t * dx) ** 2 + (uy + t * dy) ** 2 < self.NEAR_MM ** 2] = 0.0
        self.last = p
        self.best = max(self.best, abs(int(self.sum.max() / 360.0) - int(-self.sum.min() / 360.0)))

    def rounds(self) -> int:
        """The most whole rounds one way, less those the other way, that it had made at any time."""
        return self.best
