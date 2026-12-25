"""HOST2_LIES_THERE=1 (default 0; the simulator reads it): a place where the thing lies or slants (a syringe along its port's axis) is told as such.

Water panel k 55, PLGA k 98 (syringes at the chromatograph's port and on the Ignite): "There its axis (base to top) points along [-1, 0, 0]", but "the middle of syringe_2ml_1 standing there is 0.18 m ahead of
the chassis front" was its base (its middle: 0.13 m), and "Free space around syringe_2ml_1 standing there" was measured round a syringe standing upright on the port's mouth, which never happens.
Now: the middle is the one of the thing as it lies there, its highest point too; the room round an upright one is not said where it leans 30 deg or more.  Measured places only."""
from __future__ import annotations

import math
import os

import numpy as np

ENV, SLANT_COS = "HOST2_LIES_THERE", math.cos(math.radians(30.0))


def of(axis, rest, h, r) -> tuple | None:
    """(the middle of the thing at its place, how far its highest point is over its base centre there, is the room round an upright one still said); None: switched off, or the thing has no axis of its own there.
    axis: base to top as it lies there; rest: its base centre there; h, r: its height and radius (m)."""
    if os.environ.get(ENV, "0") != "1" or axis is None:
        return None
    a = np.asarray([float(c) for c in axis], float)
    a = a / float(np.linalg.norm(a))
    return np.asarray(rest, float) + 0.5 * h * a, max(0.0, h * float(a[2])) + r * math.sqrt(max(0.0, 1.0 - float(a[2]) ** 2)), float(a[2]) > SLANT_COS
