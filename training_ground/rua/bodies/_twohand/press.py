"""press.py (HOST2_PRESS_ANGLE=1): how far the thumb and the fingers that hold a thing press from straight against each other.

Measured, nothing worked out: the hand's own contact forces on the thing (the normal forces PhysX reports, the vectors `gripped` is judged by), thumb against the sum of the fingers.
0 deg = straight against each other; what is left over is carried by friction alone.  Asked for right after a hand has closed; only in the shapes that hold between fingertips (in "power" the
palm presses too)."""
from __future__ import annotations

import math
import os

SHAPES = ("tip", "nip", "pinch", "tripod", "lateral")


def on() -> bool:
    return os.environ.get("HOST2_PRESS_ANGLE", "0") == "1"


def off_deg(thumb, fingers) -> float | None:
    """thumb: the force vector of the thumb on the thing; fingers: those of the fingers that press on it (one frame, N).  None when a side does not press."""
    f = [sum(float(v[i]) for v in fingers) for i in range(3)] if fingers else [0.0, 0.0, 0.0]
    t = [float(v) for v in thumb]
    a, b = math.sqrt(sum(v * v for v in t)), math.sqrt(sum(v * v for v in f))
    if a < 1e-6 or b < 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, -sum(x * y for x, y in zip(t, f)) / (a * b)))))


def outcome(shape, forces, least_n) -> dict:
    """{} or {"press_off_deg": N, "press_by": [fingers]} for the outcome of a closing.  forces: {finger: vector on the gripped thing}; a finger under `least_n` N does not press."""
    if not on() or shape not in SHAPES or not forces:
        return {}
    by = [f for f, v in forces.items() if f != "thumb" and math.sqrt(sum(float(x) ** 2 for x in v)) >= least_n]
    n = off_deg(forces["thumb"], [forces[f] for f in by]) if by and "thumb" in forces else None
    return {} if n is None else {"press_off_deg": int(round(n)), "press_by": by}


def words(out) -> str:
    """The reply's words: the number, nothing about what to do with it."""
    n, by = out.get("press_off_deg"), out.get("press_by") or []
    if n is None or not by:
        return ""
    who = f"{by[0]} finger" if len(by) == 1 else ", ".join(by[:-1]) + f" and {by[-1]} fingers"
    return f"; the thumb and the {who} press {n} deg from straight against each other"
