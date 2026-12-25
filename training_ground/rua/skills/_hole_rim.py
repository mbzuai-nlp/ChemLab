"""HOST2_HOLE_RIM=1 (default 0): a place that is a hole says where its rim is; and where a holder reaches higher up round it, _facts.rack_line is said as well.

1. hole_line looks at 5, 10, 15, 20 .. mm: the GC tray's pocket, 13 mm deep (an estimate, rua/host2/gc_sampler.py), is "at least 10 mm deep"; and where the hand is not clear at the point itself the text
   offers "its base centre 10 mm above that point", which is still under the rim.
2. rack_line (the NMR rack's upper deck, 117 mm over the place, and how much room its opening leaves) is asked only where hole_line is silent.  HOST2_RACK_WELLS put a 6 mm well under each tube, hole_line speaks
   of that, and the deck's line was gone: in 45 of 45 first messages of run2 from round 20, in 0 of 45 of run3 and the pair test.  Done 18 of 45 with it, 19 of 45 without: no gain is shown.
Heights only, read from the room by the rays those lines cast; nothing is advised."""
from __future__ import annotations

import os

ENV, STEP_MM, NEAR_MM, SIDES, OVER_MM = "HOST2_HOLE_RIM", 2, 25.0, 6, 5.0      # NEAR_MM, SIDES: hole_line's own bounds for a wall all round; OVER_MM: a holder this much higher than the rim is something else


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def rim_mm(walls, top_mm: int) -> int | None:
    """walls(mm) -> the gaps (mm) of the walls near the thing that high over the place.  The greatest height to which a wall stands all round without a break, to 1 mm; None: none does at 1 mm, or it goes on to top_mm."""
    ring = lambda mm: sum(x <= NEAR_MM for x in walls(mm)) >= SIDES                 # noqa: E731
    if not ring(1):
        return None
    last = 1
    for mm in range(1 + STEP_MM, int(top_mm), STEP_MM):
        if not ring(mm):
            return mm - 1 if ring(mm - 1) else last
        last = mm
    return None


def of(sess, rest, r, h, skip) -> int | None:
    """rim_mm() of the room at the place rest (world, env-local) for an upright thing of radius r and height h (m)."""
    import numpy as np

    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    up, T, rest = np.array([0.0, 0.0, 1.0]), OB.T_world_base(sess.inner), np.asarray([float(c) for c in rest])
    return rim_mm(lambda mm: [x[0] for _n, x in CL.measure(sess.inner, T, rest + up * h, up, r, rest + up * 1e-3 * mm, skip_names=skip)["side"] if x is not None], int(1e3 * h))


def words(rim, z) -> str:
    """Behind hole_line's sentence.  z(mm) -> the height that far over the place, in the frame the text uses."""
    return "" if rim is None else f" Its rim is {rim} mm over the place (z {z(rim):.3f})."


def beside_rim(rim, up_mm: float) -> str:
    """Behind the height at which the hand stands clear: where the thing's foot is then against the rim."""
    if rim is None:
        return ""
    d = round(up_mm - rim)
    return f"; its base is then {'level with' if d == 0 else f'{abs(d)} mm ' + ('above' if d > 0 else 'below')} the rim of the hole"
