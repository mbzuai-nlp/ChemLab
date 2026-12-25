"""(a finding at the NMR rack): HOST2_TENTHS=1 (default 0): where the place a held thing goes to leaves it less than 3 mm of play, the hand's place is told in tenths of a millimetre.

Why: the hand's place at a rack is the place (whole mm) and the hand from the thing's foot (whole mm) added up and rounded once more: three roundings a side.  The NMR rack's upper deck leaves the tube 0.7 to
0.8 mm all round.  Reckoned (not measured): with an arm that errs by nothing the told number is outside a play of 0.7 mm in 40 of 100 cases, with 0.3 mm a side in 50; in tenths in 0 and 7.  In the records
79 of 90 placings there went to the very number told and 37 of the 79 came off.  Only the number of digits changes, and what it is reckoned from (unrounded); no other word."""
from __future__ import annotations

import os

ENV, PLAY_MM = "HOST2_TENTHS", 3.0
LOW_MM, NEAR_MM, DIRS, SIDES = (5, 10, 15, 20, 30, 40, 60, 80), 25.0, 16, 12       # the heights over the seat and the bound of _facts.hole_line; level rays round the axis, so many of them have to meet a wall


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def fine(sess, p_w) -> list:
    """A point (env frame) in the action frame, not rounded (_facts.at gives whole millimetres)."""
    import numpy as np

    from rua.isaac import observe as OB

    T = np.linalg.inv(OB.T_world_base(sess.inner))
    return [float(c) + 0.0 for c in T[:3, :3] @ np.asarray([float(x) for x in p_w]) + T[:3, 3]]


def least(rings) -> float | None:
    """rings: per height the gaps (mm) of the walls near the thing.  The smallest gap of the heights at which a wall stands all round; None: at none."""
    return min((min(near) for near in ([x for x in g if x <= NEAR_MM] for g in rings) if len(near) >= SIDES), default=None)


def ring(sess, axis_w, r, skip) -> list:
    """The gaps (mm) between a wall r (m) from the axis point (env frame) and what stands round it at that height.  From the axis outward: the rays of clearance.measure begin 2 mm outside the wall, which is
    behind a hole's face that is nearer than that."""
    import math

    import numpy as np

    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    p, own, out = np.asarray(axis_w, float) + np.asarray(OB.env_origin(sess.inner), float), CL._skip(sess.inner, skip), []
    for k in range(DIRS):
        a = 2.0 * math.pi * k / DIRS
        hit = CL.first_other(CL._rays(p, (math.cos(a), math.sin(a), 0.0), r + 1e-3 * NEAR_MM), own)
        if hit is not None:
            out.append(1e3 * (float(hit[0]) - r))
    return out


def play(sess, d, rest) -> float | None:
    """The room (mm) between the wall of d and what is round it at the place rest: of the hole its foot is in and of a holder that reaches higher up round it.  Once per place."""
    import numpy as np

    from rua.isaac import clearance as CL

    from . import _facts as F

    kept, key = sess.ctx.setdefault("place_play", {}), tuple(round(float(c), 3) for c in rest)
    if key in kept:
        return kept[key]
    up, r, h, skip = np.array([0.0, 0.0, 1.0]), float(CL.outer_radius(d["spec"])), float(d["h"]), (d["n"], f"{d['n']}_cap")
    rest = np.asarray([float(c) for c in rest])
    zs = [1e-3 * mm for mm in LOW_MM if mm <= 1e3 * h]
    rim = F.holder_top(sess, rest, rest + up * h, r, skip)
    if rim is not None:
        zs.append(rim["z"] - F.at(sess, rest)[2] - 0.0015)
    kept[key] = least([ring(sess, rest + up * z, r, skip) for z in zs])
    return kept[key]


def tight(sess, d, rest) -> bool:
    """Is it told in tenths there?  Never the end of a line: what cannot be measured is told as before."""
    if not on():
        return False
    try:
        g = play(sess, d, rest)
        return g is not None and g < PLAY_MM
    except Exception as exc:  # noqa: BLE001
        print(f"[rua] tenths: not measured: {exc!r}"[:200], flush=True)
        return False


def bases(sess):
    """(the base centre of the thing the step names now, its place's), unrounded in the action frame, where that place is a tight one; else None: the numbers as before."""
    if not on():
        return None
    try:
        from . import _facts as F
        it, tg = F.item(sess, sess.ctx["container"]), sess.inner.scene.target(dict((sess.ctx.get("plan") or {}).get("to")), sess.ctx["container"])
        return (fine(sess, it["base"]), fine(sess, tg.rest_w)) if tight(sess, it, tg.rest_w) else None
    except Exception as exc:  # noqa: BLE001
        print(f"[rua] tenths: not measured: {exc!r}"[:200], flush=True)
        return None


def told(p, k=4) -> str:
    return "[" + ", ".join(f"{float(c) + 0.0:.{k}f}" for c in p) + "]"
