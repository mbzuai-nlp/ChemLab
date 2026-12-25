"""HOST2_FIT_UPRIGHT=1 (default 0): where the place a held thing goes to is a hole that lets it lean less than 3 deg, "upright" means as upright as that hole wants it, and the turn is told in tenths.

What was wrong (lab 4's NMR rack, by hand 12-23).  A thing that leans less than 3 deg "stands upright" in our texts, and the hand's xyz is told for "turned as now".  The rack's upper deck is 115 mm over the
seat and leaves the 5 mm tube 0.75 mm all round: 0.4 deg.  A tube that hangs 2.3 deg askew in the grip stands 4.6 mm beside that hole when its foot is on its seat.  A turn in whole degrees is off by up to half a degree an
angle, as much as the hole leaves.  A person sees the tube lean against the rack and sets it straight.  Measured facts only: how much it leans, what the hole leaves it, the turn at which it stands upright."""
from __future__ import annotations

import math
import os

ENV, STANDS_DEG, LEAST_DEG = "HOST2_FIT_UPRIGHT", 3.0, 0.3        # LEAST_DEG: what the arm and tenths of a degree can do


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def allowed(rows) -> dict | None:
    """rows: [(height over the place (mm), least gap there (mm))].  The height at which the walls let the thing lean least: {"deg", "over_mm", "play_mm"}; None: nowhere under STANDS_DEG."""
    best = None
    for z, g in rows:
        if z > 0 and g is not None and g >= 0:
            a = math.degrees(math.atan2(g, z))
            if a < STANDS_DEG and (best is None or a < best["deg"]):
                best = {"deg": a, "over_mm": z, "play_mm": g}
    return best


def limit(sess, d, rest) -> dict | None:
    """allowed() of the room at the place rest (env frame) for the thing d, measured once a place."""
    if not on():
        return None
    try:
        import numpy as np

        from rua.isaac import clearance as CL

        from . import _facts as F
        from . import _tenths as TE

        kept, key = sess.ctx.setdefault("place_lean", {}), tuple(round(float(c), 3) for c in rest)
        if key not in kept:
            up, r, h, skip = np.array([0.0, 0.0, 1.0]), float(CL.outer_radius(d["spec"])), float(d["h"]), (d["n"], f"{d['n']}_cap")
            rest = np.asarray([float(c) for c in rest])
            zs = [float(mm) for mm in TE.LOW_MM if mm <= 1e3 * h]
            rim = F.holder_top(sess, rest, rest + up * h, r, skip)
            if rim is not None:
                zs.append(1e3 * (rim["z"] - F.at(sess, rest)[2]) - 1.5)
            kept[key] = allowed([(z, TE.least([TE.ring(sess, rest + up * 1e-3 * z, r, skip)])) for z in zs])
        return kept[key]
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] fit_upright: not measured: {exc!r}"[:200], flush=True)
        return None


def leans(sess, d) -> float:
    """How far the thing leans now (deg), from its ends unrounded (d's own ends are whole millimetres: 0.3 deg of an NMR tube)."""
    from . import _tenths as TE
    a, b = TE.fine(sess, d["base"]), TE.fine(sess, d["top"])
    return math.degrees(math.atan2(math.hypot(b[0] - a[0], b[1] - a[1]), b[2] - a[2]))


def too_much(sess, d, rest) -> dict | None:
    """limit() with "leans" when the thing leans more than the hole at rest lets it (and more than LEAST_DEG)."""
    lim = limit(sess, d, rest)
    if lim is None:
        return None
    try:
        t = leans(sess, d)
    except Exception:  # noqa: BLE001
        return None
    return dict(lim, leans=t) if t > max(LEAST_DEG, lim["deg"]) else None


def turn_now(sess, q, ypr) -> list | None:
    """For the [target] line: [yaw, pitch, roll] in tenths of a degree that set the thing the step names straight for its place, on from the turn ypr (None: from the hand's orientation now, q); None: its place is no
    such hole, or it hangs straight enough as the hand is turned now."""
    try:
        from rua.host2 import hand_words as HW

        from . import _facts as F
        from . import _now as N
        from . import _tenths as TE

        cid = sess.ctx["container"]
        it, rest = F.item(sess, cid), sess.inner.scene.target(dict((sess.ctx.get("plan") or {}).get("to")), cid).rest_w
        if (limit(sess, it, rest) if ypr else too_much(sess, it, rest)) is None:
            return None
        a, b = TE.fine(sess, it["base"]), TE.fine(sess, it["top"])
        ax, A = HW.unit([float(y) - float(x) for x, y in zip(a, b)]), HW.rot(q)
        if ypr:
            B = HW.rot_ypr(*ypr)
            ax, q = HW.mul(B, [sum(A[k][i] * ax[k] for k in range(3)) for i in range(3)]), HW.quat(B)
        return N.upright_at(q, [0.0, 0.0, 0.0], ax, 1)
    except Exception as exc:  # noqa: BLE001 - the line as before
        print(f"[rua] fit_upright: not measured: {exc!r}"[:200], flush=True)
        return None


def words(cid, r) -> str:
    return f" Turned as now {cid} leans {r['leans']:.1f} deg; {r['over_mm']:.0f} mm over its place the opening leaves it {r['play_mm']:.1f} mm to a side, {r['deg']:.1f} deg."
