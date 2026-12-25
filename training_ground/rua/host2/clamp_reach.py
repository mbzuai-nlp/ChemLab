"""HOST2_CLAMP_TRUE=1 (default 0; with HOST2_TRUE_SEATS=1): a bench clamp's place is told and judged by what the clamp takes hold of.

Why.  The clamps of labs 4 and 1 (hood_clamp, bench_clamp) close on what a hand brings while the hand still has it: once its base is within 10 mm of the seat's axis and 10 mm of its height and it
leans less than 10 deg (the build's executor._dclamp_step and labware_clamp.ClampHold).  Further off the jaws stay open.  The text gave the lab's one number for every place, 40 mm, 25 mm, 15 deg,
the [target] line said "24 mm sideways (asked: at most 40)", the reward paid .8 for a tube held there: the policy let go, the tube fell.  run4 and next_g5's rehearsal: NMR tubes let go 11 to 24 mm
off 0 of 4 stayed, let go within 3 mm of the axis, the clamp shut on them, 58 of 58 (run4).

Only for a thing that does not stand by itself (an NMR tube, a centrifuge tube).  A vial let go upright beside the seat stays standing, and when the step ends the jaws come together and bring it to the
middle (the build's clamp_centre.py, up to 20 mm across the jaws): run4's 20 mL vial, let go 11 to 16 mm off, was done 3 of 3 and goes on as it was.

The numbers are read from the clamp's own class, none stands here.  true_seat.limits() asks seat(); so the judge, the first message, the [target] line and the reward have the one number.  Only ever
smaller than the lab's.  line() is the first message's sentence on the clamp.  Not readable: the lab's numbers, as before."""
from __future__ import annotations

import inspect
import math
import os

ENV = "HOST2_CLAMP_TRUE"
SAME_M = 0.002                             # the clamp's seat and the place's point further apart than this: not this clamp's place, the location rule stays (as true_seat.py)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def take() -> dict:
    """From how near a clamp takes hold: {"side", "up" (m), "lean" (deg)}, the defaults of the build's ClampHold, which every clamp of the scene is made with."""
    from matterix_tasks.chemlab_embodied import labware_clamp as LC

    p = inspect.signature(LC.ClampHold.__init__).parameters
    return {"side": float(p["capture_m"].default), "up": float(p["capture_z_m"].default), "lean": float(p["capture_tilt_deg"].default)}


def seat_w(inner, name, spec) -> list:
    """Where the base of a clamped thing stands (the env's frame), from the clamp as it stands now."""
    d, e = inner.env.scene[name].data, int(getattr(inner, "env_index", 0))
    v = lambda a: [float(c) for c in getattr(a, "torch", a)[e]]                      # noqa: E731
    p, (x, y, z, w), s, o = v(d.root_link_pos_w), v(d.root_link_quat_w), [float(c) for c in spec["seat_local"]], [float(c) for c in inner.env.scene.env_origins[e]]
    t = [2 * (y * s[2] - z * s[1]), 2 * (z * s[0] - x * s[2]), 2 * (x * s[1] - y * s[0])]
    r = [s[0] + w * t[0] + y * t[2] - z * t[1], s[1] + w * t[1] + z * t[0] - x * t[2], s[2] + w * t[2] + x * t[1] - y * t[0]]
    return [p[i] + r[i] - o[i] for i in range(3)]


def stands(inner, n) -> bool:
    """Does thing n stand on its own foot (the catalogue's word, as the build asks it: executor._stands)?"""
    from matterix_tasks.chemlab_embodied import crosswalk as X

    return X.asset_spec(inner.scene.assets[n]).get("stands_upright") is not False


def seat(inner, n, t) -> dict | None:
    """The clamp's own limits for thing n at target t, as true_seat.limits() gives them; None: no such clamp there (the clamp on a stand over a hot plate is left as it is), a thing that stands by itself, or the clamp's seat is another point than the place's."""
    if not on() or getattr(t, "kind", None) != "clamp" or stands(inner, n):
        return None
    spec = inner.scene.clamp_specs().get(t.scene_obj)
    if spec is None or not spec.get("place") or math.dist(seat_w(inner, t.scene_obj, spec), [float(c) for c in t.rest_w]) >= SAME_M:
        return None
    return dict(take(), why=None)


def line(inner, n, t, cid) -> str | None:
    """The first message on the place; None: as it was."""
    from rua.host2 import true_seat as TS

    q = seat(inner, n, t) if TS.on() else None
    if q is None:
        return None
    return (f"This place is a clamp: its jaws close on {cid} by themselves while the hand still holds it, once its base centre is within {1e3 * q['side']:.0f} mm sideways and "
            f"{1e3 * q['up']:.0f} mm in height of that point and it leans less than {q['lean']:.0f} deg; further off they stay open.")
