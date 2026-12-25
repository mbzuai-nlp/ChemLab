"""(HOST2_AUTOSORB_PORT_TRUE=1: the text alone; or HOST2_AUTOSORB_PORT_FIT=1: with the fit's own words; else no line): the gas sorption analyser's port in the holder's own numbers.  The place line gives the
lab's location rule (40 mm, 25 mm, 15 deg at the base); the port itself takes a cell only by its TOP: 5 mm beside the port's axis, 8 mm under to 12 mm over
the port's point, 10 deg (the build's occupant_follow / hang_judge, read here, not copied).  A cell let go at the place line's numbers fell (18 of 25 refusals
in the records of 12-23 with the mouth 5 to 13 mm off and the base inside)."""
from __future__ import annotations

import numpy as np


def line(sess, t, cid, d, rest, at) -> str | None:
    """One sentence for a place step whose target is one of the analyser's ports; None otherwise.  at(sess, point): the wording of a point."""
    from rua.host2 import cell_fit as CF

    loc = getattr(t, "world_loc", None) or {}
    if loc.get("instrument") != CF.IID:
        return None
    info = CF.seat_now(d["n"], getattr(sess, "inner", None))
    if not info or not info["seats"]:
        return None
    h = float(d["h"])
    rest = np.asarray([float(c) for c in rest], float)
    seats = [(float(np.linalg.norm(np.asarray(s["point"], float) - h * np.asarray(s["up"], float) - rest)), s) for s in info["seats"]]
    far, s = min(seats, key=lambda q: q[0])
    if far > 0.06:
        return None
    top, up = np.asarray(s["point"], float), np.asarray(s["up"], float)
    where = f"its top at {at(sess, top)} (its base centre then at {at(sess, top - h * up)}), no more than {1e3 * s['across_m']:.0f} mm beside the port's axis, no more than " \
            f"{1e3 * s['down_m']:.0f} mm under or {1e3 * s['up_m']:.0f} mm over that point, tilted less than {s['tilt_deg']:.0f} deg."
    if not CF.on():                                               # the text alone: the port as built
        return f"The port takes {cid} only by its top, and only once no hand holds it: {where} Let go anywhere else it is not in the port."
    return (f"The port takes {cid} only by its top: {where} A cell that stands still there for {info['still_s']:g} s is taken by the port (the fit of its seal) while the hand still "
            "holds it, and goes on hanging when that hand lets go; a later grip takes it out again. Let go anywhere else it is not in the port.")
