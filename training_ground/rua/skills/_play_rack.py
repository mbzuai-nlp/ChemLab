"""HOST2_PLAY_RACK=1 (default 0; matters with HOST2_PLACE_PLAY=1): a place inside a holder's rim has no more play than the rim's opening leaves.

Why.  HOST2_PLACE_PLAY looks for a hand's place up to 16 mm beside a place that allows 20 mm, "a hole or a rack left out".  The hole is looked for from the floor up (_facts.hole_line, first 5 mm over it);
the 15 mL tubes' rack of lab 2 (quant_rack) has its plates higher, so it passed for an open pad: "qtube15_2 then stands upright in it, its base centre 12 mm beside and 4 mm above that point", while the
same text says "the opening leaves 2 mm".  run5, rounds 1 to 20: told in 6 starts, 0 done (the tube meets the rack and tips in the hand); at the balance's pan the same sentence is right, 18 of 18 done.
A holder ends below the thing's top (run5, first texts of 264 starts at eleven holders: rim 51 to 120 mm over the place, things 104 to 308 mm tall); the balance's top frame, which the same reading takes for a
holder of the 1 l waste jar ("the opening leaves 2 mm"), ends 217 mm over the pan, the jar is 188 mm tall: it is no opening, and 16 of 16 were done beside the point there.
Read where rack_line reads it: holder_top (what reaches over the thing's foot all round) and the gaps to that holder at its rim.  A fact of the bodies, no judge, no advice."""
from __future__ import annotations

import os

import numpy as np

SEEN_M = 0.025                  # a wall farther off than this at the rim's height is no opening the thing stands in (rack_line's own number)


def on() -> bool:
    return os.environ.get("HOST2_PLAY_RACK", "0") == "1"


def room_m(sess, d, rest) -> float | None:
    """What the opening of the holder round this place leaves on the narrow side of the thing's wall (m); None: no holder reaches round it, or it stands farther off."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB
    from rua.skills import _facts as F

    rest, r, skip = np.asarray(rest, float), CL.outer_radius(d["spec"]), (d["n"], f"{d['n']}_cap")
    top = rest + np.array([0.0, 0.0, float(d["h"])])
    rim = F.holder_top(sess, rest, top, r, skip)
    if rim is None:
        return None
    over = float(rim["z"]) - float(F.at(sess, rest)[2])
    if over >= float(d["h"]):
        return None                      # it ends over the thing's top: a housing round the place (the balance's top frame), nothing the thing is let down into
    m = CL.measure(sess.inner, OB.T_world_base(sess.inner), top, np.array([0.0, 0.0, 1.0]), r, rest + np.array([0.0, 0.0, over - 0.0015]), skip_names=skip)
    gaps = [float(x[0]) for _n, x in m["side"] if x is not None and str(x[1]).split("/")[0] == rim["name"] and float(x[0]) <= 1e3 * SEEN_M]
    return max(0.0, 1e-3 * min(gaps)) if len(gaps) >= 4 else None


def play(sess, d, rest, side) -> float:
    """side (m) as open_side would give it, no more than the rim's opening leaves"""
    if not on() or getattr(getattr(sess, "tongs", None), "TX", None) is not None:       # a furnace's slot: a floor between walls, no opening; HOST2_PLAY_FURNACE has its play as before
        return float(side)
    from rua.skills import _place_play as PP

    if not PP.LEAST_M <= float(side) < PP.FROM_M:                 # only the places HOST2_PLACE_PLAY looks at; from 30 mm on the old look, as before
        return float(side)
    try:
        g = room_m(sess, d, rest)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] play_rack: not asked: {exc!r}"[:300], flush=True)
        return float(side)
    return float(side) if g is None else min(float(side), g)
