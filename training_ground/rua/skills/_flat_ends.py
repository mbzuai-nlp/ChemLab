"""(HOST2_FLAT_ENDS=1, default 0; needs HOST2_FLAT_FACT): where the ends of thumb and finger are when a hand closes on a flat plate.

The line of lowest heights asks whether the GRIP POINT gets 2 mm under a thing's top.  In a plate 2 mm thick no height is that, and the line named nip alone ("nip 0.919 (tip 0.928, pinch 0.940: not below
its top)").  run5 and run6 closed nip on the XRD sample plate first in 15 of 29 tries; a nip's finger end closes 4 to 9 mm ABOVE its grip point, on the plate's face.  By hand
(slot 68, run6's code, 47 tries): inside the heights this line names 10 of 10, close to them 8 of 9, in what it leaves out 0 of 17.
Second: a hand with the palm down closes along the line its fingers point.  The plate in its tray lies with its 50 mm along the fingers, and the line said "wider than its 35 mm".

All of it is reckoned from the body's own closing shapes and the plate's sides; one number, UNDER_M, is taken from these tries; no advice, no word on whether a hold lasts.  A body without these tables: None, the line as it was."""
from __future__ import annotations

import math
import os

THICK_M = 0.004                                     # a plate up to here: the grip point is never "in" it
WAYS = (("palm down level", 0.0), ("with pitch_deg 15", 15.0), ("with pitch_deg 45", 45.0))
HOLDS_M = 0.005                                     # the two fingers of pinch and power each want this much of the edge (35 mm edge, 2 mm for each: 0 of 3 by hand, pushed or turned)
SHAPES = ("tip", "nip", "pinch", "power")
WIDER_M, REACHED_M = 0.003, 0.002                   # as in _facts.low_line
UNDER_M = 0.005                                     # a digit's end is round: only this far above its lowest point is its side upright, and on the edge of the plate it pushes level (by hand 6 mm came up, 4 mm did not)
ALONG, ACROSS = 0.94, 0.34                          # the long side's share along the fingers: 20 deg off the one or the other


def on() -> bool:
    return (os.environ.get("HOST2_FLAT_ENDS") or "0") not in ("0", "")


def span(C, shape, pitch, wide, zs, z1) -> tuple | None:
    """(lowest, highest) z of the grip point at which the open hand is clear and, closed on `wide` m, all holding digits' ends stand beside the plate, UNDER_M or more under its upper face z1, and over zs. None: at no height."""
    import numpy as np

    if C.S.SHAPES[shape]["aperture"][0][1] < wide:
        return None
    R, g = np.asarray(C._rot(pitch, 0.0)), np.asarray(C._open_points(shape)[1])
    lowest = min(float((R @ (np.asarray(v) - g))[2]) - C.FINGER_END_M[f] for t in (0.0, 0.2, 0.4, 0.6, C.CLOSES_TO) for f, v in C._open_points(shape, t)[0].items())      # as closing.low_table
    face = (-float(g[2]) - C.FINGER_FACE_M) / math.cos(math.radians(pitch)) - 0.5 * wide * math.tan(math.radians(pitch))       # closing.under_top, for any angle
    P = C._open_points(shape, C.S.aperture_to_t(shape, wide))[0]
    ends = [float((R @ (np.asarray(P[f]) - g))[2]) for f in ("thumb",) + tuple(C.S.OPPOSING.get(shape, ("index", "middle")))]
    lo, hi = max(zs - lowest, z1 - face) + REACHED_M, z1 - UNDER_M - max(ends)
    return (lo, hi) if lo <= hi else None


def _side(C, w, edge, zs, z1) -> str:
    """The heights for a hand that closes on w m of the plate; edge: how long the edge is that its digits press on."""
    gap = float(getattr(C, "FINGER_GAP_M", 0.0))
    two = [k for k in SHAPES if len(C.S.OPPOSING.get(k, ("index", "middle"))) > 1 and edge < gap + 2 * HOLDS_M]
    small = [k for k in SHAPES if k not in two and C.S.SHAPES[k]["aperture"][0][1] < w]
    left = [k for k in SHAPES if k not in two + small]
    rows, some = [], set()
    for name, p in WAYS:
        v = {k: span(C, k, p, w, zs, z1) for k in left}
        some |= {k for k, q in v.items() if q}
        yes = ", ".join(f"{k} {q[0]:.3f} to {q[1]:.3f}" for k, q in v.items() if q)
        rows.append(f"{name}: {yes or 'none'}")
    s = "; ".join(rows)
    tight = [f"{k} opens {1e3 * C.S.SHAPES[k]['aperture'][0][1]:.0f} mm" for k in left if C.S.SHAPES[k]["aperture"][0][1] < w + WIDER_M]
    never = [k for k in left if k not in some]
    why = tight + ([f"{' and '.join(never)} at no height"] if never else []) + ([f"{' and '.join(small)} not so wide"] if small else []) + ([f"the two fingers of {' and '.join(two)} stand {1e3 * gap:.0f} mm apart, the edge there is {1e3 * edge:.0f} mm long"] if two else [])
    return s + (f" ({'; '.join(why)})" if why else "")


def words(C, cid, sides, along, zs, z0, z1) -> str:
    """The line.  sides: (long, short) in m; along: the long side's share along the fingers of a hand that points forward, 0 to 1."""
    a, b = sides
    s = (f"{cid} and the hand's shapes: it is {1e3 * (z1 - z0):.0f} mm thick (z {z0:.3f} to {z1:.3f}), what stands round it ends at z {zs:.3f}. With the palm down a hand closes along the line its fingers point. "
         f"Heights of the grip point at which, closed on it, the ends of thumb and finger both reach {1e3 * UNDER_M:.0f} mm or more below its upper face and stay over z {zs:.3f}: ")
    on_long, on_short = _side(C, a, b, zs, z1), _side(C, b, a, zs, z1)
    if along >= ALONG:
        return s + f"with the fingers forward, on its {1e3 * a:.0f} mm: {on_long}. With the fingers left or right, on its {1e3 * b:.0f} mm: {on_short}."
    if along <= ACROSS:
        return s + f"with the fingers forward, on its {1e3 * b:.0f} mm: {on_short}. With the fingers left or right, on its {1e3 * a:.0f} mm: {on_long}."
    deg = math.degrees(math.acos(min(1.0, along)))
    return s + f"on its {1e3 * b:.0f} mm: {on_short}. On its {1e3 * a:.0f} mm: {on_long}. It lies turned: its {1e3 * a:.0f} mm side is {deg:.0f} deg off the fingers of a hand that points forward."


def line(sess, cid, d, C, zs, z0, z1) -> str | None:
    """In place of the lowest heights; None: the switch off, no flat plate, or a body without the tables."""
    if not on() or not all(hasattr(C, k) for k in ("_open_points", "_rot", "FINGER_END_M", "FINGER_FACE_M", "CLOSES_TO", "S")):
        return None
    from . import _facts as F, _flat as FL

    q = FL.sides(sess, d)
    if q is None or q[2] > THICK_M or d.get("holder"):
        return None
    return words(C, cid, q[:2], abs(F.way(sess, q[3])[0]), zs, z0, z1)
