"""HOST2_OPENS_SURE=1 (default 0): "there it does not stand clear in the shape .., however far open" is said only when the look that refuses a move says so too.

Why.  A move whose goal is refused with the hand open (goal_inside) is answered with the shapes in which the hand would stand clear there.  That was looked up by HandBody.openings: ONE posture of arm
and trunk for the pose, found from where they stand at that moment, and the hand and wrist of that posture against the room.  From another posture the wrist lies otherwise.  The look that refuses the
move itself (HandBody.would, asked for the goal alone by stands_so) goes through several postures.
Lab 2, the 50 mL tube on the balance pan (k 19): asked before the first move, both say that tip (50 mm) and pinch (40 to 75 mm) stand clear at the cap, fingers forward-down; after the refused move of
the open hand, trunk turned 67 deg and leaning 30, the first look finds none and the text said "it does not stand clear in the shape power or pinch or tip or nip, however far open".  By hand the tip went
there and closed on the cap 4 of 4.  In run5 (rounds 1 to 21) the sentence was said in 1,400 own steps.

stands_so alone is not enough: close to its goal a move may go straight on until it touches, and so a tip 14 mm inside the bench was "free" (k 33, 3 of 3 refused by hand).  So the hand by itself is
looked at first, strictly, at the pose (stand_look: no arm asked), and stands_so only where that is clear.

Only where the first look found nothing at all in the turn asked for; about 0.2 s an opening, at most 12 openings."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_OPENS_SURE"


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def look(ad, bs, hand, places, r) -> dict:
    """places {shape: (xyz, R)} of the hand frame, r = openings()' answer for them (nothing in any): the same answer by stands_so, or r where that one finds nothing either or this body has no such look."""
    ask, alone = getattr(ad, "stands_so", None), getattr(ad, "stand_look", None)
    if not on() or ask is None or alone is None or r is None or any(r.values()):
        return r
    out = {}
    for s, (xyz, R) in places.items():
        out[s] = []
        for mm in ad.TRIED_MM.get(s, ()):
            eye = alone(bs, hand, s, 1e-3 * mm)
            if eye is not None and bool(eye.hand(np.asarray(xyz, float)[None], [R])[0]) and (ask(bs, hand, xyz, R, s, 1e-3 * mm) or {}).get("room"):
                out[s].append(1e-3 * mm)
    return out if any(out.values()) else r
