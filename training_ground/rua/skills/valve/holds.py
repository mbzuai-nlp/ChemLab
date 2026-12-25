"""HOST2_WHEEL_HOLDS=1, default 0: how far the arm goes round with a cylinder's wheel in each of the holds that stand clear there, toward the asked side.

The facts name the clear holds; that some of them turn the wheel one way only stood nowhere.  Run4, round 1, the Parr's nitrogen valve: 4 of 4 tries took "right hand, fingers left, palm down" (one of the
two holds clear for a hand as open as it begins); shut 2 of 2 in 5 turns, open 1 of 2 in 53 and 51 calls: from there the joints go 4 deg toward open (7 of 7 refusals), the left hand from the other
side goes the whole way.  Measured on the body's own arm as the line for leaves (HandBody.follows: the turn control's own plans), nothing moves, nothing is advised.  A knob on a level axis
(regulator): 120 deg both ways in every hold, so nothing to say there.  A body without `follows`: no line."""
from __future__ import annotations

import os

import numpy as np

LOOK_DEG = 90.0
BEGIN = "With the hand closed round the wheel in one of these ways, "      # host2/first_text.py puts the line right behind the ways


def on() -> bool:
    return os.environ.get("HOST2_WHEEL_HOLDS", "0") == "1"


def line(sess, centre, seen, opens: bool) -> list:
    """centre: the wheel's middle (action frame); seen: door.facts.fits_at's rows (hand, fingers, palm, grasp point, quaternion, shape, open m); opens: counter-clockwise seen from above."""
    from rua.host2 import hand_words as HW
    from rua.host2 import turn_words as TW
    from rua.skills.door.far import _part

    if not on() or not seen or not hasattr(sess.ad, "follows"):
        return []
    rows, done = [], set()
    for h, f, m, xyz, q, shape, wide in seen:
        if (h, f, m) in done:
            continue
        done.add((h, f, m))
        d = sess.ad.follows(sess.bs, h, xyz, HW.rot(q), np.asarray(centre, float), np.array([0.0, 0.0, 1.0]), LOOK_DEG if opens else -LOOK_DEG)
        if d is None:                                    # the arm does not get there
            continue
        r = sess.ad.stands_so(sess.bs, h, xyz, HW.rot(q), shape, wide) if hasattr(sess.ad, "stands_so") else {"room": True}
        rows.append((float(d) if r["room"] else -1.0, f"{h} hand, fingers {f}, palm {m}: " + (f"{d:.0f} deg" if r["room"] else f"none (the robot's {_part(r['part'])} has no room there)")))
    if not rows:
        return []
    return [BEGIN + f"how far the arm's joints with column and waist go round with it {'counter-clockwise' if opens else 'clockwise'} seen from above{TW.way(opens)} from where the robot stands "
            f"({LOOK_DEG:.0f} deg looked at, nothing in the way counted): " + "; ".join(t for _d, t in sorted(rows, key=lambda r: -r[0])) + "."]
