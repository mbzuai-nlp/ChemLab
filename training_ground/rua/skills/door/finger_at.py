"""HOST2_FINGER_AT=1, default 0: where a hand with its index finger straight has room with the end of that finger at the side "free to a finger" (shutfits.under_lines).

The FT-IR's sample lid opens by a finger under its front band: 54 mm wide, 33 mm of room.  The line named the side, its middle and the room, and nowhere stood where the finger's end is: in shape point
a hand's xyz is 86 mm behind it and 29 mm beside it.  By hand on 12-24 (lab 1 campaign k 383): with xyz at the middle's own y the finger met the instrument's body beside the gap, 0 deg, 2 of 2.
Asked like push_room.hand: the body's stands_so (the whole robot at that goal; no way to it is said).  A body whose closing.py has no finger_end: nothing is said."""
from __future__ import annotations

import itertools
import math
import os

import numpy as np

OVER_M = (0.018, 0.024)           # the middle of the finger this far in front of the side: it is 29 mm thick
IN_M = (0.015, 0.008)             # the finger's end this far past the middle of the free strip, as far in as there is room.  No less: with the end just at the middle the part slid off it in the turn, 0 deg,
#                                   3 of 3 (FT-IR's lid 1, the mixer's lid 2, whose strip is 9 mm deep): there nothing is said
LOOKS = 12                        # a hand; 0.3 s each
MOST = 2                          # so many places are named, one a hand


def on() -> bool:
    return os.environ.get("HOST2_FINGER_AT", "0") == "1"


def in_on() -> bool:
    """HOST2_FINGER_IN=1 (found by an earlier check at the Ignite's front flap, k 126 and 234): also how far in from that side's edge nearest to the hand the finger's end is, and how deep the side is: there 12 mm, and 4 of 4 turns round the hinge line
    lost the flap after 0 to 7 deg although the arm goes 77; at the FT-IR's lid 31 mm, 2 of 2 turns took it along to the end."""
    return os.environ.get("HOST2_FINGER_IN", "0") == "1"


def places(sess, c, n, side=None) -> list:
    """[{"hand", "xyz", "fingers", "palm"}] (action frame): the first place a hand has room with the end of its straight finger at the point c of a side whose outward normal is n (scene frame), its palm or its back to the side."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import pose as DP
    from rua.skills.door import push_room as PR

    C, o0 = AF.closing(sess), np.asarray(sess._o0(), float)
    if not hasattr(C, "finger_end") or not hasattr(sess.ad, "stands_so"):
        return []
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    c0 = A(c)
    m = A(np.asarray(c, float) + np.asarray(n, float)) - c0
    t = np.array([1.0, 0.0, 0.0]) - m * float(m[0])                  # fingers forward, as far as the side lets them
    if float(np.linalg.norm(t)) < 0.7:
        return []
    t, out = t / float(np.linalg.norm(t)), []
    S = [float((A(p) - c0) @ t) for p in side] if side is not None and in_on() else []      # the strip along the finger, from its middle
    for h in DP._hands(sess, float(c0[1])):
        tries = ((palm, deep, over) for palm in (m, -m) for deep in IN_M for over in OVER_M)       # (first the hand's back to the side: the other digits hang away from it)
        for palm, deep, over in itertools.islice(tries, LOOKS):
            q = HW.orientation({"fingers": [float(x) for x in t], "palm": [float(x) for x in palm]}, [0.0, 0.0, 0.0, 1.0])
            p = HW.shift([float(x) for x in c0 + t * deep + m * over], q, C.of_hand(C.finger_end(), h), -1.0)
            if sess.ad.stands_so(sess.bs, h, p, HW.rot(q), "point", None)["room"]:
                out.append({"hand": h, "xyz": [round(float(x), 3) for x in p], "fingers": [float(x) for x in t], "palm": [float(x) for x in palm], "in_mm": round(1e3 * deep), **({"past_edge_mm": round(1e3 * (deep - min(S))), "side_mm": round(1e3 * (max(S) - min(S)))} if S else {})})
                break
    return out[:MOST]


def round_on() -> bool:
    """HOST2_FINGER_ROUND=1 (found by an earlier check in run6: the FT-IR's lid 2 of 6 opened, 14 turns each): of a hinged part also how far the arm goes round the hinge line with the finger from that place.
    The holds at the grip say it of themselves (far.held_lines), the finger did not."""
    return os.environ.get("HOST2_FINGER_ROUND", "0") == "1"


def goes(sess, r, m) -> str:
    """'; from there the arm's joints with column and waist go round the hinge line 77 deg toward the asked value (the room not counted)' for a place of places(); m = (P, v, goal).  '' where it is not known."""
    from rua.host2 import hand_words as HW
    from rua.skills.door import far as FAR
    from rua.skills.door import pose as DP

    if not round_on() or m is None or m[0].slide or not hasattr(sess.ad, "follows"):
        return ""
    P, v, goal = m
    q, deg = HW.orientation({"fingers": r["fingers"], "palm": r["palm"]}, [0.0, 0.0, 0.0, 1.0]), math.degrees(goal - v)
    j = sess.ad.comes_so(sess.bs, r["hand"], r["xyz"], HW.rot(q)) if FAR.asked() and hasattr(sess.ad, "comes_so") else None      # (the joints move() itself brings it there with)
    d = sess.ad.follows(sess.bs, r["hand"], r["xyz"], HW.rot(q), *FAR.frame(sess, P), deg, **DP._asked("point", None), **({"q_from": j} if j is not None else {}))
    return "" if d is None else f"; from there the arm's joints with column and waist go round the hinge line {d:.0f} deg toward the asked value (the room not counted)"


def deep_in(r) -> str:
    return "" if r.get("past_edge_mm") is None else f", the finger's end {r['past_edge_mm']} mm in from its edge nearest to the hand, that side being {r['side_mm']} mm deep along the finger"


def said(sess, c, n, m=None, side=None) -> str:
    """The sentence behind the side, '' where none is known.  m = (P, v, goal) of a hinged part: HOST2_FINGER_ROUND."""
    from rua.skills.door import push_room as PR

    if not on():
        return ""
    rows = places(sess, c, n, *([side] if side is not None and in_on() else []))
    return (" A hand in shape point has room with the end of its straight finger there: " + "; ".join(f"the {r['hand']} hand, fingers {PR.word(r['fingers'])}, palm {PR.word(r['palm'])}, that hand's xyz {r['xyz']}{deep_in(r)}{goes(sess, r, m)}" for r in rows) + ".") if rows else ""
