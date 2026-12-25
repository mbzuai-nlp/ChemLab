"""HOST2_OVER_EDGE=1, default 0: a leaf on a lying hinge that stands open and is asked shut: where an open hand has room over its free edge, thumb on one side, fingers on the other, and how far it goes
round the hinge line from there.

The mixer's block (PLGA, seven steps shut, 1 of 6 by the trained model in the exam of 12-24): the text named the grip only.  A hand at the grip comes from the front, its forearm ends at the instrument's front after 15 to
50 of 77 deg, and a hand that lets go there raises the block again.  Over the block there are 28 cm of free air (its lid stands upright behind it, as the maker's pictures show it), and nothing said that a hand has
room there.  By hand, 12-24: the open hand from above and round the hinge line with it: 77 deg to 0 in two or three answers.  Asked like finger_at.places: the body's stands_so, and its follows."""
from __future__ import annotations

import itertools
import math
import os

import numpy as np

OPEN_DEG = 20.0                       # it stands open by this and more
PAST_M = (-0.045, -0.060, -0.075)     # the grip point of the open hand so far past the free edge (its fingers reach some 9 cm past that point): as deep as there is room
BESIDE_M = (0.0, 0.015, -0.015)       # and so far toward the outer (+) or inner side
SAME_COS = math.cos(math.radians(25.0))


def on() -> bool:
    return os.environ.get("HOST2_OVER_EDGE", "0") == "1"


def _near_axis(d):
    """The direction of the room's axes nearest to d where it is within 25 deg of it, else d."""
    d = np.asarray(d, float) / float(np.linalg.norm(d))
    k = int(np.argmax(np.abs(d)))
    return np.eye(3)[k] * math.copysign(1.0, d[k]) if abs(d[k]) >= SAME_COS else d


def places(sess, P, v, goal) -> list:
    """[{"hand", "xyz", "fingers", "palm", "deg"}] (action frame), at most one a hand; deg: how far round toward the asked value from there, None: not known."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR
    from rua.skills.door import pose as DP

    if P.slide or abs(float(P.axis[2])) > 0.5 or (goal - v) * P.opening(v) >= 0.0 or math.degrees(abs(v - P.shut)) < OPEN_DEG:
        return []
    C, pts = AF.closing(sess), AF.shape_points(sess)
    if C is None or not pts or "open" not in pts or not hasattr(sess.ad, "stands_so"):
        return []
    o0 = np.asarray(sess._o0(), float)
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    c = P.leaf(v)[0]
    e, (hinge, k) = A(DF.free_edge(P, v)), FAR.frame(sess, P)
    g = P.boxes(v)[P.grip_i][0] if getattr(P, "grip_i", None) is not None else DF.free_edge(P, v)
    r = A(g) - hinge
    if float(np.linalg.norm(r - k * float(r @ k))) < AF.ON_HINGE_M:    # a bar that turns about its own middle (parr_4591's vent handle, k 222) has no free edge and no outer side,
        return []                                                    # and thumb and fingers came to lie on the two faces its turn does not move
    e = e + k * float((A(g) - e) @ k)                                # beside the middle of its grip, not of the leaf
    n = A(c + DF.outward(P, v)) - A(c)                               # out of its outer side
    up = e - hinge - k * float((e - hinge) @ k)
    f, m = _near_axis(-up), _near_axis(-n)                           # fingers from the edge toward the hinge, on the outer side, the palm to the leaf
    if abs(float(f @ m)) > 0.3:
        return []
    u, out, deg = up / float(np.linalg.norm(up)), [], math.degrees(goal - v)
    q = HW.orientation({"fingers": [float(x) for x in f], "palm": [float(x) for x in m]}, [0.0, 0.0, 0.0, 1.0])
    for h in DP._hands(sess, float(e[1])):
        for past, side in itertools.product(PAST_M, BESIDE_M):
            x = HW.shift([float(t) for t in e - u * past + n * side], q, C.of_hand(pts["open"], h), -1.0)
            if sess.ad.stands_so(sess.bs, h, x, HW.rot(q), "open", None)["room"]:
                d = sess.ad.follows(sess.bs, h, x, HW.rot(q), hinge, k, deg, **DP._asked("open", None)) if hasattr(sess.ad, "follows") else None
                out.append({"hand": h, "xyz": [round(float(t), 3) for t in e - u * past + n * side], "fingers": f, "palm": m, "deg": d})
                break
    return out


def lines(sess, P, v, goal) -> list:
    from rua.skills.door import push_room as PR

    R = places(sess, P, v, goal) if on() else []
    if not R:
        return []
    return [f"Over the leaf's free edge an open hand has room, its fingers on the outer side, its thumb on the inner side: fingers {PR.word(R[0]['fingers'])}, palm {PR.word(R[0]['palm'])}, that hand's xyz "
            + ", ".join(f"{r['xyz']} ({r['hand']} hand" + ("" if r["deg"] is None else f"; from there the arm's joints with column and waist go round the hinge line {r['deg']:.0f} deg toward the asked value, the room not counted") + ")"
                        for r in R) + "."]
