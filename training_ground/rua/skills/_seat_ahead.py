"""HOST2_SEAT_AHEAD=1 (default 0; needs HOST2_RARE_FACTS=1): connect, no tube end in a hand yet: where the hand that takes one has its nut on the port.

The [target] line names that place once the tube end is held (_rare.now_connect); the first message named the port point only.  Run4, connect begun with the open hand at the tube, to round 8: 3 of 8 done,
and those 3 closed first and read the place; 4 of the other 5 sent the hand itself towards the port point, turned as it was, in the call in which they closed: the tube came there upright and fell.
Now: for each hand the turn it would take the tube end with (as it is now when it stands at one, else the first of _tube_ways), carried over: the tube along the port's line, the nut's face on the port
point; the turn about that line is the least one in which the open hand has room there and its arm gets there (HandBody.openings).  Facts only: measured places; what to do is not said."""
from __future__ import annotations

import math
import os

import numpy as np

ENV, SHAPE, AT_M, ROUND = "HOST2_SEAT_AHEAD", "nip", 0.005, (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def about(u, deg) -> np.ndarray:
    u, t = np.asarray(u, float) / np.linalg.norm(u), math.radians(deg)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * K @ K


def onto(a, b) -> np.ndarray:
    """The rotation that brings direction a onto direction b the short way."""
    a, b = (np.asarray(v, float) / np.linalg.norm(v) for v in (a, b))
    u, c = np.cross(a, b), float(np.clip(a @ b, -1.0, 1.0))
    if np.linalg.norm(u) < 1e-6:
        return np.eye(3) if c > 0 else about(np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0]), 180.0)
    return about(u, math.degrees(math.acos(c)))


def place(sess, h, q, axis, port, out, off_m) -> tuple | None:
    """(xyz, ypr) of hand h, turned q (xyzw) round a tube along `axis` with its grip point off_m from the nut's face, once the nut's face is on `port` and the tube along `out` (frame of the calls); None: no room there, or out of reach."""
    from rua.host2 import hand_words as HW

    from . import _facts as F
    from . import _tube_ways as TW

    C, pts = F.closing(sess), F.shape_points(sess)
    out = np.asarray(out, float) / np.linalg.norm(out)
    x, R = (np.asarray(port, float) + off_m * out).tolist(), onto(axis, out) @ np.array(HW.rot(q), float)
    for d in ROUND:
        p = HW.quat((about(out, d) @ R).tolist())
        r = sess.ad.openings(sess.bs, h, {SHAPE: (HW.shift(x, p, C.of_hand(pts[SHAPE], h), -1.0), HW.rot(p))}, tried=TW.TRIED_MM, whole=True)      # whole: the arm, the trunk and the other hand too
        if r is None:
            return None
        if r.get(SHAPE):
            return x, [int(round(v)) for v in HW.angles(p)]
    return None


def line(sess, plug, tube, loose) -> str | None:
    """tube(plug, n) -> (nut's face, axis, middle of the free tube), env frame; loose: the tube ends that stand on their pad."""
    from rua.host2 import hand_words as HW

    from . import _facts as F
    from . import _now as NW
    from . import _tube_ways as TW

    C, pts = F.closing(sess), F.shape_points(sess)
    if not on() or plug.verb != "connect" or plug.in_hand or not loose or C is None or SHAPE not in (pts or {}) or not hasattr(sess.ad, "openings"):
        return None
    o = np.array(F.at(sess, [0.0, 0.0, 0.0]), float)
    turn = lambda v: np.array(F.at(sess, np.asarray(v, float)), float) - o  # noqa: E731
    p, n = (np.array(v, float) for v in plug.port(plug.ends[0]))
    T = {k: tube(plug, k) for k in loose}
    mid = {k: np.array(F.at(sess, t[2]), float) for k, t in T.items()}
    first, said = min(loose, key=lambda k: math.dist(T[k][0], p)), []
    hands = sess.ad.observe(sess.bs)["hands"]
    for h in ("left", "right"):
        q, g = [float(c) for c in hands[h]["quat_xyzw"]], F.model_xyz(sess, h)
        k = min(loose, key=lambda i: math.dist(mid[i], g))
        here = hands[h].get("shape") == SHAPE and math.dist(mid[k], g) <= AT_M
        k = k if here else first
        ways = [[None, None, True]] if here else (TW.ways(sess, h, mid[k].tolist(), turn(T[k][1]), q if os.environ.get(ENV) == "2" else None) or [])      # 2: the same turns, nearest to the present one first, as the line on the free tubes names them
        for ypr, _open, _now in ways:
            if not here:                                         # _tube_ways looks at the hand alone: by hand (lab 5 k 121) the way it gave the right hand was 18 mm inside the robot's own trunk
                r0 = sess.ad.openings(sess.bs, h, {SHAPE: (HW.shift(mid[k].tolist(), HW.quat(HW.rot_ypr(*ypr)), C.of_hand(pts[SHAPE], h), -1.0), HW.rot_ypr(*ypr))}, tried=TW.TRIED_MM, whole=True)
                if not (r0 or {}).get(SHAPE):
                    continue
            to = place(sess, h, q if here else HW.quat(HW.rot_ypr(*ypr)), turn(T[k][1]), F.at(sess, p), turn(n), math.dist(T[k][0], T[k][2]))
            if to:
                said.append(f"{k} taken by the {h} hand turned {'as at the start' if here else f'ypr {ypr}'}: that hand at {NW.xyz(to[0])}, ypr {to[1]}")
                break
    return ("A tube end taken with the grip point on the middle of its free tube has its nut's face on the port point and its tube straight out of the port with the hand here: " + "; ".join(said)
            + " (reckoned before it is held; a hand that closes shifts the tube by a millimetre or two, and the [target] line has the place as measured while a hand holds it).") if said else None
