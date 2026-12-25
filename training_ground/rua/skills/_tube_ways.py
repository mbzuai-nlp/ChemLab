"""HOST2_TUBE_WAYS=1 (default 0): in which turns a hand stands clear round the free tube of a tube end (connect, disconnect).

The facts named for the seated tube only what the joints reach ("fingers forward with palm right or palm down ..., nothing in the way counted").  Run4, disconnect begun with the open hand at the tube:
4 of 4 first calls turned the hand to one of those two; at the Parr's port both put it 55 to 100 mm into the reactor, 1 of 4 was done.  No line named a turn that is clear.
Now: the way a thin upright thing is taken with (closing.ways_of), turned with the tube and round it in steps of STEP_DEG, both ways along it; each asked of the body as the vials' lines are
(HandBody.openings: the arm's own joints as it gets there from where the robot stands, the hand against the room as it is).  Up to SAID turns a hand, nearest to how it is turned now first; a hand that has the tube in it so
already (within SAME_DEG) reads "turned as now".  HOST2_TUBE_WAYS=1 puts this line in the place of the joints-alone line.
Facts only: measured places and turns; which to take is not said."""
from __future__ import annotations

import math
import os

import numpy as np

ENV, SHAPE, STEP_DEG, SAID, SAME_DEG, TRIED_MM = "HOST2_TUBE_WAYS", "nip", 30, 2, 10.0, {"nip": (30, 46)}
ALONG_M, BESIDE_M = 0.024, 0.010                            # a grip point this near to the middle of a free tube, along it and beside it, is meant for the tube


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def with_axis(a) -> np.ndarray:
    """The rotation that brings the vertical onto the direction a the short way."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    c, v = float(a[2]), np.array([-a[1], a[0], 0.0])                                           # z x a
    if c < -0.999:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def turns(axis, pitch, roll) -> list:
    """[quaternion] of a hand that takes a thing standing along `axis` as it takes an upright one with this pitch and roll: from every side, either end up."""
    from rua.host2 import hand_words as HW

    R0, out = np.array(HW.rot_ypr(0.0, pitch, roll), float), []
    for s in (1.0, -1.0):
        D = with_axis(s * np.asarray(axis, float))
        for y in range(-180, 180, STEP_DEG):
            out.append(HW.quat((D @ np.array(HW.rot_ypr(float(y), 0.0, 0.0), float) @ R0).tolist()))
    return out


def apart_deg(p, q) -> float:
    return math.degrees(2.0 * math.acos(min(1.0, abs(sum(float(a) * float(b) for a, b in zip(p, q))))))


def lies_so(q, axis, pitch, roll) -> bool:
    """A hand turned q has the tube in it as this way has an upright thing (turned about the tube, or end for end, it is the same)."""
    from rua.host2 import hand_words as HW

    a = np.array(HW.rot(q), float).T @ (np.asarray(axis, float) / np.linalg.norm(axis))
    return abs(float(a @ np.array(HW.rot_ypr(0.0, pitch, roll), float)[2])) > math.cos(math.radians(SAME_DEG))


def ways(sess, h, p, axis, q_now=None) -> list | None:
    """[[ypr, [openings, m], as it is turned now]] of hand h with its grip point at p on a tube along axis (both in the frame of the calls), nearest to q_now first; None: the body does not say."""
    from rua.host2 import hand_words as HW

    from . import _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    if C is None or not pts or SHAPE not in pts or not hasattr(sess.ad, "openings"):
        return None
    way = next(((pi, ro) for w, pi, ro in C.ways_of(h) if w == "pitch 15"), None)              # palm down, thumb and index level: how nip takes a thin upright thing
    if way is None:
        return None
    Q = turns(axis, *way)
    if q_now is not None:
        Q.sort(key=lambda q: apart_deg(q, q_now))
        if lies_so(q_now, axis, *way):
            Q.insert(0, q_now)
    out, off = [], C.of_hand(pts[SHAPE], h)
    for q in Q:
        r = sess.ad.openings(sess.bs, h, {SHAPE: (HW.shift(p, q, off, -1.0), HW.rot(q))}, tried=TRIED_MM)
        if r is None:
            return None
        if r.get(SHAPE) and _whole(sess, h, HW.shift(p, q, off, -1.0), HW.rot(q), r[SHAPE]):
            out.append([[int(round(v)) for v in HW.angles(q)], r[SHAPE], q is q_now])
            if len(out) == SAID:
                break
    return out


def _whole(sess, h, x, R, opens) -> bool:
    """12-23 23:05 ("[180, 15, 0]" named for the right hand stands 18 mm inside the robot's own torso, move refused): openings() looks at the hand and its wrist only.  So the look that refuses a move
    (the body's stands_so: arms, trunk and head, against the room and against each other) has to have room there too.  A body without it: as before."""
    return not hasattr(sess.ad, "stands_so") or bool(sess.ad.stands_so(sess.bs, h, x, R, SHAPE, float(max(opens)))["room"])


def refused(sess, h, p, q) -> list | None:
    """(the rehearsal of next_g4, lab 5 k 108): a move to the free tube was refused, "turned otherwise, its grip point there, it stands clear with fingers forward, palm down: nip open 46 mm": so
    turned the tube lies along the fingers, four closings ended with the index on it at 7 to 9 mm and held nothing.  When the grip point p (frame of the calls) of hand h, asked for turned q, lies on the free
    tube of a tube end: [[the turn in the words of the calls, openings (m)]] of ways() at p, without the turn asked for; None: not on one, or switched off."""
    from rua.host2 import hand_words as HW

    from . import _facts as F, _rare as RA

    plug = getattr(sess, "plug", None)
    if not on() or plug is None or not hasattr(plug, "in_hand"):
        return None
    o, p = np.array(F.at(sess, [0.0, 0.0, 0.0]), float), np.asarray(p, float)
    for n in plug.homes:
        _face, z, mid = RA._tube(plug, n)
        a = np.array(F.at(sess, z), float) - o
        d = p - np.array(F.at(sess, mid), float)
        u = float(d @ a) / float(np.linalg.norm(a))
        if abs(u) <= ALONG_M and float(np.linalg.norm(d - u * a / np.linalg.norm(a))) <= BESIDE_M:
            return [[f"{HW.facing(HW.quat(HW.rot_ypr(*ypr)))} (ypr {ypr})", op] for ypr, op, as_asked in ways(sess, h, [float(c) for c in p], a, q) or [] if not as_asked] or None
    return None


def line(sess, rows) -> str:
    """One line for [(what, middle of the free tube, its direction)] (env frame), or "" (switched off, or the body does not say): the hands that stand clear there and how they are turned."""
    from rua.host2 import hand_words as HW

    from . import _facts as F
    from . import _now as NW

    if not on() or not rows:
        return ""
    o, now, said, full = np.array(F.at(sess, [0.0, 0.0, 0.0]), float), {}, [], False
    for h in ("left", "right"):
        try:
            now[h] = [float(c) for c in sess.ad.observe(sess.bs)["hands"][h]["quat_xyzw"]]
        except Exception:  # noqa: BLE001 - only the order of the turns, and "turned as now"
            now[h] = None
    for what, p, axis in rows:
        q, a, hs = F.at(sess, p), np.array(F.at(sess, np.asarray(axis, float)), float) - o, []
        for h in ("left", "right"):
            w = ways(sess, h, q, a, now[h])
            if w is None:
                return ""
            full = full or len(w) >= SAID
            hs.append(f"{h} hand " + (", or ".join(("as at the start" if as_now else f"ypr {ypr}") + ("" if len(op) == len(TRIED_MM[SHAPE]) else f" (only {1e3 * op[0]:.0f} mm open)") for ypr, op, as_now in w) if w else "in none of the turns looked at"))
        said.append(f"on {what}, {NW.xyz(q)}: " + "; ".join(hs))
    return (f"With its grip point on the middle of the free tube and the tube between thumb and index an open hand in the shape {SHAPE} stands clear of all round it, its arm too, when it is turned so: "      # (words: an earlier check)
            + " | ".join(said) + f" (looked at every {STEP_DEG} deg round the tube" + (f"; not more than {SAID} a hand are named, the nearest to how it is turned now" if full else "") + "; the way there not looked at).")      # not the whole list
