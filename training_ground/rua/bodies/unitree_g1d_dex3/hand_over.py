"""A cap that hangs in one hand with its closed end away from that hand's palm: from where a hand has it from above once that hand is turned over, and the room of the OTHER hand at it  (12-24; asked by
rua/skills/_cap_turned.py, HOST2_CAP_TURNED=1).

A cap that lies open side up is taken by its rim from above; no single grip has room both there and over a mouth (earlier checks: 0 of 150 grips of a 58 mm cap, 0 of 68 of a 20 mm one: the lower fingers stand
20 mm under the cap's edge).  By hand (simulator, 100 mL bottle): the hand that has it turned from palm down to palm up in free air brings its top up, and the other hand has room at it from above, its digits
across the first hand's.

Looked at with the first hand's links where they are (held_over._room_for leaves the robot's own links out: there no second hand is near), the arms after that.  Nothing moves."""
from __future__ import annotations

import math

import numpy as np

from . import around as MINE
from . import both_hands as BH
from . import closing as CL
from . import held_over as HO
from .both_hands import own_of

YAWS = tuple(sorted(range(-90, 91, 15), key=abs))
WAY_IN_M = 0.07                                    # the other hand comes to it from above: at this much higher it has room too
CLEAR_M = 0.002                                    # between the two hands, open and closing: with -0.004, as a move lets things be, the second hand's digits closed on the first's and not on the cap (by hand, 58 mm cap)
HIGH_UP = {"pinch": 0.75, "power": 0.75}       # of the heights at which its digits end on the cap's side, else 0.5: of a 58 mm cap the first hand's stand on the lower half (at 0.5 the two hands' digits met, 1 of 2 lost)
ACROSS_DEG = 45.0                                  # the fingers of the hand under it point so far to its other side, that the second hand's come across them
SPOTS = ((0.42, 0.0, 1.16), (0.40, 0.05, 1.16), (0.40, -0.05, 1.16), (0.42, 0.0, 1.22), (0.36, 0.0, 1.16), (0.45, 0.10, 1.20), (0.45, -0.10, 1.20))      # of the grip point, before the chest (action frame: z from the floor)
MOST_TURNS = 9                                     # of 24 turns about the upright axis those whose fingers point nearest to there


def _rot(y, p, r):
    y, p, r = (math.radians(float(v)) for v in (y, p, r))
    cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def _others(sc, hand) -> np.ndarray:
    """Which spheres or triangles of a picture belong to the robot's other hand."""
    o = "right" if hand == "left" else "left"
    return np.array([isinstance(x, str) and f"{o}_hand" in x for x in sc.ids], bool) & sc.own


def _room(ses, cands, paths) -> np.ndarray:
    """As held_over._room_for, but the robot's other hand is in the way, but for the digits where both touch the cap."""
    f, ok, groups = MINE.finder(ses), np.ones(len(cands), bool), {}
    for i, c in enumerate(cands):
        groups.setdefault((c["hand"], c["shape"], c["wide_m"]), []).append(i)
    for (h, shape, wide), ix in groups.items():
        joints, palm = list(ses.torso) + list(ses.arm[h]), f.b["palms"][h][0]
        for u in BH.OPEN:
            live = [i for i in ix if ok[i]]
            if not live:
                break
            mv, sc = f.picture(joints, dict(ses.qdict(), **BH._fingers(h, shape, wide, u)), (ses.root_R, ses.root_p))
            fr, Rl, pl = mv.link[palm]
            t, own, names, other = np.full((len(sc.links), sc.n), HO.GAP_M), own_of(f, sc, paths), [str(x) for x in sc.links], _others(sc, h)
            t[:, (sc.own & ~other) | own] = -1.0
            t[:, other] = CLEAR_M
            t[np.ix_([x.endswith(BH.OVER) for x in names], own)] = 0.0
            rq, turns = sc.req(t), {}
            for i in live:
                R, p = BH._palm(ses, cands[i])
                Rf = ses.root_R.T @ R @ np.asarray(Rl, float).T
                q = turns.setdefault(np.round(Rf, 5).tobytes(), (Rf, [], []))
                q[1].append(i)
                q[2].append(ses.root_R.T @ (p - ses.root_p) - Rf @ np.asarray(pl, float))
            for Rf, ii, pp in turns.values():
                ok[ii] &= sc.clear_at(fr, Rf, np.array(pp), rq) >= 0.0
    return ok


def _cand(hand, shape, wide_m, grip, y, p, r) -> dict:
    R = _rot(y, p, r if hand == "left" else -r)
    return {"kind": "cap", "hand": hand, "shape": shape, "R": R, "p": np.asarray(grip, float) - R @ np.asarray(CL.of_hand(CL.grip_from_point(shape), hand), float), "wide_m": wide_m, "grip": np.asarray(grip, float), "ypr": (float(y), float(p), float(r if hand == "left" else -r))}


def other_hand(ses, hand, mid, wide_m, rows, paths) -> tuple:
    """Where `hand`, now free, has room at a cap (middle mid, top up) that the other hand holds from under: rows [(shape, pitch, roll, lowest, highest z of the grip point at which its digits end on the cap's
    side)].  ({"shape", "xyz", "ypr"} or None, places looked at, of these with room for the hand)."""
    C, first = [], ses.hand_pose("right" if hand == "left" else "left")[1]
    lies = math.degrees(math.atan2(float(first[1][0]), float(first[0][0])))
    far = lambda y: abs(abs((y - lies + 180.0) % 360.0 - 180.0) - 90.0) / 15.0                       # noqa: E731 - its fingers across the first hand's first
    order = sorted(((y, row) for y in YAWS for row in rows), key=lambda q: (far(q[0]) + (0 if 10.0 <= q[1][1] <= 30.0 else 3) + (0 if q[1][0] == rows[0][0] else 2), abs(q[0])))
    for y, (shape, p, r, a, b) in order:                 # (pitch 15 and 25 have the widest band of heights: with pitch 0 a 20 mm cap was lost at the letting go)
        C.append(_cand(hand, shape, wide_m, [mid[0], mid[1], a + HIGH_UP.get(shape, 0.5) * (b - a)], y, p, r))
    if not C:
        return None, 0, 0
    ok = _room(ses, C, paths)
    ix = [int(i) for i in np.nonzero(ok)[0]]
    if ix:
        up = _room(ses, [dict(C[i], p=C[i]["p"] + np.array([0.0, 0.0, WAY_IN_M])) for i in ix], paths)
        ix = [i for i, k in zip(ix, up) if k]
    got = HO._gets(ses, C, ix, paths, HO.GAP_M, 1) if ix else []
    if not got:
        return None, len(C), len(ix)
    c = C[got[0]]
    return {"hand": hand, "shape": c["shape"], "xyz": [round(float(v), 3) for v in c["grip"]], "ypr": [round(v) for v in c["ypr"]]}, len(C), len(ix)


def _up(axis) -> np.ndarray:
    """A turn that brings the direction axis upright (any: the thing is round, the turns about the upright axis are gone through after it)."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    v, c = np.cross(a, [0.0, 0.0, 1.0]), float(a[2])
    if c < -0.9999:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def turn_over(ses, hand, mid, axis, paths, spots=SPOTS) -> dict | None:
    """Where this hand, closed as it is now on a thing whose middle is at mid and whose closed end points along axis, has room and gets to with that end up: {"p", "R"} (its grasp point and turn, action frame,
    as ses.hand_pose), the fingers as near as possible to ACROSS_DEG to the other side, at the first of the spots; None: at none of them."""
    ph, Rh = ses.hand_pose(hand)
    ph, Rh, U = np.asarray(ph, float), np.asarray(Rh, float), _up(axis)
    row, want = [], ACROSS_DEG if hand == "right" else -ACROSS_DEG
    for k in range(24):
        a = math.radians(15.0 * k)
        Z = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        D = Z @ U
        f = (D @ Rh)[:, 0]
        row.append((abs((math.degrees(math.atan2(f[1], f[0])) - want + 180.0) % 360.0 - 180.0), D))
    row.sort(key=lambda r: r[0])
    for at in spots:
        c = [(D, np.asarray(at, float) + D @ (ph - np.asarray(mid, float)), D @ Rh) for _k, D in row[:MOST_TURNS]]
        got, _room_at = HO._held(ses, hand, c, paths, 1)
        if got:
            return {"p": c[got[0]][1], "R": c[got[0]][2], "D": c[got[0]][0], "at": np.asarray(at, float)}
    return None
