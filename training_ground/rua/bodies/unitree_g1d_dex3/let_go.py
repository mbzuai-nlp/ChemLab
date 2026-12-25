"""How far a hand can open at a place, without a move (asked by rua/skills/_let_go.py, HOST2_LET_GO_ROOM): the links that go with the palm against the room as it is, as HandBody.low_clear."""
from __future__ import annotations

import numpy as np

from rua.bodies.unitree_g1d_dex3 import around as AW
from rua.bodies.unitree_g1d_dex3 import both_hands as BH
from rua.bodies.unitree_g1d_dex3 import spec as S

AIR_M = 0.001              # so much air is "meets nothing"
STEP_MM = 4                # the openings asked are so far apart
ON_WAY = (0.35, 0.7, 1.0)  # of the way of the fingers into another shape
WALL_M = 0.003             # a digit's end nearer to a vessel's axis than its side by this: inside it


def _touched(ses, hand, fingers, xyz, R, own) -> tuple:
    """HOST2_LET_GO_TOUCH: (wanted distances links x things, names): what the hand touches as it is now (nearer than AIR_M) may stay as near as it is, AIR_M more or less.  Why: in the
    Ignite's second clip the root of the index finger leans on the syringe beside it, 2 mm deep in the picture, and asked for clear air the answer was "not clear" at every opening: nothing was told."""
    f = AW.finder(ses)
    joints, palm = list(ses.torso) + list(ses.arm[hand]), f.b["palms"][hand][0]
    mv, sc = f.picture(joints, dict(ses.qdict(), **fingers), (ses.root_R, ses.root_p))
    fr, Rl, pl = mv.link[palm]
    mine = sc.own | BH.own_of(f, sc, own)
    Rh, p = BH._palm(ses, {"hand": hand, "R": R, "p": xyz})
    Rf = ses.root_R.T @ Rh @ np.asarray(Rl, float).T
    pf = (ses.root_R.T @ (p - ses.root_p) - Rf @ np.asarray(pl, float))[None]
    at = lambda q: float(sc.clear_at(fr, Rf, pf, sc.req(q))[0])                      # noqa: E731
    t, names = np.full((len(sc.links), sc.n), AIR_M), []
    for b in np.unique(sc.of_body[~mine]):                                           # (-1: what belongs to no body of the room)
        own_b = (sc.of_body == b) & ~mine
        q = np.full_like(t, -1.0)
        q[:, own_b] = AIR_M
        if at(q) >= 0.0:
            continue
        names.append(str(sc.room.bodies[int(b)]) if b >= 0 else None)
        for l in range(len(sc.links)):
            q = np.full_like(t, -1.0)
            q[l, own_b] = AIR_M
            v = at(q)
            if v < 0.0:
                t[l, own_b] = v                                                      # distance now - AIR_M
    return t, names


def _clear(ses, hand, fingers, xyz, R, own, only=None, want=None) -> tuple:
    """(is the hand clear with its fingers so and its grasp point at xyz, its frame turned R (action frame)?, the prim path of the nearest thing that it is not clear of)."""
    f = AW.finder(ses)
    joints, palm = list(ses.torso) + list(ses.arm[hand]), f.b["palms"][hand][0]
    mv, sc = f.picture(joints, dict(ses.qdict(), **fingers), (ses.root_R, ses.root_p))
    fr, Rl, pl = mv.link[palm]
    mine = sc.own | BH.own_of(f, sc, own)
    if only is not None:                                                             # (HOST2_LET_GO_LOOSE: nothing but these is looked at)
        mine = mine | ~(np.isin(sc.of_body, only) & (sc.of_body >= 0))
    t = np.full((len(sc.links), sc.n), AIR_M) if want is None else want.copy()
    t[:, mine] = -1.0
    Rh, p = BH._palm(ses, {"hand": hand, "R": R, "p": xyz})
    Rf = ses.root_R.T @ Rh @ np.asarray(Rl, float).T
    pf = (ses.root_R.T @ (p - ses.root_p) - Rf @ np.asarray(pl, float))[None]
    at = lambda q: float(sc.clear_at(fr, Rf, pf, sc.req(q))[0])                      # noqa: E731
    if at(t) >= 0.0:
        return True, None
    worst, name = 0.0, None
    for b in np.unique(sc.of_body[(sc.of_body >= 0) & ~mine]):                      # which thing: each alone
        q = np.full_like(t, -1.0)
        q[:, sc.of_body == b] = t[:, sc.of_body == b]
        v = at(q)
        if v < worst:
            worst, name = v, str(sc.room.bodies[int(b)])
    return False, name


def bodies(ses, names) -> list:
    """The numbers, in the picture of the room, of the bodies that belong to the things of these names (none twice: 2300 bodies are read once a look, not once an opening)."""
    room, paths = AW.finder(ses)._room(), BH.paths_of(ses, tuple(names))
    return [i for i, x in enumerate(room.bodies) if any(x == p or str(x).startswith(str(p) + "/") for p in paths)]


def room(ses, hand, xyz, R, shape, open_m, names=(), only=None, touching=False) -> dict | None:
    """The hand's grasp point at xyz, its frame turned R (action frame), the fingers in `shape` open_m apart round a thing (names: it and its cap, not looked at).
    {"mm": how far that shape opens there before a finger meets something (None: it is not clear as it is), "most": the shape's widest, "met": what (prim path; None: it opens all the way),
    "open": does the shape open (all fingers straight) go there too, "open_met"}.  None: this body or this shape does not say.
    only: names; nothing but these things is looked at.
    touching: the hand is there now.  {.., "off": the least opening at which that shape is AIR_M off the held thing itself (None: at none)}; and where the hand touches something as it is,
    "touch": what, "mm": None, and "open" by what comes nearer than it is now (_touched); "way": [the first opening up to "off" at which a finger meets something (nearer than now), what] or None."""
    if not AW.on() or shape not in S.SHAPES or not S.SHAPES[shape].get("aperture"):
        return None
    own, most = BH.paths_of(ses, tuple(names)), 1e3 * float(S.SHAPES[shape]["aperture"][0][1])
    if only is not None:
        only = bodies(ses, only)
        if not only:
            return None
    so = lambda mm: S.shape_joint_q(hand, shape, S.aperture_to_t(shape, 1e-3 * mm))  # noqa: E731
    now = min(1e3 * float(open_m), most)
    want, near, off = None, [], None
    steps = [m for m in (STEP_MM * k for k in range(1, int(most // STEP_MM) + 1)) if now + 1.0 < m < most - 0.5] + [most]
    if touching and only is None:
        want, near = _touched(ses, hand, so(now), xyz, R, own)
        it = bodies(ses, names)
        fine = [float(m) for m in range(int(now) + 1, int(most))] + [most]             # (1 mm apart: from 4 to 4 mm the second clip's syringe was met at the same 24 mm at which the tube is free)
        off = next((round(m) for m in fine if _clear(ses, hand, so(m), xyz, R, set(), it)[0]), None) if it else None
    ok, met = _clear(ses, hand, so(now), xyz, R, own, only, want)
    if not ok:
        return {"mm": None, "most": most, "met": met, "open": False, "open_met": met}
    mm = now
    for m in [] if near else steps:
        ok, met = _clear(ses, hand, so(m), xyz, R, own, only, want)
        if not ok:
            break
        mm = m
    way = {}
    if touching:                                                                      # what is met before the hand is off the thing, and at which opening
        way = {"way": next(([round(m), x[1]] for m in (fine if off and (near or mm < off) else []) if m <= off for x in [_clear(ses, hand, so(m), xyz, R, own, only, want)] if not x[0]), None)}
    a, z, ometh = so(now), S.shape_joint_q(hand, "open", 0.0) if "open" in S.SHAPES else S.shape_joint_q(hand, "power", 0.0), None
    good = True
    for u in ON_WAY:
        good, ometh = _clear(ses, hand, {n: (1.0 - u) * a[n] + u * z[n] for n in a}, xyz, R, own, only, want)
        if not good:
            break
    if near:
        return {"mm": None, "most": round(most), "met": near[0], "touch": near, "off": off, "open": good, "open_met": ometh, **way}
    return {"mm": round(mm), "most": round(most), "met": met if mm < most else None, "open": good, "open_met": ometh, **({"off": off} if touching else {}), **way}


def finger_inside(ses, hand, base, axis, r, tall) -> str | None:
    """Which digit's end is inside the thing the hand holds: below its rim, and at the rim the digit is nearer to the axis than the side by WALL_M (a vessel that narrows downward has fingers that near
    beside its foot too).  base, axis in the action frame, m; as the fingers stand now."""
    T, _ = ses.K.fk(ses.qdict())
    base, axis = np.asarray(base, float), np.asarray(axis, float) / np.linalg.norm(axis)

    def at(R, p, off):                                                              # (height over the base, what is across the axis)
        v = ses.RA.T @ (ses.root_p + ses.root_R @ (np.asarray(p, float) + np.asarray(R, float) @ np.asarray(off, float)) - ses.oA) - base
        return float(v @ axis), v - float(v @ axis) * axis

    for digit, (link, off) in S.TIP_POINTS.items():
        R, p = T[f"{hand}_hand_{link}_link"]
        (lo, a), (hi, b) = at(R, p, np.asarray(off, float) * ([1, 1, 1] if hand == "left" else [1, -1, 1])), at(R, p, np.zeros(3))
        u = 1.0 if hi <= tall else (tall - lo) / (hi - lo) if lo < tall else None      # where the last link passes the rim
        if u is not None and lo > 0.0 and float(np.linalg.norm(a + u * (b - a))) < r - WALL_M:
            return digit
    return None


def held_room(ses, hand, shape, open_m, names, digit) -> dict | None:
    """The hand and the thing it holds as they are now, `digit` inside it: {"digit", "mm": how far the shape opens before that digit meets the thing's wall (None: at no wider opening it is clear of it),
    "most": the shape's widest}.  None: this body or this shape does not say, or the digit stays clear all the way.  (HOST2_LET_GO_ROOM=2)"""
    if not AW.on() or shape not in S.SHAPES or not S.SHAPES[shape].get("aperture"):
        return None
    f, most, now = AW.finder(ses), 1e3 * float(S.SHAPES[shape]["aperture"][0][1]), 1e3 * float(open_m)
    joints, own, free = list(ses.torso) + list(ses.arm[hand]), BH.paths_of(ses, tuple(names)), None
    q = ses.qdict()
    for m in range(int(now) + 1, int(most) + 1):
        mv, sc = f.picture(joints, dict(q, **S.shape_joint_q(hand, shape, S.aperture_to_t(shape, 1e-3 * m))), (ses.root_R, ses.root_p))
        mine, links = BH.own_of(f, sc, own), [i for i, n in enumerate(sc.links) if n.startswith(f"{hand}_hand_{digit}")]
        if not mine.any() or not links:
            return None
        gap = float(np.array(sc.pairs(np.array([[q[j] for j in joints]])))[0][links][:, mine].min())
        if gap >= AIR_M:
            free = m
        elif free is not None:
            return {"digit": digit, "mm": free, "most": round(most)}
    return None if free is not None else {"digit": digit, "mm": None, "most": round(most)}
