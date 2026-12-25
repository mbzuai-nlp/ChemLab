"""Where a hand that holds a thing has to be for that thing to stand upright at a place, as it REALLY sits in the fingers now, and whether the hand has room and gets there  (12-23; asked by
rua/skills/_cap_over.py, HOST2_CAP_OVER=1: a loose cap over its container's mouth).

A cap is round: every turn of it about its own axis is the same cap.  So of the hand that holds it the whole circle of places round the upright axis is good, not only the one "turned as now"; and a cap
that leans or lies over in the fingers comes upright with the hand turned by as much.  Each place is looked at with the fingers as closed as they are now: the hand's own links against the room (the thing
held is not in their way, its container is), then arm and trunk (startreach.Hand: balance, the body itself, the room).  Nothing moves."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import around as MINE
from . import both_hands as BH
from . import startreach as SR
from .both_hands import own_of

GAP_M = 0.0                                        # touching is no fault here: move() lets 4 mm of overlap pass (around.GOAL_DEEP_M)
MOVE_LETS_M = 0.004                                # that depth
TURNS = tuple(s * t for t in range(0, 181, 15) for s in ((1,) if t in (0, 180) else (1, -1)))      # deg about the upright axis: the nearest to the hand's turn now first


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def upright(u) -> np.ndarray:
    """The smallest turn that brings the direction u upright."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v, c = np.cross(u, [0.0, 0.0, 1.0]), float(u[2])
    if c < -0.999:
        return np.diag([1.0, -1.0, -1.0])
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def places(p_hand, R_hand, p_thing, axis, goal, level=False, turns=TURNS) -> list:
    """Pure.  [(turn, D, p, R)]: the hand (point p_hand, rotation R_hand now, any frame) with the thing's middle (p_thing now) at goal and its axis upright (level: it leans so little that it stays as it
    is), turned by turn about the upright axis.  D takes every other point of the hand along: goal + D (x - p_thing)."""
    U, out = np.eye(3) if level else upright(axis), []
    for t in turns:
        D = _rz(t) @ U
        out.append((t, D, np.asarray(goal, float) + D @ (np.asarray(p_hand, float) - np.asarray(p_thing, float)), D @ np.asarray(R_hand, float)))
    return out


def look(ses, hand, p_thing, axis, goal, paths, level=False, enough=1) -> tuple:
    """([(turn, D)] of the places that are clear and reached, nearest turn first; how many were looked at; at how many the hand itself had room).  All in the action frame."""
    ph, Rh = ses.hand_pose(hand)
    row = places(ph, Rh, p_thing, axis, goal, level)
    out, room = _held(ses, hand, [(D, p, R) for _t, D, p, R in row], paths, enough)
    if not out:                                    # nowhere clear: what move() itself lets pass.  A vial as wide as its cap: the fingers' ends stand 0 to 4 mm in its neck at every turn, and the move goes there
        out, room = _held(ses, hand, [(D, p, R) for _t, D, p, R in row], paths, enough, gap=-MOVE_LETS_M)
    return [(row[i][0], row[i][1]) for i in out], len(row), room


def _held(ses, hand, row, paths, enough, most=999, gap=GAP_M) -> tuple:
    """Of the places [(D, p, R)] of a hand as closed as it is now those with room that arm and trunk get to, in their order, as soon as there are enough: ([index], at how many the hand has room)."""
    f, joints, fingers = MINE.finder(ses), list(ses.torso) + list(ses.arm[hand]), {n: v for n, v in ses.qdict().items() if n.startswith(f"{hand}_hand_")}
    mv, sc = f.picture(joints, ses.qdict(), (ses.root_R, ses.root_p))
    fr, Rl, pl = mv.link[f.b["palms"][hand][0]]
    t = np.full((len(sc.links), sc.n), gap)
    t[:, sc.own | own_of(f, sc, paths)] = -1.0
    rq, world = sc.req(t), []
    for _D, p, R in row:
        Rw = ses.RA @ R
        world.append((Rw, ses.oA + ses.RA @ p - Rw @ np.asarray(ses.grasp_local, float)))
    ok = []
    for Rw, pw in world:
        Rf = ses.root_R.T @ Rw @ np.asarray(Rl, float).T
        ok.append(float(sc.clear_at(fr, Rf, np.array([ses.root_R.T @ (pw - ses.root_p) - Rf @ np.asarray(pl, float)]), rq)[0]) >= 0.0)
    room, out = [i for i, k in enumerate(ok) if k], []
    H = SR.Hand(ses, hand, ("here", ses.root_R, ses.root_p), fingers, tuple(paths)) if room else None
    for a in range(0, min(most, len(room)), 6):
        ix = room[a:a + 6]
        X, of = H.solve(np.array([world[i][0] for i in ix]), np.array([world[i][1] for i in ix]))
        if len(X):
            e = H.easiest(X, of, most=2)
            good = {ix[int(of[j])] for j, g in zip(e, H.free(X[e], gap)[0]) if g}
            out += [i for i in ix if i in good]
        if len(out) >= enough:
            break
    return out, len(room)


LEANS = (30.0, 60.0, 90.0)                         # (upright itself is look()'s question)
HIGHER_M = (0.0, 0.10)
SO_MANY = 24                                       # arms asked for a lean, the least turn of the hand first


def over_there(ses, hand, about, axis, paths) -> tuple:
    """How nearly top up this hand can turn the thing it holds about its own grip point (about: the xyz a move takes), left where it is or HIGHER_M over that (a cap just gripped is still on the bench, and
    so is the hand): (lean, D, how much higher), the smallest of LEANS at which the hand has room and gets there, by the least turn; or None.
    A round thing: of each way it may lean every turn about its own axis counts.  Nothing moves."""
    ph, Rh = ses.hand_pose(hand)
    p, a = np.asarray(about, float), np.asarray(axis, float) / np.linalg.norm(axis)
    for lean in LEANS:
        row, t = [], math.radians(lean)
        for k in range(12):
            to = np.array([math.sin(t) * math.cos(math.pi * k / 6.0), math.sin(t) * math.sin(math.pi * k / 6.0), math.cos(t)])
            v, c = np.cross(a, to), float(a @ to)
            if c < -0.9999:
                x = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1.0, 0])
                A = 2.0 * np.outer(x, x) / float(x @ x) - np.eye(3)
            else:
                K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
                A = np.eye(3) + K + K @ K / (1.0 + c)
            for j in range(12):
                D = _about(to, math.pi * j / 6.0) @ A
                row.append((D, p + D @ (np.asarray(ph, float) - p), D @ np.asarray(Rh, float)))
        row.sort(key=lambda r: -float(np.trace(r[0])))
        for up in HIGHER_M:
            got, _room = _held(ses, hand, [(D, x + np.array([0.0, 0.0, up]), R) for D, x, R in row], paths, 1, SO_MANY)
            if got:
                return lean, row[got[0]][0], up
    return None


# ---------------------------------------------------------------------------------------------------------------- a cap on its side: a grip that also serves over the mouth
TAKES_FILE = Path(__file__).with_name("cap_takes.json")
SPINS = 16                                         # turns of the hand about the cap's axis that are looked at
TIP_M = -0.004                                     # the finger ends beside a small cap that lies flat: as deep into the bench as a move lets them be (around.GOAL_DEEP_M)
ENDS = ("thumb_2", "index_1", "middle_1")


def _takes() -> dict:
    global _TAKES
    if _TAKES is None:
        _TAKES = json.loads(TAKES_FILE.read_text())
    return _TAKES


_TAKES = None


def grips_for(wide_m, high_m) -> list:
    """Of a cap of this size: [(shape, the way its closed end points in a left hand's frame, the grip point's way over the cap's middle toward that end, mm)], best first; []: none known."""
    best = min(((abs(float(w) - 1e3 * wide_m) + abs(float(h) - 1e3 * high_m), k) for k in _takes() if k[0].isdigit() for w, h in [k.split("x")]), default=(99.0, None))
    return _takes()[best[1]] if best[0] <= 4.0 else []


def _circle(hand, grip, mid, axis, wide_m) -> list:
    """The hand round the cap (middle mid, closed end toward axis) with this grip, at SPINS turns about that axis: turn 0 the most from above, over an upright cap the fingers most forward."""
    from . import closing as CL
    shape, u, o = grip
    u, a = np.array([u[0], u[1] if hand == "left" else -u[1], u[2]], float), np.asarray(axis, float) / np.linalg.norm(axis)
    u = u / np.linalg.norm(u)                      # (the table has four digits)
    g, c, v = np.asarray(CL.of_hand(CL.grip_from_point(shape), hand), float), float(np.dot(u, a)), np.cross(u, a)
    if c < -0.9999:
        x = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
        R0 = 2.0 * np.outer(x, x) / float(x @ x) - np.eye(3)
    else:
        K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        R0 = np.eye(3) + K + K @ K / (1.0 + c)
    lying = abs(a[2]) < 0.9
    m, want = R0[:, 2 if lying else 0], np.array([0.0, 0, 1.0] if lying else [1.0, 0, 0])
    m, want = m - a * (m @ a), want - a * (want @ a)
    R0 = (_about(a, math.atan2(want @ np.cross(a, m), want @ m)) if np.linalg.norm(m) > 0.05 else np.eye(3)) @ R0
    at, out = np.asarray(mid, float) + 1e-3 * o * a, []
    for k in sorted(range(SPINS), key=lambda k: min(k, SPINS - k)):
        R = _about(a, 2.0 * math.pi * k / SPINS) @ R0
        out.append({"kind": "cap", "hand": hand, "shape": shape, "R": R, "p": at - R @ g, "wide_m": wide_m, "grip": at, "off": min(k, SPINS - k)})
    return out


def _about(a, t):
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * K @ K


def _room_for(ses, cands, paths, tip) -> np.ndarray:
    """As both_hands.alone, but what is not the cap may be touched (GAP_M) and by the finger ends as tip says."""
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
            t, own, names = np.full((len(sc.links), sc.n), GAP_M), own_of(f, sc, paths), [str(x) for x in sc.links]
            t[[any(e in x for e in ENDS) for x in names]] = tip
            t[:, sc.own | own] = -1.0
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


def _gets(ses, cands, ix, paths, gap, enough) -> list:
    out = []
    for a in range(0, len(ix), 12):
        groups = {}
        for i in ix[a:a + 12]:
            groups.setdefault((cands[i]["hand"], cands[i]["shape"], cands[i]["wide_m"]), []).append(i)
        for (h, shape, wide), q in groups.items():
            H = SR.Hand(ses, h, ("here", ses.root_R, ses.root_p), BH._fingers(h, shape, wide, 0.0), tuple(paths))
            W = [BH._palm(ses, cands[i]) for i in q]
            X, of = H.solve(np.array([R for R, _p in W]), np.array([p for _R, p in W]))
            if len(X):
                e = H.easiest(X, of, most=2)
                good = {q[int(of[j])] for j, g in zip(e, H.free(X[e], gap)[0]) if g}
                out += [i for i in q if i in good]
        if len(out) >= enough:
            break
    return out


def take(ses, mid, axis, wide_m, high_m, over, paths) -> tuple:
    """A cap that does not have its top up (its middle, the way its closed end points): the grip of one hand with which it can be taken as it lies AND, held so, stands top up with its middle at `over`.
    ({"hand", "shape", "grip", "R", "then": {"grip", "R"}} or None, how many hands were looked at round it, at how many of them there is room).  Nothing moves; 1 to 3 s."""
    G = grips_for(wide_m, high_m)
    C, key = [], []
    for j, g in enumerate(G):
        for h in ("right", "left"):
            v = _circle(h, g, mid, axis, wide_m)
            C, key = C + v, key + [(h, j)] * len(v)
    if not C:
        return None, 0, 0
    first = _room_for(ses, C, paths, TIP_M)
    at = sorted(np.nonzero(first)[0].tolist(), key=lambda i: (C[i]["off"], key[i][1]))
    keys = list(dict.fromkeys(key[i] for i in at))
    M, km = [], []
    for h, j in keys:
        v = _circle(h, G[j], over, (0.0, 0.0, 1.0), wide_m)
        M, km = M + v, km + [(h, j)] * len(v)
    good = _room_for(ses, M, paths, 0.0) if M else np.zeros(0, bool)
    serve = {km[i] for i in np.nonzero(good)[0]}
    at = [i for i in at if key[i] in serve]
    tried = set()
    for a in range(0, len(at), 12):
        for i in _gets(ses, C, at[a:a + 12], paths, TIP_M, 1):
            if key[i] in tried:
                continue
            tried.add(key[i])
            m = _gets(ses, M, sorted((n for n in np.nonzero(good)[0].tolist() if km[n] == key[i]), key=lambda n: M[n]["off"]), paths, GAP_M, 1)
            if m:
                return {k: C[i][k] for k in ("hand", "shape", "grip", "R")} | {"then": {k: M[m[0]][k] for k in ("grip", "R")}}, len(C), int(first.sum())
    return None, len(C), int(first.sum())
