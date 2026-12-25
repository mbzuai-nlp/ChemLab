"""Can this hand be there, and can both hands be at two places at once?  (asked by rua/skills/_wall.py, HOST2_WALL_FREE=1: one hand at a cap, the other on the vessel's own wall.)

A place is a hand of the body with the frame a move places (R, p; action frame), a shape and what it closes on: {"hand", "shape", "R", "p", "wide_m"}.  Four questions, each only of those that passed the one
before: the hand itself, open, on the way and closed, against the room (as bodies.low_clear); its arm and the trunk get it there (startreach.Hand: the planner's balls, balance, the body itself);
the two hands against each other (both are solid); and the pair as two moves would bring it about: the first hand with a move's own choice of joints, the second as _do_move does it while the first
one holds something and is kept where it is.  Nothing moves."""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial.distance import cdist

from . import around as MINE
from . import nearstart as NS
from . import spec as S
from . import startreach as SR

GAP_M = 0.002                          # as bodies.low_clear: this much air is "touches nothing"
OVER = ("_palm_link", "_index_0_link", "_middle_0_link")      # (as there) these do not press into what the finger ends are to hold
OPEN = (0.0, 0.35, 0.7, 1.0)          # open, on the way, closed to the thing
GROUPS = 32                            # of a hand's balls, for a quick first look at two hands
PER_TURNED, MOST_PAIRS = 2, 12         # pairs of a kind, both within reach, kept; of how many the turning is looked at
BATCH, BATCHES = 48, 3                 # so many pairs with the most air, so many times: does each hand by itself get there
WAY_POSES = 41                                          # of the joint path the finder is asked about (it fills it in by itself)
# (HOST2_WALL_FREE=3, rua/skills/_wall.py).  By hand on a free 20 mL vial (23 mm across), slot 92, value -0.9: closing in tip with its ends level leaned it 1.3 to 2.5 deg, 8 of 8; in nip 1.5 to
# 12.1, 2 of 7 under 3.  So tip is asked first.  -1 stops at the touch and adds a little (spec.GRIP_LEAD_OF); a value over -1 asks for an opening, and one narrower than the glass is never reached.
STEADY = ("tip", "nip")
SWING_DEG = 105                        # what this arm turned a cap in one grip there was 92 to 112 deg: a place at the wall that leaves the cap's hand less is in its way
PRESSES = (" In nip and tip the value -1 stops at the touch, about 5 N a finger; a value that asks for an opening narrower than the glass presses on: -0.5 6 to 8 N, -0.9 11 to 13 N.")
STEP_DEG, MOST_DEG = 15, 120           # the hand at the cap is turned about its axis in such steps, so far to either side


def _fingers(hand, shape, wide_m, u) -> dict:
    most = float(S.SHAPES[shape]["aperture"][0][1])
    return S.shape_joint_q(hand, shape, S.aperture_to_t(shape, most + u * (min(most, float(wide_m)) - most)))


def _palm(ses, c) -> tuple:
    """(R, p) of the palm link in the world."""
    Rh = ses.RA @ np.asarray(c["R"], float) @ ses.M[c["hand"]]
    return Rh, ses.oA + ses.RA @ np.asarray(c["p"], float) - Rh @ np.asarray(ses.grasp_local, float)


def own_of(f, sc, paths) -> np.ndarray:
    """Which things of a picture belong to these prim paths."""
    room, k, b = f.__dict__.get("_own_bodies") or (None, None, None)      # (asked once a picture, 42 to 136 pictures a look: 2300 names each time; the room itself is kept beside the answer, an address could be used again: an earlier check)
    if room is not sc.room or k != (len(sc.room.bodies), tuple(paths)):
        k, b = (len(sc.room.bodies), tuple(paths)), [i for i, x in enumerate(sc.room.bodies) if any(x == p or x.startswith(p + "/") for p in paths)]
        f.__dict__["_own_bodies"] = (sc.room, k, b)
    return np.isin(sc.of_body, b) & (sc.of_body >= 0)


def paths_of(ses, names) -> tuple:
    """The prim paths, as the room has them, of the things of these names (a syringe with its plunger)."""
    from rua.host2 import syringe_plunger as SPL
    names = SPL.with_own(tuple(names))
    return tuple(x for x in MINE.finder(ses)._room().bodies if ses._name(str(x)) in names)


def profile(P, E, zs) -> np.ndarray:
    """How far from the axis (x = y = 0) the wall reaches at each height: points (n, 3), edges (m, 2) of it; 0 where it is not."""
    a, b = np.asarray(P, float)[np.asarray(E)[:, 0]], np.asarray(P, float)[np.asarray(E)[:, 1]]
    out = np.zeros(len(zs))
    for i, z in enumerate(zs):
        m = (np.minimum(a[:, 2], b[:, 2]) <= z) & (np.maximum(a[:, 2], b[:, 2]) >= z)
        if m.any():
            d = b[m, 2] - a[m, 2]
            u = np.where(np.abs(d) < 1e-9, 0.5, (z - a[m, 2]) / np.where(np.abs(d) < 1e-9, 1.0, d))[:, None]
            out[i] = float(np.hypot(*(a[m, :2] + u * (b[m, :2] - a[m, :2])).T).max())
    return out


def outline(ses, path, zs) -> np.ndarray:
    """profile() of a vessel as the simulator has it (its colliders), heights over the body's own origin along its own axis (m)."""
    from scipy.spatial import ConvexHull

    room = MINE.finder(ses)._room()
    out = np.zeros(len(zs))
    for k in np.nonzero(np.isin(room.body, [i for i, x in enumerate(room.bodies) if x == path or x.startswith(path + "/")]))[0]:
        P = np.asarray(room.points(int(k)), float)
        t = ConvexHull(P).simplices
        out = np.maximum(out, profile(P, np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), zs))
    return out


def alone(ses, cands, paths) -> np.ndarray:
    """Does the hand itself have room there, open, on the way and closed (the thing it closes on counts for the palm and the first finger links only, at a wall only while
    the hand is open)?"""
    f, ok, groups = MINE.finder(ses), np.ones(len(cands), bool), {}
    for i, c in enumerate(cands):
        groups.setdefault((c["hand"], c["shape"], c["wide_m"], c["kind"]), []).append(i)
    for (h, shape, wide, _kind), ix in groups.items():
        joints, palm = list(ses.torso) + list(ses.arm[h]), f.b["palms"][h][0]
        for u in OPEN:
            live = [i for i in ix if ok[i]]
            if not live:
                break
            mv, sc = f.picture(joints, dict(ses.qdict(), **_fingers(h, shape, wide, u)), (ses.root_R, ses.root_p))
            fr, Rl, pl = mv.link[palm]
            t, own = np.full((len(sc.links), sc.n), GAP_M), own_of(f, sc, paths)
            t[:, sc.own | own] = -1.0
            if u == 0.0 or cands[ix[0]]["kind"] == "cap":            # (a hand that closes round a wide bottle lays its first links on it: that is a grip, not in its way)
                t[np.ix_([str(x).endswith(OVER) for x in sc.links], own)] = 0.0
            rq, turns = sc.req(t), {}
            for i in live:
                R, p = _palm(ses, cands[i])
                Rf = ses.root_R.T @ R @ np.asarray(Rl, float).T
                turns.setdefault(np.round(Rf, 5).tobytes(), (Rf, [], []))[1].append(i)
                turns[np.round(Rf, 5).tobytes()][2].append(ses.root_R.T @ (p - ses.root_p) - Rf @ np.asarray(pl, float))
            for Rf, ii, pp in turns.values():
                ok[ii] &= sc.clear_at(fr, Rf, np.array(pp), rq) >= 0.0
    return ok


def thin(cands, ok, most=5) -> np.ndarray:
    """Of the places with room those of each hand, shape, way and turn at its lowest and its highest height and at some between: at most `most`."""
    rows, out = {}, np.zeros(len(cands), bool)
    for i in np.nonzero(ok)[0]:
        c = cands[i]
        rows.setdefault((c["hand"], c["shape"], c["way"], c["yaw"]), []).append((c["z"], int(i)))
    for v in rows.values():
        v.sort()
        for n in range(most):
            out[v[(len(v) - 1) * n // max(1, most - 1)][1]] = True
    return out


def there(ses, cands, ok, paths) -> dict:
    """{index: joints by name}: the easiest posture with which trunk and arm bring the open hand there, clear of the room, balanced."""
    out, groups = {}, {}
    for i in np.nonzero(ok)[0]:
        groups.setdefault((cands[i]["hand"], cands[i]["shape"], cands[i]["wide_m"]), []).append(int(i))
    for (h, shape, wide), ix in groups.items():
        H = SR.Hand(ses, h, ("here", ses.root_R, ses.root_p), _fingers(h, shape, wide, 0.0), tuple(paths))
        W = [_palm(ses, cands[i]) for i in ix]
        X, of = H.solve(np.array([R for R, _p in W]), np.array([p for _R, p in W]))
        if not len(X):
            continue
        e = H.easiest(X, of, most=2)                          # (a self-look costs most: the second posture only where the first is not free)
        first = [j for n, j in enumerate(e) if of[j] not in of[e[:n]]]
        for js in (first, [j for j in e if j not in first]):
            js = [j for j in js if ix[int(of[j])] not in out]
            if js:
                for j, good in zip(js, H.free(X[js], GAP_M)[0]):
                    if good:
                        out.setdefault(ix[int(of[j])], dict(zip(H.joints, X[j])))
    return out


def one_hand(ses, cands, paths, enough=1) -> list:
    """Of places in the order they are wanted those at which the hand has room and which it reaches, as soon as there are enough of each hand: [index].  A few at a time: 0.2 to 1 s."""
    out, n = [], {}
    for a in range(0, len(cands), 24):
        part = [i for i in range(a, min(len(cands), a + 24)) if n.get(cands[i]["hand"], 0) < enough]
        if part:
            q = [cands[i] for i in part]
            for j in sorted(there(ses, q, alone(ses, q, paths), paths)):
                h = q[j]["hand"]
                if n.get(h, 0) < enough:
                    n[h] = n.get(h, 0) + 1
                    out.append(part[j])
    return out


def _balls(ses, h, shape, wide, u):
    """The balls of the links that go with the palm (palm, fingers, the last wrist link), palm link frame, joined into (n, 4)."""
    f = MINE.finder(ses)
    q = dict(ses.qdict(), **_fingers(h, shape, wide, u))
    T, _F = ses.K.fk(q)
    Rp, pp = T[ses.palm[h]]
    rows = []
    for n, s in f.b["spheres"].items():
        if n in T and n.startswith(f"{h}_") and ("_hand_" in n or "wrist_yaw" in n):
            R, p = T[n]
            rows.append(np.concatenate([((s[:, :3] @ R.T + p) - pp) @ Rp, s[:, 3:4]], 1))
    return np.concatenate(rows)


def between(A, B) -> float:
    """The least gap between two sets of balls (n, 4)."""
    d = cdist(A[:, :3], B[:, :3])
    d -= A[:, 3:4]
    d -= B[None, :, 3]
    return float(d.min())


def _put(b, W):
    return np.concatenate([b[:, :3] @ W[0].T + W[1], b[:, 3:4]], 1).astype(np.float32)


class Apart:
    """The two hands against each other: the one at the cap open and closed, the one on the wall closed."""

    def __init__(self, ses, cap, wall, axis_xy):
        self.ses, self.cap, self.wall, self.kept, self.at = ses, cap, wall, {}, {}
        self.c = ses.oA + ses.RA @ np.array([axis_xy[0], axis_xy[1], 0.0])

    def balls(self, c, u):
        k = (c["hand"], c["shape"], c["wide_m"], u)
        if k not in self.kept:
            self.kept[k] = _balls(self.ses, *k)
        return self.kept[k]

    def grouped(self, c, u):
        """(the hand's balls in the order of their groups, one ball round each group, the first ball of each group, its thickest balls), palm frame.  (The groups are an earlier check's)"""
        k = ("grouped", c["hand"], c["shape"], c["wide_m"], u)
        if k not in self.kept:
            b = self.balls(c, u)
            far, at = np.linalg.norm(b[:, :3] - b[0, :3], axis=1), [0]
            while len(at) < min(GROUPS, len(b)):
                at.append(int(far.argmax()))
                far = np.minimum(far, np.linalg.norm(b[:, :3] - b[at[-1], :3], axis=1))
            of = np.linalg.norm(b[:, None, :3] - b[None, at, :3], axis=2).argmin(1)
            by = np.argsort(of, kind="stable")
            first = np.unique(of[by], return_index=True)[1]
            b = b[by]
            round_ = [np.append(m := x[:, :3].mean(0), (np.linalg.norm(x[:, :3] - m, axis=1) + x[:, 3]).max()) for x in np.split(b, first[1:])]
            thick = [int(n + x[:, 3].argmax()) for n, x in zip(first, np.split(b, first[1:]))]
            self.kept[k] = b, np.array(round_), np.append(first, len(b)), b[thick]
        return self.kept[k]

    def there(self, kind, i, u):
        """grouped() where that hand is"""
        if (kind, i, u) not in self.at:
            c = (self.cap if kind == "cap" else self.wall)[i]
            b, r, first, thick = self.grouped(c, u)
            W = _palm(self.ses, c)
            self.at[kind, i, u] = _put(b, W), _put(r, W), first, _put(thick, W)
        return self.at[kind, i, u]

    def gap(self, i, j) -> float:
        B, best = self.there("wall", j, 1.0), 9.0
        for u in (0.0, 1.0):
            A = self.there("cap", i, u)
            low = cdist(A[1][:, :3], B[1][:, :3]) - A[1][:, 3:4] - B[1][None, :, 3]                       # no ball of the two groups is nearer than this
            a, b = np.unravel_index(int(low.argmin()), low.shape)
            best = min(best, between(A[0][A[2][a]:A[2][a + 1]], B[0][B[2][b]:B[2][b + 1]]))
            near = low < best
            if near.any():
                a, b = np.nonzero(near.any(1))[0], np.nonzero(near.any(0))[0]
                best = min(best, between(np.concatenate([A[0][A[2][x]:A[2][x + 1]] for x in a]), np.concatenate([B[0][B[2][x]:B[2][x + 1]] for x in b])))
        return best

    def table(self, ii, jj) -> tuple:
        """(least the gap can be, most it can be) of every pair, len(ii) x len(jj): from the balls round the groups, and from the thickest ball of each group (12-23: 13248 pairs one by one took 45 s)."""
        both = [self.there("cap", i, u) for i in ii for u in (0.0, 1.0)]
        out = []
        for part in (1, 3):
            A = np.concatenate([x[part] for x in both])
            n = len(A) // max(1, len(both))
            col = []
            for j in jj:
                B = self.there("wall", j, 1.0)[part]
                d = cdist(A[:, :3], B[:, :3])
                d -= B[None, :, 3]
                col.append((d.min(1) - A[:, 3]).reshape(len(ii), 2 * n).min(1))
            out.append(np.array(col).T)
        return tuple(out)

    def crossed(self, i, j) -> bool:
        """Do the two forearms come from each other's side there: is the right palm left of the left palm (the robot's own left and right)?  12-23 by hand: with both
        ways asked 1 of 22 pairs was left on the 50 mL tube, the uncrossed one; crossed ones cost most of the time."""
        a, b = (_palm(self.ses, c)[1] for c in (self.cap[i], self.wall[j]))
        y = float((self.ses.root_R.T @ (a - b))[1])
        return (y < 0.0) if self.cap[i]["hand"] == "left" else (y > 0.0)

    def turns(self, i, j) -> int:
        """How far (deg, both ways together) the open hand at the cap goes round its axis before it meets the other."""
        A0, B, deg = self.there("cap", i, 0.0)[0], self.there("wall", j, 1.0)[0], 0
        for sign in (1.0, -1.0):
            for d in range(STEP_DEG, MOST_DEG + 1, STEP_DEG):
                if between(_put(A0, (A := NS.rz(math.radians(sign * d)), self.c - A @ self.c)), B) < 0.0:
                    break
                deg += STEP_DEG
        return deg


def _task(ses, c):
    from . import session as SM
    R = np.asarray(c["R"], float) @ ses.M[c["hand"]]
    return SM._Task(c["hand"], ses.grasp_local, np.zeros(3), R, np.asarray(c["p"], float), R)


def _free(ses, q, both, fingers, paths) -> str:
    """'' or what is wrong with trunk and both arms at q, the fingers so: the room, the body itself, balance."""
    joints = list(ses.torso) + [n for h in both for n in ses.arm[h]]
    look = NS._Look(ses, MINE.finder(ses), joints, dict(q, **fingers), (ses.root_R, ses.root_p), tuple(paths))
    _a, o, what = look.gaps(np.array([[q[n] for n in joints]]))
    if o[0] < 0.0:                                          # (as a move is let through: own_move)
        return look.what(what[0])
    if ses.model_margin(dict(q, **fingers), loads=False) < S.BALANCE_MARGIN_M:
        return "balance"
    return "" if NS._self_gap(ses, dict(q, **fingers), both) >= 0.0 else "the two arms"


def _way(ses, q, q1, joints, task, keep, idle=None) -> str:
    """'' or what is wrong with the WAY of one hand from joints q to q1, asked of the finder that move() asks (around.look): a way short of the goal, or none found, is no way there.
    12-23 by hand (50 mL tube in its rack, right hand on the cap): the end places fitted with 27 mm between the hands, and move() found no way for the left hand, 2 of 2."""
    Q = np.linspace([q[n] for n in joints], [q1[n] for n in joints], WAY_POSES)
    goal = [(task.side, ses.RAc.T @ (task.p1 - ses.pAc), ses.RAc.T @ task.R1)]
    idle = idle if idle and any(n in joints for n in S.COLUMN_JOINTS) else None      # (the empty other hand goes with the trunk and may be kept out of the way, as in around.look)
    w = MINE.finder(ses).way(list(joints), dict(q), Q, goal, (ses.root_R, ses.root_p), dt=ses.dt, keep=keep, idle=idle)
    if w is None:
        return ""
    if w.Q is not None and not w.goals:
        q1.update({n: float(v) for n, v in zip(w.joints or joints, w.Q[-1])})        # (where that way ends: the other arm may have made room)
        return ""
    who = (w.info.get("in_the_way") or ["something"])[0]
    return f"no way there: {MINE.plain(who)}"


def two_moves(ses, first, second, paths) -> tuple:
    """(joints or None, '' or what is wrong): the first hand brought there by a move, closed; then the second by a move that keeps the first where it is (session._do_move)."""
    h1, h2 = first["hand"], second["hand"]
    t1, t2, q = _task(ses, first), _task(ses, second), ses.qdict(ses.tgt)
    lean, trunk = S.WAIST_PITCH_JOINT, list(ses.torso)
    for joints in ([n for n in trunk if n != lean] + ses.arm[h1], trunk + ses.arm[h1]):
        ok, q1 = ses._ik_model([t1], joints, q, seeds=ses._seeds({h1}))[:2]
        if ok:
            break
    else:
        return None, "out of reach"
    j1 = joints
    f1, f2 = _fingers(h1, first["shape"], first["wide_m"], 1.0), _fingers(h2, second["shape"], second["wide_m"], 0.0)
    asked = None
    why = "out of reach with the other hand kept there"
    for joints, tasks in ((list(ses.arm[h2]), [t2]), ([n for n in trunk if n != lean] + ses.arm[h2] + ses.arm[h1], [t2, t1]), (trunk + ses.arm[h2] + ses.arm[h1], [t2, t1])):
        ok, q2 = ses._ik_model(tasks, joints, q1, seeds=ses._seeds({t.side for t in tasks}))[:2]
        if ok:
            w = _free(ses, q2, (h2, h1), {**f1, **f2}, paths)
            if not w and asked is None:                      # (the first hand's way is the same for all three)
                asked = _way(ses, dict(q, **_fingers(h1, first["shape"], first["wide_m"], 0.0)), q1, j1, t1, False, h2)
                if asked:
                    return None, asked + f" ({h1} hand)"
            w = w or _way(ses, dict(q1, **f1, **f2), q2, joints, t2, len(tasks) > 1)
            if not w:
                return q2, ""
            why = w
    return None, why


def in_one_grip(ses, place, joints, axis_xy) -> int:
    """Deg: how far the arm turns the hand about the cap's axis from this place before it has to let go, as turn(regrip=True) reckons it (regrip._Arc), with trunk and arm at `joints` (by name).
    12-24 by hand on a 20 mL vial.  About 0.3 s a place."""
    from . import regrip as RG, session as SM

    t = _task(ses, place)
    c = np.array([axis_xy[0], axis_xy[1], float(place["z"])])       # (an earlier check: round the cap, as turn() does; place["p"] is the hand's own point, 32 to 44 mm beside it)
    axis = np.asarray(ses.RA, float).T @ np.array([0.0, 0.0, 1.0])
    arc = RG._Arc(ses, place["hand"], SM._Task(t.side, t.local, t.p1.copy(), t.R1.copy(), t.p1, t.R1), axis, c)
    arc.q = {**ses.qdict(ses.tgt), **joints}
    arc.x0 = np.clip(np.array([arc.q[n] for n in arc.joints]), arc.lo, arc.hi)
    A = arc.best(-1.0, 2 * math.pi)[0]
    return int(round(math.degrees(float(max(A) - min(A)))))


def _near_the_cap(ses, A, cap, wall, room_w, okc, pair, paths, axis_xy, most=3) -> tuple:
    """(the pair with the hand at the wall, turned as in `pair`, as near to the cap as the other one still goes round it SWING_DEG (or as far as there), the places at the cap that go with it: room beside it, and
    that hand gets there by itself: {index: how far the arm turns the cap there in one grip, deg}).  At most `most` places are followed to the end; none: the pair as it was."""
    i, j = pair[:2]
    w, need = wall[j], min(SWING_DEG, pair[3])
    some = [x for x, c in enumerate(wall) if room_w[x] and x != j and (c["hand"], c["way"], c["yaw"]) == (w["hand"], w["way"], w["yaw"]) and c["z"] >= w["z"] - 1e-9 and c["shape"] in STEADY]
    some.sort(key=lambda x: (STEADY.index(wall[x]["shape"]), -wall[x]["z"]))
    for x in some:                                           # (from the cap downwards: the first that fits)
        if A.gap(i, x) < GAP_M or A.turns(i, x) < need:
            continue
        most -= 1
        way = next((who for first, second, who in ((wall[x], cap[i], "wall"), (cap[i], wall[x], "cap")) if two_moves(ses, first, second, paths)[0] is not None), None)
        if way:
            pair, j = (i, x, round(1e3 * A.gap(i, x), 1), A.turns(i, x), way), x
        if way or most <= 0:
            break
    some = [int(x) for x in np.nonzero(okc)[0] if cap[x]["hand"] != wall[j]["hand"] and A.gap(int(x), j) >= GAP_M]
    got = there(ses, [cap[x] for x in some], np.ones(len(some), bool), paths) if some else {}
    arcs, out = {}, {}
    for x in sorted(got):                                    # (of one shape, pitch and turn the height does not matter)
        c = cap[some[x]]
        k = (c["shape"], c["ypr"])
        if k not in arcs:
            arcs[k] = in_one_grip(ses, c, got[x], axis_xy)
        out[some[x]] = arcs[k]
    return pair, out


def look(ses, cap, wall, paths, axis_xy, limit_s=30.0, most=6, enough=3, beside=False) -> dict:
    """cap, wall: places of the hands (see above) at the cap and on the wall; axis_xy: the vessel's axis (action frame); paths: prim paths of the vessel and its cap.  {"cap": {index: True}, "wall": {..}: those a hand
    has room at and gets to; "pairs": [(cap index, wall index, gap mm, deg, the hand that goes there first)] of the ones in which both hands stand at once; "why": what stopped the others; "s"}.  The hands alone
    are held against each other first (all pairs); only then is the body asked, and the finder for `most` pairs at most: counts, not seconds, so that the answer does not hang on how busy the machine is
    (limit_s only guards against a look that never ends)."""
    t0 = time.time()
    okc, okw = alone(ses, cap, paths), alone(ses, wall, paths)
    room_w = okw
    okw = thin(wall, okw, 3)                                 # (the lowest a hand has room at the wall is the farthest from the one at the cap)
    out = {"cap": [], "wall": [], "cap_room": int(okc.sum()), "wall_room": int(okw.sum()), "pairs": [], "asked": 0, "tried": 0, "met": 0, "least": None, "why": {}}
    qw, groups = {}, {}
    for j in np.nonzero(okw)[0]:                             # at the wall: of each hand, shape, way and height the turn nearest to the shoulder's line that serves
        c = wall[j]
        groups.setdefault((c["hand"], c["shape"], c["way"], c["z"]), []).append(int(j))
    for first in (True, False):                              # (the others all at once: each round of its own takes new pictures of the room for every shape)
        js = [x for v in groups.values() for x in (v[:1] if first else v[1:] if v[0] not in qw else [])]
        if js:
            qw.update({js[x]: q for x, q in there(ses, [wall[j] for j in js], np.ones(len(js), bool), paths).items()})
    A, left, hands = Apart(ses, cap, wall, axis_xy), [], {wall[j]["hand"] for j in qw}
    for h in ("left", "right"):                              # a hand at the cap, the other on the wall
        ii = [int(i) for i in np.nonzero(okc)[0] if cap[i]["hand"] == h]
        jj = [int(j) for j in np.nonzero(okw)[0] if wall[j]["hand"] != h and wall[j]["hand"] in hands]
        if not ii or not jj:
            continue
        low, high = A.table(ii, jj)
        g = np.where(low >= 0.0, low, high)                  # (apart by at least that much; or meeting by at least that much)
        for a, b in np.argwhere((low < 0.0) & (high >= 0.0)):
            g[a, b] = A.gap(ii[a], jj[b])
        if (g < 0.0).all():                                  # (how much the best pair meets by: the exact gap of those that may be it)
            a, b = np.unravel_index(np.argsort(-g, axis=None)[:20], g.shape)
            x = [A.gap(ii[m], jj[n]) for m, n in zip(a, b)]
            out["least"] = max([*x, *([] if out["least"] is None else [out["least"]])])
        out["tried"] += int(g.size)
        out["met"] += int((g < 0.0).sum())
        for a, b in np.argwhere(g >= 0.0):
            i, j = ii[a], jj[b]
            left.append((not A.crossed(i, j), float(g[a, b]), i, j, (cap[i]["hand"], cap[i]["shape"], cap[i]["way"], wall[j]["shape"], wall[j]["way"])))
    left.sort(key=lambda v: (not v[0], -round(v[1], 6), v[2], v[3]))
    if left:
        out["least"] = left[0][1]
    kinds, rows = {}, []                                     # the kinds by turns, so that one kind with much air does not fill the batches
    for v in left:
        n = kinds[v[4], v[0]] = kinds.get((v[4], v[0]), 0) + 1
        rows.append((not v[0], n, v))
    rows.sort(key=lambda x: x[:2])
    left, kinds = [v for _c, _n, v in rows], {}
    out["apart"], out["looked"], best, gets = len(left), 0, [], {"cap": {}, "wall": {j: True for j in qw}}
    for _ in range(BATCHES):                                 # those of which each hand by itself gets to its place
        some, left = left[:BATCH], left[BATCH:]
        if not some or len(best) >= MOST_PAIRS or best and best[0][0]:
            break
        out["looked"] += len(some)
        for kind, n, cands in (("wall", 2, wall), ("cap", 1, cap)):
            need = sorted({v[n + 1] for v in some} - set(gets[kind]))
            got = there(ses, [cands[x] for x in need], np.ones(len(need), bool), paths) if need else {}
            gets[kind].update({x: m in got for m, x in enumerate(need)})
            some = [v for v in some if gets[kind][v[n + 1]]]
        for free, g, i, j, k in some:                        # of a kind the PER_TURNED with the most air, the hand on the wall turned differently
            y = kinds.setdefault((k, free), set())
            if len(y) < PER_TURNED and wall[j]["yaw"] not in y and len(best) < MOST_PAIRS:
                y.add(wall[j]["yaw"])
                best.append((free, g, i, j))
    qc = {i for i, x in gets["cap"].items() if x}
    if not qc and okc.any():                                  # (no pair: whether a hand gets to the cap at all)
        some = [int(i) for i in np.nonzero(okc)[0]]
        qc = {some[x] for x in one_hand(ses, [cap[i] for i in some], paths)}
    out["cap"], out["wall"], out["both_reach"] = sorted(qc), sorted(j for j, x in gets["wall"].items() if x), len(best)
    done = 0
    for t, _free_, g, i, j in sorted(((A.turns(i, j), c, g, i, j) for c, g, i, j in best), key=lambda x: (not x[1], -min(x[0], 120), -x[2])):
        if out["asked"] >= most or time.time() - t0 > limit_s:
            break
        out["asked"] += 1
        done += 1
        for first, second, who in ((wall[j], cap[i], "wall"), (cap[i], wall[j], "cap")):
            q, w = two_moves(ses, first, second, paths)
            if q is not None:
                out["pairs"].append((i, j, round(1e3 * A.gap(i, j), 1), t, who))
                break
        else:
            out["why"][w] = out["why"].get(w, 0) + 1
        if len(out["pairs"]) >= enough:
            break
    if beside and out["pairs"]:                              # HOST2_WALL_FREE=3: not the place with the most air (the lowest: the vial leaned there), but the one nearest to the cap that leaves its hand the swing
        out["pairs"][0], out["beside"] = _near_the_cap(ses, A, cap, wall, room_w, okc, out["pairs"][0], paths, axis_xy)
    out["cut"] = bool(left) or done < len(best)
    out["s"] = round(time.time() - t0, 2)
    return out
