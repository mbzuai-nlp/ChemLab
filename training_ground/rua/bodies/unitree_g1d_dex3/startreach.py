"""Can this hand be at these places from there?  (asked by rua/host2/labtask/start_reach.py, HOST2_START_REACH=1.)

For one place of the wheels and one hand: joint angles of arm and trunk for many palm poses at once, then the planner's own model of the room (nearstart.py: the same inverse kinematics, the same
balls and boxes) says which of them stand clear, and the body's own balance and the room between its arm and its trunk.  Nothing moves."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rua.bodies._twohand import around as AR, heldroom as HR

from . import around as MINE
from . import nearstart as NS
from . import spec as S

GAP_M = 0.0015             # as at a part's handle (nearstart PART_GAP_M): palm, fingers and the whole arm keep this much from the room
FAR_M = 1.10               # further from the wheels' middle than this no arm gets
MOST = 40                  # this many arm poses are held against the room for one place, the easiest first
MOST_CAP = 80              # round a cap (18 turns of the hand, three postures each): all of them
JUMP_RAD = 0.8             # a joint does not go further than this between two poses of one motion


class Hand:
    """One hand, its fingers at given angles, the wheels at one place (label, R, p)."""

    AROUND = MINE                                            # the body's own around.py (heldroom.carried)

    def __init__(self, ses, side, root, fingers, of=(), tucked=False, held=False):
        self.ses, self.side, self.root, self.fin, self.held = ses, side, root, MINE.finder(ses), held
        b, lim = self.fin.b, self.fin.b["limits"]
        self.joints = list(b["torso"]) + list(b["arms"][side])
        self.q = dict(ses.qdict(), **fingers)
        if tucked:                                           # the other arm in at the body (else as it is now)
            o = "right" if side == "left" else "left"
            self.q.update(zip(b["arms"][o], S.TUCKED_ARM_RAD[o]))
        self.mv = AR.Moving(b["tree"], self.q, self.joints, [lim[n][0] for n in self.joints], [lim[n][1] for n in self.joints])
        self.cost = [b["cost"].get(n, 1.0) for n in self.joints]
        self.palm = [(b["palms"][side][0], (0.0, 0.0, 0.0))]
        self.of, self._look = of, None

    def look(self):
        if self._look is None:
            self._look = NS._Look(self.ses, self.fin, self.joints, self.q, (self.root[1], self.root[2]), self.of, HR.carried(self.ses, self.side, self.AROUND) if self.held else None)
        return self._look

    def _seeds(self, high):
        out, b = [], self.fin.b
        for i, (h, lean, turn) in enumerate(NS.SEEDS_TORSO + (NS.SEEDS_HIGH if high else ())):
            for a in (([{}] + list(b["seeds"][:3])) if i == 0 else list(b["seeds"][:2])):
                x = {n: self.q[n] for n in self.joints}
                x.update({n: v for n, v in a.items() if n in x})
                if h is not None:
                    x.update({n: h / 2 for n in S.COLUMN_JOINTS})
                    x[S.WAIST_PITCH_JOINT], x[S.WAIST_YAW_JOINT] = lean, turn
                out.append([x[n] for n in self.joints])
        return np.array(out)

    def _there(self, R, p):
        """World -> the wheels' frame."""
        return np.asarray(p, float) @ self.root[1] - self.root[1].T @ self.root[2] if np.ndim(p) > 1 else self.root[1].T @ (np.asarray(p, float) - self.root[2]), self.root[1].T @ np.asarray(R, float)

    def solve(self, R, p, X0=None, iters=45):
        """Palm poses (B, 3, 3), (B, 3) in the world -> [(pose index, joints)] that get there; X0: one start each (else the usual ones)."""
        P, Q = self._there(R, p)
        if X0 is not None:
            X, ok = self.mv.solve(X0, self.palm, [(P, Q)], self.cost, iters=iters, null=0.03)
            return X, ok
        near = np.nonzero((np.hypot(P[:, 0], P[:, 1]) < FAR_M) & (P[:, 0] > 0.0))[0]
        if not len(near):
            return np.empty((0, len(self.joints))), np.empty(0, int)
        s = self._seeds(float(P[near, 2].max()) > NS.HIGH_M)
        k = len(s)
        X, ok = self.mv.solve(np.repeat(s[None], len(near), 0).reshape(-1, len(self.joints)), self.palm, [(np.repeat(P[near], k, 0), np.repeat(Q[near], k, 0))], self.cost, iters=iters, null=0.03)
        g = np.nonzero(ok)[0]
        return X[g], near[g // k]

    def easiest(self, X, of, most=3):
        """The `most` easiest different joint rows of each pose, the easiest poses first."""
        kept, out = {}, []
        for i in np.argsort([NS._effort(x, self.joints) for x in X]):
            v = kept.setdefault(int(of[i]), [])
            if len(v) < most and all(np.abs(X[i] - x).max() > 0.15 for x in v):
                v.append(X[i])
                out.append(i)
        return out

    def free(self, X, gap_m=GAP_M):
        """(bool [B], gap to the room (m), what is nearest) for joint rows: the room, the body's own arm against its trunk and its other arm, balance."""
        if not len(X):
            return np.zeros(0, bool), np.zeros(0), []
        a, o, what = self.look().gaps(X)
        ok = np.minimum(o, a if self.of == () else 1.0) >= gap_m
        for i in np.nonzero(ok)[0]:
            q = dict(self.q, **dict(zip(self.joints, X[i])))
            if self.ses.model_margin(q, loads=False) < S.BALANCE_MARGIN_M or NS._self_gap(self.ses, q, (self.side,)) < 0.0:
                ok[i] = False
        return ok, o, what

    def why(self, o, what):
        i = int(np.argmax(o))
        return f"{1e3 * float(o[i]):.0f} mm {self.look().what(what[i])}"


def any_way(h: Hand, poses, most=MOST, gap_m=GAP_M) -> tuple:
    """(which of the poses [(R, p)] the hand can take there, '' or what is wrong with all of them)."""
    if not poses:
        return [], "no pose"
    X, of = h.solve(np.array([r for r, _p in poses]), np.array([p for _r, p in poses]))
    if not len(X):
        return [], "out of reach"
    ix = h.easiest(X, of)[:most]
    ok, o, what = h.free(X[ix], gap_m)
    good = sorted({int(of[i]) for i, k in zip(ix, ok) if k})
    return good, "" if good else h.why(o, what)


def along(h: Hand, motions, most=MOST) -> tuple:
    """motions: [[(R, p), ...]]: poses the hand goes through one after the other.  (index of the first one it can go through whole, '' or what stops the one that gets furthest.)
    The last pose first (that is what mostly fails), then back to the first with the joints of the one after it."""
    X, of = h.solve(np.array([m[-1][0] for m in motions]), np.array([m[-1][1] for m in motions]))
    if not len(X):
        return None, "out of reach"
    ix = h.easiest(X, of)[:most]
    X, of = X[ix], of[ix]
    ok, o, what = h.free(X)
    if not ok.any():
        return None, h.why(o, what)
    X, of, bad = X[ok], of[ok], ""
    for k in range(len(motions[0]) - 2, -1, -1):
        Y, got = h.solve(np.array([motions[i][k][0] for i in of]), np.array([motions[i][k][1] for i in of]), X0=X, iters=30)
        got &= np.abs(Y - X).max(1) < JUMP_RAD
        if not got.any():
            return None, "out of reach on the way"
        Y, of = Y[got], of[got]
        ok, o, what = h.free(Y)
        if not ok.any():
            return None, "on the way " + h.why(o, what)
        X, of = Y[ok], of[ok]
    return int(of[0]), ""


def fingers_now(ses, side) -> dict:
    """The angles of this hand's finger joints as they are."""
    return {n: float(ses.q[i]) for n, i in ses.J.items() if n.startswith(f"{side}_hand_")}


def palm_of(ses, side):
    """(R, p) of the hand frame (what a move places, world) -> (R, p) of the palm link."""
    return lambda R, p: (R @ ses.M[side], p - R @ ses.M[side] @ np.asarray(ses.grasp_local, float))


def tool_grips(ses, side, grips, R, p) -> list:
    """[(fingers, [(R, p)])]: the hand open round a tool in its stand (its pose R, p in the world), one entry per recorded grip of this hand and opening."""
    out = {}
    for g in NS.at_tool(ses, [g for g in grips if g["hand"] == side], R, p):
        h = g["hands"][side]
        out.setdefault(id(h["fingers"]), (g["tool"], h["fingers"], []))[2].append((h["R"], h["p"]))
    return list(out.values())


PINCH_M = 0.045            # the pinch open this wide round a tool (as the facts' narrowest opening tried)


def pinches(ses, side, x, turns, up=(0.0, 0.0, 1.0)) -> tuple:
    """(fingers, [(R, p)]): a level hand, palm to the side, its pinch open PINCH_M with the grip point at x (world), the fingers turned by each of `turns` (deg from straight ahead)."""
    from . import closing as C
    from .session import hand_rotation

    k = "pinch"
    f = S.shape_joint_q(side, k, S.aperture_to_t(k, PINCH_M))
    g = np.asarray(C.of_hand(C.grip_from_point(k), side), float)          # the grip point in the hand frame
    out = []
    for t in turns:
        R = ses.RA @ hand_rotation(float(t), 0.0, 90.0 if side == "right" else -90.0)
        p = np.asarray(x, float) - R @ g                                   # the hand frame's place, then its palm link
        Rp = R @ ses.M[side]
        out.append((Rp, p - Rp @ np.asarray(ses.grasp_local, float)))
    return f, out


def trunk(h: Hand, R, p, c=None) -> dict | None:
    """The easiest free joints for one palm pose (c: of those with the widest swing about it) as posture() names them."""
    X, of = h.solve(np.array([R]), np.array([p]))
    ix = h.easiest(X, of, most=12) if len(X) else []
    ix = [i for i, k in zip(ix, h.free(X[ix])[0]) if k] if ix else []
    if not ix:
        return None
    if c is not None:
        d = swing(h, X[ix], [R] * len(ix), [p] * len(ix), c)
        ix = [i for i, _d in sorted(zip(ix, d), key=lambda x: -min(x[1], 90))]
    q = dict(zip(h.joints, X[ix[0]]))
    return {"height_m": round(sum(q[n] for n in S.COLUMN_JOINTS), 3), "lean_deg": round(math.degrees(q[S.WAIST_PITCH_JOINT]), 1), "turn_deg": round(math.degrees(q[S.WAIST_YAW_JOINT]), 1)}


def step_in(ses, root_pose, station) -> None:
    """The wheels set down there with every joint as it is: the last few centimetres of a placed walk, the hands already up in front."""
    ses.reset(root_pose=root_pose, joint_q=ses.qdict(), station=station)


# ------------------------------------------------------------------------------------------------ caps (HOST2_START_REACH_CAPS)
THIN_CAPS = ({"id": "cap_nip_thin", "shape": "nip", "pitch": 20.0, "roll": 10.7, "width": (0.005, 0.008)},)      # an NMR tube's cap, 6.6 mm: by hand 12-23 (lab 4 k 184 .. 265) two fingertips, pitched 20 deg
SWING_GAP_M = 0.005          # kept to the room by the open hand on its way back, asked of a new place only (seen: 60 of the 78 deg looked for, then a finger at the hood); the present place is taken as it is
STEP_DEG, MOST_DEG = 15, 105             # a stroke is looked at in such steps, this far to either side
AIR_ITEM_M = 0.0005                      # open fingers keep this much from the cap and its vessel (they are drawn 2 mm fatter than they are)


# From the front or the side, the palm upright: where the hand cannot come from above (a tube on a balance's pan under the edge of the opened top door).  The policy turned a 50 mL tube's cap
# off so (run2 slot11 Lc303f15852d); the grip that turned a GL45 cap off by hand (nearstart.py CAP_HELD)
SIDE_CAP = {"id": "cap_side_power", "shape": "power", "pitch": 0.0, "roll": 90.0, "width": (0.026, 0.080), "up": 0.010, "steeper": (0.0,)}


def cap_grips(ses, side, R, p, of, lies=False) -> list:
    """[{"id", "fingers" (open), "closed", "poses": [(R, p)]}]: the ways this hand's grips from above (nearstart.py CAP_GRIPS, taken from caps turned by hand) stand round a cap whose frame
    is (R, p) in the world, each with the narrowest opening that clears it, all round.  of: prim paths of the cap, then of its vessel."""
    width, _zc = NS.size_of(ses, of[0])
    known = THIN_CAPS if width < NS.CAP_GRIPS[1]["width"][0] else NS.CAP_GRIPS if lies else NS.CAP_GRIPS + (SIDE_CAP,)
    out = {}
    for g in NS.around_cap(ses, R, p, of, free=(side,), lies=lies, known=known):
        h = g["hands"][side]
        e = out.setdefault((g["id"], g["lift_mm"]), {})
        e.setdefault(g["open_mm"], {"id": g["id"], "lift_mm": g["lift_mm"], "shape": h["shape"], "fingers": h["fingers"], "poses": []})["poses"].append((h["R"], h["p"]))
    ways, seen = [], set()
    for (i, _l), e in sorted(out.items(), key=lambda x: x[0][1]):                # the lowest that clears it, of each grip
        if i not in seen or lies:
            seen.add(i)
            w = e[min(e)]
            ways.append(dict(w, closed=S.shape_joint_q(side, w["shape"], S.aperture_to_t(w["shape"], width))))
    return ways


def swing_gap(h: Hand) -> float:
    return 0.0 if h.root[0] == "here" else SWING_GAP_M


def swing(h: Hand, X, R, p, c) -> np.ndarray:
    """How far (deg) the arm alone, the trunk still, carries the hand round the upright axis through c (world) from each of the joint rows X, both ways together, every step clear of the
    room: what one grip turns, and what the open hand has to go back.  R, p: the palm pose of each row, world."""
    fixed = [1.0 if n in h.fin.b["arms"][h.side] else 1e4 for n in h.joints]
    c, out = np.asarray(c, float), np.zeros((2, len(X)))
    for k, sign in enumerate((1.0, -1.0)):
        Y, live = np.array(X, float), np.arange(len(X))
        for deg in range(STEP_DEG, MOST_DEG + 1, STEP_DEG):
            a = math.radians(sign * deg)
            A = NS.rz(a)
            P, Q = h._there(np.array([A @ R[i] for i in live]), np.array([c + A @ (p[i] - c) for i in live]))
            Z, ok = h.mv.solve(Y[live], h.palm, [(P, Q)], fixed, iters=30, null=0.02)
            ok = ok & (np.abs(Z - Y[live]).max(1) < 0.7)
            if ok.any():
                item, room, _w = h.look().gaps(Z)
                ok &= (room >= swing_gap(h)) & (item >= 0.0)
            live, Z = live[ok], Z[ok]
            if not len(live):
                break
            Y[live], out[k, live] = Z, deg
    return out.sum(0)


def own_move(h: Hand, R, p) -> tuple:
    """(joints by name or None, '' or what is wrong): those with which the body's own move would bring the palm to (R, p) from the present posture (its own choice of trunk and elbow)."""
    ses, s = h.ses, h.side
    Rh, ph = np.asarray(R) @ ses.M[s].T, np.asarray(p) + np.asarray(R) @ np.asarray(ses.grasp_local, float)
    ok, q = NS._joints_for(ses, s, Rh, ph, h.root, dict(ses.qdict(ses.tgt), **{n: h.q[n] for n in h.q if n not in h.joints}), seeds=ses._seeds({s}))
    if not ok:
        return None, "a move does not get the hand there"
    ok, o, what = h.free(np.array([[float(q[n]) for n in h.joints]]), gap_m=0.0)
    return (q, "") if ok[0] else (None, "as a move brings it there " + h.why(o, what))


def own_way(h: Hand, poses, most=MOST_CAP, tried=6, above=0.0, some=None) -> tuple:
    """any_way (some: its answer where that is known), and one of those poses also as the body's own move takes it (above: and that much straight over it, where the hand comes from): ([its index], '' or what is wrong)."""
    good, why = some or any_way(h, poses, most)
    for i in good[:: max(1, -(-len(good) // tried))]:
        R, p = poses[i]
        why = own_move(h, R, p)[1] or (own_move(h, R, np.asarray(p, float) + [0.0, 0.0, above])[1] if above else "")
        if not why:
            return [i], ""
    return [], why


def own_swing(h: Hand, R, p, c) -> tuple:
    """(deg, '' or what is wrong): from there (own_move) the longest arc of the arm about the upright axis through c (regrip.py, what a turn uses), as far as it is clear of the room."""
    from . import regrip as RG, session as SM

    ses, s = h.ses, h.side
    d, ph = np.asarray(h.root[2], float) - ses.root_p, np.asarray(p) + np.asarray(R) @ np.asarray(ses.grasp_local, float)
    q, why = own_move(h, R, p)
    if q is None:
        return 0, why
    row = lambda v: [float(v[n]) for n in h.joints]      # noqa: E731
    up = ses.RA.T @ np.array([0.0, 0.0, 1.0])
    P0, R0 = ses.RA.T @ (ph - d - ses.oA), ses.RA.T @ np.asarray(R, float)
    arc = RG._Arc(ses, s, SM._Task(s, ses.grasp_local, P0, R0, P0, R0), up, ses.RA.T @ (np.asarray(c, float) - d - ses.oA))
    arc.q = dict(q)
    arc.x0 = np.clip(np.array([q[n] for n in arc.joints]), arc.lo, arc.hi)
    A, Q = arc.best(1.0, math.radians(MOST_DEG))[:2]
    item, room, _w = h.look().gaps(np.array([row(dict(q, **dict(zip(arc.joints, x)))) for x in Q]))
    clear, i0 = (item >= -0.001) & (room >= swing_gap(h)), int(np.argmin(np.abs(A)))
    if not clear[i0]:
        return 0, "the elbow swung over: the arm meets the room"
    i = j = i0
    while i > 0 and clear[i - 1]:
        i -= 1
    while j < len(A) - 1 and clear[j + 1]:
        j += 1
    h.swung = max(0, round(math.degrees(-float(A[i])))), max(0, round(math.degrees(float(A[j]))))      # (closing side, opening side: turn_over.py, HOST2_TURN_CLOSES)
    return round(math.degrees(abs(float(A[j] - A[i])))), ""


def turnable(h: Hand, poses, c, own=True, most=MOST_CAP, tried=8, enough=75) -> tuple:
    """({pose index: deg}, '' or what is wrong with all): the poses [(R, p)] round a cap on its vessel that the open hand can take there, and how far the arm swings from there about the upright
    axis through c.  own: all poses at once first, then the best of them as a move and a turn would do it (own_swing), until one has `enough`; only these are in the answer."""
    X, of = h.solve(np.array([r for r, _p in poses]), np.array([q for _r, q in poses]))
    if not len(X):
        return {}, "out of reach"
    ix = h.easiest(X, of)[:most]
    ok, o, what = h.free(X[ix])
    a = h.look().gaps(X[ix])[0]
    if not ok.any():
        return {}, h.why(o, what)
    if not (ok & (a >= AIR_ITEM_M)).any():
        return {}, f"{1e3 * float(a[ok].max()):.0f} mm the open fingers on the vessel"
    ix = [i for i, k, x in zip(ix, ok, a) if k and x >= AIR_ITEM_M]
    deg, best = swing(h, X[ix], [poses[of[i]][0] for i in ix], [poses[of[i]][1] for i in ix], c), {}
    for i, d in zip(ix, deg):
        best[int(of[i])] = max(best.get(int(of[i]), 0), int(d))
    if not own:
        return {i: d for i, d in best.items() if d}, "" if any(best.values()) else "no more than 0 deg in one grip"
    out, why = {}, ""
    for i in sorted((i for i in best if best[i] >= 2 * STEP_DEG), key=lambda i: -best[i])[:tried]:
        d, w = own_swing(h, *poses[i], c)
        why = why or w
        if d:
            out[i] = d
        if d >= enough:
            break
    return out, "" if out else why or f"no more than {max(best.values())} deg in one grip"


def places() -> dict:
    """Places found before, by step (labtask/start_reach.py key): {"u_m", "v_m", "rank"} or {"none": true}.  Only where to look first: the check is made again every time."""
    global _PLACES
    if _PLACES is None:
        f = Path(__file__).with_name("start_reach.json")
        _PLACES = json.loads(f.read_text())["places"] if f.exists() else {}
    return _PLACES


_PLACES = None
