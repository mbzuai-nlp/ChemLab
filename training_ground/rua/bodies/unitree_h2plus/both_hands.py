"""Can this hand be there, and can both hands be at two places at once?  The H2 Plus's side of rua/skills/_wall.py (HOST2_WALL_FREE=1).

The search is the first body's file (rua/bodies/unitree_g1d_dex3/both_hands.py), loaded once more with this body's finder, shapes and arms in place of its own, as startreach.py does it; written out
here is what differs: each hand has its own grasp point, the finder's root is the pelvis, the names of the links, and how two moves bring two hands to two places.  Nothing moves."""
from __future__ import annotations

import importlib.util
import types

import numpy as np

from rua.bodies._twohand import around as AR
from rua.bodies.unitree_g1d_dex3 import both_hands as OTHER

from . import around as MINE
from . import nearstart as NS
from . import spec as S
from . import startreach as SR
from .session import R_REF

OVER = ("_hand_C_MC",) + tuple(f"_{f}_{p}" for f in ("index", "middle", "ring", "pinky") for p in ("MCP_VL", "PP"))      # the palm and the fingers' first pieces (host2/bodies.H2Plus.OVER_LINKS)


class Here(NS.View):
    """The session for the first body's pictures of one hand at its place now: the root is the pelvis itself, the trunk's joints the waist's, the grasp point that of `hand`."""

    def __init__(self, ses, hand=None):
        super().__init__(ses)
        self.__dict__["hand_asked"] = hand

    root_R = property(lambda self: MINE.root_w(self.ses)[0])
    root_p = property(lambda self: MINE.root_w(self.ses)[1])
    torso = property(lambda self: list(self.ses.waist))
    grasp_local = property(lambda self: np.asarray(S.GRASP_POINT[self.hand_asked or "left"], float))


def hand_from_here(ses, side, _root, fingers, of=(), held=False):
    """startreach.Hand from where the feet are (its root is their place; the pictures' the pelvis)."""
    ses = getattr(ses, "ses", ses)
    return SR.Hand(ses, side, ("here", ses.root_R, ses.root_p), fingers, of, held=held)


def _palm(ses, c) -> tuple:
    """(R, p) of the palm link in the world."""
    Rh = ses.RA @ np.asarray(c["R"], float) @ R_REF
    return Rh, ses.oA + ses.RA @ np.asarray(c["p"], float) - Rh @ np.asarray(S.GRASP_POINT[c["hand"]], float)


def _balls(ses, h, shape, wide, u):
    """The balls of the links that go with the palm (palm, fingers, the last wrist link), palm link frame, joined into (n, 4)."""
    ses = NS.View(ses)
    b = MINE.finder(ses.ses).b
    T, _ = ses.fk(dict(ses.qdict(), **N._fingers(h, shape, wide, u)))
    Rp, pp = T[ses.palm[h]]
    rows = [np.concatenate([((s[:, :3] @ T[n][0].T + T[n][1]) - pp) @ Rp, s[:, 3:4]], 1) for n, s in b["spheres"].items() if n in T and (NS.of_hand(h, n) or n.startswith(f"{h}_wrist"))]
    return np.concatenate(rows)


def _ik(ses, q, joints, hands) -> dict | None:
    """The joints that bring each (side, xyz, R of the palm link; action frame) there, the others as in q, the nearest to q; None: there is no such pose."""
    ses = getattr(ses, "ses", ses)
    f = MINE.finder(ses)
    lim, nom = f.b["limits"], [q[n] for n in joints]
    mv = AR.Moving(f.b["tree"], q, joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])
    kept = {n for n in joints if any(n in ses.arm[s] for s, *_x in hands[1:])}                 # the hand that stays starts where it is
    trunk = [{}] + ([{"waist_pitch_joint": lean, "waist_yaw_joint": turn} for _h, lean, turn in NS.N.SEEDS_TORSO] if any(n in ses.waist for n in joints) else [])
    X0 = np.array([[(tr if n in ses.waist else {} if n in kept else sd).get(n, q[n]) for n in joints] for tr in trunk for sd in [{}, *f.b["seeds"][:4]]])
    Rp, pb = ses._pelvis_R(), ses._pelvis_b()
    g = [(np.tile(Rp.T @ (np.asarray(p, float) - pb), (len(X0), 1)), np.tile(Rp.T @ np.asarray(R, float), (len(X0), 1, 1))) for _s, p, R in hands]
    X, ok = mv.solve(X0, [f.b["palms"][s] for s, *_x in hands], g, [S.IK_WAIST_COST if n in ses.waist else 1.0 for n in joints], iters=80, null=0.05)
    if not ok.any():
        return None
    k = np.nonzero(ok)[0]
    return dict(zip(joints, [float(v) for v in X[k[int(np.argmin(np.abs(X[k] - np.array(nom)).sum(1)))]]]))


def two_moves(ses, first, second, paths) -> tuple:
    """(joints or None, '' or what is wrong): the first hand brought there by a move (waist and arm), closed; then the second by a move that keeps the first where it is: its arm alone, or the waist and both
    arms.  The joints are the model's; the first body asks its move's own search, this body's move steers as it goes, so a pair named here is one that exists, not the one a move must take."""
    s = getattr(ses, "ses", ses)
    h1, h2 = first["hand"], second["hand"]
    a, b = ((c["hand"], c["p"], np.asarray(c["R"], float) @ R_REF) for c in (first, second))
    q = MINE.qdict(s, s.q_cmd)
    got = _ik(s, q, list(s.waist) + list(s.arm[h1]), [a])
    if got is None:
        return None, "out of reach"
    q1, why = dict(q, **got), "out of reach with the other hand kept there"
    f = {**N._fingers(h1, first["shape"], first["wide_m"], 1.0), **N._fingers(h2, second["shape"], second["wide_m"], 0.0)}
    for joints, hands in ((list(s.arm[h2]), [b]), (list(s.waist) + list(s.arm[h2]) + list(s.arm[h1]), [b, a])):
        got = _ik(s, q1, joints, hands)
        if got is not None:
            w = _free(s, dict(q1, **got), (h2, h1), f, paths)
            if not w:
                return dict(q1, **got), ""
            why = w
    return None, why


def _free(ses, q, both, fingers, paths) -> str:
    """'' or what is wrong with waist and both arms at q, the fingers so: the room, the body itself, balance."""
    at = Here(ses)
    joints = list(at.torso) + [n for h in both for n in at.arm[h]]
    look = NS.N._Look(at, MINE.finder(at.ses), joints, dict(q, **fingers), (at.root_R, at.root_p), tuple(paths))
    _a, o, what = look.gaps(np.array([[q[n] for n in joints]]))
    if o[0] < 0.0:
        return look.what(what[0])
    if at.model_margin(dict(q, **fingers)) < S.BALANCE_MARGIN_M:
        return "balance"
    return "" if NS.N._self_gap(at, dict(q, **fingers), both) >= 0.0 else "the two arms"


def shared(other, name):
    """The first body's file `other`, loaded once more with this body's parts."""
    p = importlib.util.spec_from_file_location(f"rua.bodies.unitree_g1d_dex3._{name}_h2plus", other.__file__)
    m = importlib.util.module_from_spec(p)
    p.loader.exec_module(m)
    m.MINE = m.AW = types.SimpleNamespace(finder=lambda ses: MINE.finder(getattr(ses, "ses", ses)), on=MINE.on)
    m.S, m.SR = NS.N.S, types.SimpleNamespace(Hand=hand_from_here)
    return m


N = shared(OTHER, "both_hands")
N.NS, N.OVER, N._palm, N._balls, N.two_moves, N._free = NS.N, OVER, _palm, _balls, two_moves, _free
own_of, profile, thin, between = N.own_of, N.profile, N.thin, N.between
N.PER_KIND = 20            # pairs of a kind held against each other (the first body: 120): this hand has more grips and ways, so more kinds, and 395 balls a hand


class Apart(N.Apart):
    """The same gap between the two hands, found sooner: each hand's balls in GROUPS, each with one ball round it; only the balls of groups that can hold the least gap are looked at."""

    GROUPS = 40

    def groups(self, c, u):
        """(the hand's balls in the order of their groups, one ball round each group, the first ball of each group), palm frame."""
        k = ("groups", c["hand"], c["shape"], c["wide_m"], u)
        if k not in self.kept:
            b = self.balls(c, u)
            far, at = np.linalg.norm(b[:, :3] - b[0, :3], axis=1), [0]
            while len(at) < min(self.GROUPS, len(b)):
                at.append(int(far.argmax()))
                far = np.minimum(far, np.linalg.norm(b[:, :3] - b[at[-1], :3], axis=1))
            of = np.linalg.norm(b[:, None, :3] - b[None, at, :3], axis=2).argmin(1)
            by = np.argsort(of, kind="stable")
            ids, first = np.unique(of[by], return_index=True)
            b = b[by]
            round_ = [np.append(m := x[:, :3].mean(0), (np.linalg.norm(x[:, :3] - m, axis=1) + x[:, 3]).max()) for x in np.split(b, first[1:])]
            self.kept[k] = b, np.array(round_), np.append(first, len(b))
        return self.kept[k]

    def put(self, kind, i, u):
        if ("put", kind, i, u) not in self.at:
            c = (self.cap if kind == "cap" else self.wall)[i]
            b, r, first = self.groups(c, u)
            W = _palm(self.ses, c)
            self.at["put", kind, i, u] = N._put(b, W), N._put(r, W), first
        return self.at["put", kind, i, u]

    def gap(self, i, j) -> float:
        B, best = self.put("wall", j, 1.0), 9.0
        for u in (0.0, 1.0):
            A = self.put("cap", i, u)
            low = np.linalg.norm(A[1][:, None, :3] - B[1][None, :, :3], axis=2) - A[1][:, None, 3] - B[1][None, :, 3]       # no ball of the two groups is nearer than this
            a, b = np.unravel_index(int(low.argmin()), low.shape)
            best = min(best, between(A[0][A[2][a]:A[2][a + 1]], B[0][B[2][b]:B[2][b + 1]]))
            near = low < best
            if near.any():
                a, b = np.nonzero(near.any(1))[0], np.nonzero(near.any(0))[0]
                best = min(best, between(np.concatenate([A[0][A[2][x]:A[2][x + 1]] for x in a]), np.concatenate([B[0][B[2][x]:B[2][x + 1]] for x in b])))
        return best


N.Apart = Apart


def paths_of(ses, names) -> tuple:
    return N.paths_of(getattr(ses, "ses", ses), names)


def outline(ses, path, zs) -> np.ndarray:
    return N.outline(getattr(ses, "ses", ses), path, zs)


def alone(ses, cands, paths) -> np.ndarray:
    return N.alone(Here(ses), cands, paths)


def there(ses, cands, ok, paths) -> dict:
    return N.there(Here(ses), cands, ok, paths)


def one_hand(ses, cands, paths, enough=1) -> list:
    return N.one_hand(Here(ses), cands, paths, enough)


def look(ses, cap, wall, paths, axis_xy, limit_s=30.0, most=6, enough=3) -> dict:
    return N.look(Here(ses), cap, wall, paths, axis_xy, limit_s=limit_s, most=most, enough=enough)
