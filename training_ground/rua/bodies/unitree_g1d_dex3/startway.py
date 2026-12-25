"""Whether a hand with a tool in it gets along the way from one vessel to the next (HOST2_START_WAY; asked by rua/host2/labtask/startway.py).

fits() asks one place; START_REACH asks the points of a verb, each for itself.  In run4 seven held pipettings began where every named point was there and the way between two of them was not: a balance in the
way of the tool, the robot's own trunk in the way of the hand, the receiver out of reach.  Here the hand goes through the places one after the other, each from the joints of the one before as the controls
do it, and in between the joints are looked at every STEP_M: the palm, the wrist, the arm, the trunk, and the held tool with them.  All turns of the hand at once, nothing moves.

Not taken before (took): the tool stands in its stand and goes along as if this hand held it from there."""
from __future__ import annotations

import time

import numpy as np

from . import around as MINE

STEP_M, LEG_M = 0.010, 0.06          # the joints are looked at this often, the hand is solved this often
SOLVES, DEEP_M = 60, 0.004            # iterations; so deep the body itself may be in a thing, as at a goal of move()


def legs(places) -> list:
    """[(p, deep, i)]: the places with points between them every LEG_M, i: the place it leads to.  places: [(p, deep)]: so deep (m) the held tool's balls may be in a thing on the way to p
    (move() lets a held thing go 5 to 9 mm into things: in run4 a pipette was led against the rail of a balance)."""
    out = [(np.asarray(places[0][0], float), places[0][1], 0)]
    for i, (p, deep) in enumerate(places[1:], 1):
        a, b = np.asarray(places[i - 1][0], float), np.asarray(p, float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / LEG_M)))
        out += [(a + (b - a) * k / n, deep, i) for k in range(1, n + 1)]
    return out


class Way:
    """One grip of one hand on one tool, the wheels at one place."""

    def __init__(self, ses, side, paths, root=None, took=None, fingers=None, q=None, leave=()):
        """paths: the tool's prims; took: the hand's frame (R, p), world, when it closed on the tool where that stands (None: it is in the hand now); q: joints to begin from; leave: prims the tool may
        be in (the two vessels: the judges look at that)."""
        self.ses, self.side, f = ses, side, MINE.finder(ses)
        self.root = (ses.root_R, ses.root_p) if root is None else (root[1], root[2])
        self.joints, now = list(ses.torso) + list(ses.arm[side]), ses.qdict()
        q1 = dict(now, **{n: float(q[n]) for n in self.joints if q and n in q}, **(fingers or {}))
        if took is None:
            palm = MINE._world(ses, side)
        else:
            Rp = np.asarray(took[0], float) @ ses.M[side]
            palm = (Rp, np.asarray(took[1], float) - Rp @ np.asarray(ses.grasp_local, float))
        self.f, b = f, f.b
        self.mv, self.sc = mv, sc = f.picture(self.joints, q1, self.root, held={side: list(paths)}, palm_w={side: palm})
        names = {v[0]: l for l, v in mv.link.items()}
        self.body = np.array([not h and names.get(k) is not None and ("_hand_" not in names[k] or names[k] == b["palms"][side][0]) and k >= 0 for k, h in zip(sc.lf, sc.is_held)])
        inside = [i for i, x in enumerate(sc.room.bodies) if any(x == p or x.startswith(p + "/") for p in leave)]
        self.off = np.array(sc.ghost, bool, copy=True)                                  # own parts the simulator does not collide
        self.off[np.ix_(sc.is_held, np.isin(sc.of_body, inside))] = True                # the tool in a vessel's mouth
        self.cost = [b["cost"].get(n, 1.0) for n in self.joints]
        self.start = [[q1[n] for n in self.joints]] + [[{**q1, **s}[n] for n in self.joints] for s in b["seeds"][:3]]

    def solve(self, X, R, p):
        """The joints that bring the hand's frame to (R, p) (world; R, p (B, ..)), from X."""
        Rr, pr = self.root
        Rp = np.asarray(R, float) @ self.ses.M[self.side]
        pp = np.asarray(p, float) - Rp @ np.asarray(self.ses.grasp_local, float)
        return self.mv.solve(X, [(self.f.b["palms"][self.side][0], (0.0, 0.0, 0.0))], [((pp - pr) @ Rr, np.einsum("ij,bjk->bik", Rr.T, Rp))], self.cost, iters=SOLVES, null=0.0)      # (null 0.03 as nearstart has it: 2 to 6 mm short at places session._ik_model reaches: k 180)

    def deep(self, X, tool_m):
        """(how deep the worst thing is over what is allowed (m, <= 0: clear), (link, thing)) of joint rows X; tool_m (rows): so deep the tool may be."""
        sc = self.sc
        D = np.where(self.off[None], 1.0, sc.pairs(np.asarray(X, float), far=0.05))
        w = np.full_like(D, -1.0)
        w[:, self.body] = -D[:, self.body] - DEEP_M
        if sc.is_held.any():
            h = D[:, sc.is_held]
            w[:, sc.is_held] = -h - np.asarray(tool_m, float)[:, None, None]
        k = w.reshape(len(w), -1).argmax(1)
        i, j = np.unravel_index(k, w.shape[1:])
        return w.reshape(len(w), -1)[np.arange(len(w)), k], [(int(a), int(c)) for a, c in zip(i, j)]

    def said(self, pair, over) -> str:
        l = self.sc.links[pair[0]].replace("_link", "")
        try:
            t = self.f.thing(self.sc, pair[1])
        except Exception:  # noqa: BLE001 - a name for the record only
            t = "something"
        return f"{l} {1e3 * over:.0f} mm too deep in {t}"

    def walk(self, turns, limit_s=None) -> list:
        """turns: [(R, places)], all with the same number of places.  -> [(why, i)]: '' and len(places) when the hand gets there, else what is wrong and at which place (or on the way to it).  limit_s: the time it may take
        (seconds, not a clock's time: the bodies' modules may run on a clock of their own, _twohand/fairclock.py)."""
        t0 = time.perf_counter()
        n, m = len(turns), len(self.start)
        ways = [legs(pl) for _R, pl in turns]
        why, out = [None] * n, [("", len(pl)) for _R, pl in turns]
        X = np.repeat(np.array(self.start, float)[None], n, 0).reshape(n * m, -1)
        of, live = np.repeat(np.arange(n), m), np.ones(n * m, bool)
        for k in range(max(len(w) for w in ways)):
            live &= np.array([k < len(ways[i]) for i in of]) | ~live
            ix = np.nonzero(live & np.array([k < len(ways[i]) for i in of]))[0]
            if not len(ix):
                break
            if limit_s is not None and time.perf_counter() - t0 >= limit_s:
                return [("not asked to the end: no time left", ways[i][min(k, len(ways[i]) - 1)][2]) if not o[0] and why[i] is None else o for i, o in enumerate(out)]
            Y, ok = self.solve(X[ix], np.array([turns[of[i]][0] for i in ix]), np.array([ways[of[i]][k][0] for i in ix]))
            say = {int(i): "out of reach" for i, g in zip(ix, ok) if not g}
            Z, who, may = [], [], []
            for j in np.nonzero(ok)[0]:
                p, deep, _i = ways[of[ix[j]]][k]
                n_ = 1 if k == 0 else max(1, int(np.ceil(np.linalg.norm(p - ways[of[ix[j]]][k - 1][0]) / STEP_M)))
                Z += [Y[j]] if k == 0 else [X[ix[j]] + (Y[j] - X[ix[j]]) * u / n_ for u in range(1, n_ + 1)]
                who += [int(ix[j])] * n_
                may += [deep] * n_
            for i, x, pr_ in zip(who, *self.deep(np.array(Z), may)) if Z else ():
                if x > 0.0 and i not in say:
                    say[i] = self.said(pr_, float(x))
            X[ix] = np.where(ok[:, None], Y, X[ix])
            for i in say:
                live[i] = False
            for t in {int(of[i]) for i in say}:
                if not live[of == t].any():                                                  # every way the arm could stand is lost: the last reason
                    out[t] = (next(say[i] for i in say if of[i] == t), ways[t][k][2])
        return out
