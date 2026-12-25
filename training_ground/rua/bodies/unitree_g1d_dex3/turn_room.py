"""HOST2_ARM_ROOM, default 0: of the ways an arm can go round with the hand, the one with room.  The hand's own arc is given (it turns about a line), the arm has joints more than that needs:
where elbow, forearm, head and trunk pass is free.  The turn's plan takes the nearest joints and does not look at the room (led.py: "the room is not looked at"); in run4's first 5300 calls 164 turns in 38
tries ended because an arm link or the head met something fixed (nitrogen's valve head 57 in 11, a pump beside the pour 46 in 7, holders beside a cap 39 in 8).  Here the planned way is looked at once with the
finder every move uses.  Met on it: joint solutions of the arc's far end that stand clear are looked for from several places of waist and elbow, the way is planned toward the nearest of them, and the one that
goes furthest before it meets something is taken.  It only chooses between ways of the same arc: nothing is refused, no word changes, and with nothing better the turn goes as before.
Not looked at: the turning hand itself (it stands the same on every way), a door on its hinge (what the hand holds swings with it), the arcs of a turn with regrip."""
from __future__ import annotations

import os

import numpy as np

SHARES = (1.0, 0.75, 0.5)                # ends looked at, as shares of the arc
WAIST_RAD = (0.0, 0.8, -0.8, 1.6, -1.6)  # where the waist's turn starts from in the search
LEAN_RAD = (None, 0.05, 0.45)            # ... and its lean (None: as now)
TRIES, APART_RAD = 4, 0.2                # so many end poses, the nearest to the joints now first, are planned toward; two are different when a joint differs by this
GAP_M = 0.003                            # room wanted at the end pose (the links are balls that bulge out 1.5 .. 4 mm)
MET_M = 0.002                            # met: this much inside, and this much deeper than where the turn begins
MORE_DEG = 5.0                           # another way counts when it goes this much further


def on() -> bool:
    return os.environ.get("HOST2_ARM_ROOM", "0") == "1"


def _hold(ses):
    from . import around as AW

    held = {s: ses.gripped(s) for s in ("left", "right")}
    return {s: [ses.objects[o] for o in (h, h + "_cap", *ses.fitted(h), *AW.jaws(h)) if o in ses.objects and (o != h + "_cap" or AW._cap_sits(ses, h))] for s, h in held.items() if h}


class Room:
    """One picture of the room for a turn of one hand: how far a joint way goes before arm, head or trunk meets something."""

    def __init__(self, ses, side, joints, q0):
        from . import around as AW

        self.joints, self.f, hold = joints, AW.finder(ses), _hold(ses)
        q = ses.qdict()
        q.update({n: float(q0[n]) for n in joints})
        self.mv, self.sc = self.f.picture(joints, q, (ses.root_R, ses.root_p), held=hold, palm_w={s: AW._world(ses, s) for s in hold})
        sc, palm = self.sc, self.mv.link[self.f.b["palms"][side][0]][0]
        self.x0 = np.array([q[n] for n in joints])
        T = np.minimum(sc.pairs(self.x0[None])[0], 0.0) - MET_M
        T[sc.ghost] = -1.0
        T[sc.skip_own[:, None] & sc.own[None]] = -1.0
        T[(sc.lf == palm) | sc.is_held] = -1.0          # the hand (and what hands hold): the same on every way
        self.met = sc.req(T)
        G = np.where(T > -1.0, np.minimum(T + MET_M + GAP_M, GAP_M), -1.0)
        self.room = sc.req(G)

    def share(self, Q) -> float:
        """The share of the way's points before the first one that meets something."""
        v, _l, _p = self.sc.clear(np.asarray(Q, float), self.met, stop=False)
        bad = np.nonzero(v < 0.0)[0]
        return 1.0 if not len(bad) else max(0.0, (int(bad[0]) - 1) / max(1, len(Q) - 1))

    def stands(self, X):
        return self.sc.clear(X, self.room, stop=False)[0] >= 0.0


def _ends(ses, R, sides, joints, q0, goals):
    """Joint poses of the goals (hand poses in the action frame) that stand clear, different from each other, the nearest to q0 first."""
    from . import spec as S

    now, lean = np.array([q0[n] for n in joints]), getattr(S, "WAIST_PITCH_JOINT", None)
    yaw = ([n for n in ses.torso if "torso" in n] or list(ses.torso[-1:]))[-1]           # (as led.py names it)
    starts = [now] + [np.array([{**q0, **sd, yaw: y, **({} if l is None or lean not in q0 else {lean: l})}[n] for n in joints])
                      for sd in ({}, *ses._seeds(set(sides)), *ses._elbow_seeds(set(sides))) for y in WAIST_RAD for l in LEAN_RAD]
    b, n = R.f.b, len(starts)
    X, ok = R.mv.solve(np.array(starts), [(b["palms"][s][0], tuple(float(v) for v in ses.grasp_local)) for s in sides],
                       [(np.repeat((ses.RAc.T @ (np.asarray(p, float) - ses.pAc))[None], n, 0), np.repeat((ses.RAc.T @ np.asarray(M, float))[None], n, 0)) for p, M in goals],
                       [b["cost"].get(j, 1.0) for j in joints], iters=120, null=0.0)
    X = X[ok]
    X = X[R.stands(X)] if len(X) else X
    out = []
    for x in X[np.argsort(((X - now) ** 2).sum(1))] if len(X) else ():
        if all(np.abs(x - y).max() > APART_RAD for y in out):
            out.append(x)
    return out[:TRIES]


def clearer(ses, side, task, ref, m, now, deg):
    """_clearer(), or now when the finder is off, was told to go straight, or fails: a turn never ends because of this look."""
    from . import around as AW

    if not AW.on() or getattr(ses, "go_straight", False):
        return now
    try:
        return _clearer(ses, side, task, ref, m, now, deg)
    except Exception as e:  # noqa: BLE001 - as before, and it is written down
        ses.log(f"turn_room: {type(e).__name__}: {e}")
        return now


def _clearer(ses, side, task, ref, m, now, deg):
    """now = (Q, share, joints, tasks) as the turn control planned it (m: points of the whole arc): the same, or another way of the same arc that goes further before it meets something."""
    from .session import OTHER

    Q, have, _j, _t = now
    if len(Q) < 2:
        return now
    held = ses.gripped(OTHER[side]) or ses.on_fixed(OTHER[side])
    tasks = [task] + ([ses._keep_task(OTHER[side])] if held else [])
    joints, q0 = list(ses.torso) + list(ses.arm[side]) + (list(ses.arm[OTHER[side]]) if held else []), ses.qdict(ses.tgt)
    if any(n not in joints for n in now[2]):
        return now
    R = Room(ses, side, joints, q0)

    def whole(Q, js):
        F = np.repeat(np.array([q0[n] for n in joints])[None], len(Q), 0)
        F[:, [joints.index(n) for n in js]] = Q
        return F
    far = lambda Q, js: R.share(whole(Q, js)) * (len(Q) - 1) / m  # noqa: E731 - the share of the whole arc made with room
    best, got = far(Q, now[2]), now
    want = max(have, (len(Q) - 1) / m)
    for s1 in SHARES:
        if s1 * abs(deg) <= best * abs(deg) + MORE_DEG:
            break
        for x in _ends(ses, R, [t.side for t in tasks], joints, q0, [ref(t, s1) if t is task else t.ref(s1) for t in tasks]):
            j = max(2, int(round(s1 * m)))
            at = lambda t, z: ref(t, z * s1) if t is task else t.ref(z * s1)  # noqa: E731
            P, s = ses._plan(tasks, joints, q0, at, q_goal=dict(zip(joints, map(float, x))), m=j)
            if s < 1.0:
                continue
            if j < m:                                    # and on from there as far as it goes: the whole arc stays the order
                P2, _s = ses._plan(tasks, joints, dict(q0, **dict(zip(joints, map(float, P[-1])))), lambda t, z: ref(t, s1 + z * (1.0 - s1)) if t is task else t.ref(s1 + z * (1.0 - s1)), m=m - j)
                P = np.vstack([P, P2[1:]]) if len(P2) > 1 else P
            if (len(P) - 1) / m < want - 1e-9:           # never a way whose joints end before today's
                continue
            k = far(P, joints)
            if k * abs(deg) > best * abs(deg) + MORE_DEG:
                best, got = k, (P, 1.0 if len(P) - 1 >= m else (len(P) - 1) / m, joints, tasks)
            if best >= 1.0 - 1e-9:
                return got
        if got is not now:
            break
    return got
