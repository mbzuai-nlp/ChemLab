"""HOST2_ARM_FAST (0 = as before, default; 1; 'shadow' = proof mode: both run, the result of the code before stays, every difference is
counted): the arm solver of session.py and kin.py without its NumPy overhead.  The same floating point operations in the same order, so the same bits:
np.cross of two 3-vectors written out, the joint chain of a hand found once, a norm as sqrt(v.v), constant matrices made once,
ndarray.dot for @ (the same BLAS call without the ufunc around it).  A goal the arm cannot
reach is looked for in some 1000 iterations before "no joint solution" is said (2.8 s): that is where it counts."""
from __future__ import annotations

import math
import os

import numpy as np

MODE = os.environ.get("HOST2_ARM_FAST", "0")
STATS = dict(ik=0, compared=0, mismatches=0)
# HOST2_IK_STILL (0 = as before, default; 1; 'shadow' = proof mode: both run, the result of the code before stays, every difference is counted): a goal the arm cannot
# reach ends in a round of a few joint poses that come again bit for bit (77 of 100 starts, after about 31 turns); from there the loop only repeats itself, to its last turn.  It stops there:
# every pose of the round was looked at, a pose is taken as the best only when it is strictly better, so the answer is the same bits.
STILL = os.environ.get("HOST2_IK_STILL", "0")
TURNS = dict(stood_still=0, compared=0, mismatches=0)
_EYE = {}


def report() -> dict:
    return {"mode": MODE, **{k: (dict(v) if isinstance(v, dict) else v) for k, v in STATS.items()}, "still": {"mode": STILL, **TURNS}}


def _chain(kin, links):
    """The joints between the chassis and the links, in fk's order: (parent, child, name, 'r' | 'p' | None, xyz, R0, axis, its x, y, z)."""
    from .kin import ROOT

    C = kin.__dict__.setdefault("_af_chains", {})
    key = tuple(links)
    ch = C.get(key)
    if ch is None:
        need = {ROOT}
        for l in links:
            while l in kin.parent_joint:
                need.add(l)
                l = kin.parent_joint[l]["parent"]
        ch = C[key] = [(l, j["child"], j["name"], {"prismatic": "p", "revolute": "r", "continuous": "r"}.get(j["type"]), j["xyz"], j["R0"], j["axis"],
                        *(float(c) for c in j["axis"])) for l in kin.order if l in need for j in kin.kids.get(l, []) if j["child"] in need]
    return ch


def fk(kin, q: dict, links):
    """Kin.fk for the chains to `links`."""
    from .kin import ROOT

    T, F, g, cos, sin, arr = {ROOT: (np.eye(3), np.zeros(3))}, {}, q.get, math.cos, math.sin, np.array
    for l, c, n, t, xyz, R0, ax, x, y, z in _chain(kin, links):
        R, p = T[l]
        pc, Rc = p + R.dot(xyz), R.dot(R0)
        if t == "r":
            F[n] = ("r", Rc.dot(ax), pc)
            v = float(g(n, 0.0))
            co, s = cos(v), sin(v)
            C = 1.0 - co
            Rc = Rc.dot(arr([[co + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, co + y * y * C, y * z * C - x * s],
                           [z * x * C - y * s, z * y * C + x * s, co + z * z * C]]))
        elif t == "p":
            a = Rc.dot(ax)
            F[n] = ("p", a, pc)
            pc = pc + a * float(g(n, 0.0))
        T[c] = (Rc, pc)
    return T, F


def jac(kin, F, link, point, joints):
    """Kin.jac."""
    anc = kin.ancestors(link)
    J = np.zeros((6, len(joints)))
    px, py, pz = point.tolist()
    for k, n in enumerate(joints):
        if n not in anc:
            continue
        t, a, o = F[n]
        if t == "p":
            J[:3, k] = a
        else:
            a0, a1, a2 = a.tolist()
            o0, o1, o2 = o.tolist()
            b0, b1, b2 = px - o0, py - o1, pz - o2
            J[:, k] = (a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0, a0, a1, a2)
    return J


def rotvec(R):
    """kin.rotvec; the rare cases (no angle, half a turn) go there."""
    (a, b, c), (d, e, f), (g, h, i) = R.tolist()
    v = np.array([h - f, c - g, d - b])
    n = math.sqrt(v.dot(v))
    if n < 1e-9:
        from .kin import rotvec as slow

        return slow(R)
    return v / n * math.acos(max(-1.0, min(1.0, (a + e + i - 1.0) / 2.0)))


def _damp(m, lam):
    k = (m, lam)
    if k not in _EYE:
        _EYE[k] = (lam ** 2) * np.eye(m)
    return _EYE[k]


def _eye(n):
    if n not in _EYE:
        _EYE[n] = np.eye(n)
    return _EYE[n]


def solve(J, e, w, lam, dlo, dhi, null=None):
    """Session._solve (weighted damped least squares with step bounds)."""
    n, m = J.shape[1], J.shape[0]
    inv, mn, mx = np.linalg.inv, np.minimum, np.maximum
    free, dq = np.ones(n, bool), np.zeros(n)
    left = n
    for _ in range(4):
        if not left:
            break
        Jf = J[:, free]
        JW = Jf * (1.0 / w[free])[None, :]
        Jp = JW.T.dot(inv(JW.dot(Jf.T) + _damp(m, lam)))
        d = Jp.dot(e)
        if null is not None:
            d = d + (_eye(left) - Jp.dot(Jf)).dot(null[free])
        idx = free.nonzero()[0]
        bad = (d < dlo[idx] - 1e-12) | (d > dhi[idx] + 1e-12)
        if not bad.any():
            dq[idx] = d
            break
        for i in bad.nonzero()[0].tolist():
            k = idx[i]
            dq[k] = min(max(d[i], dlo[k]), dhi[k])
            e = e - J[:, k] * dq[k]
            free[k] = False
            left -= 1
        dq[idx[~bad]] = d[~bad]
    return mn(mx(dq, dlo), dhi)


def ik_model(self, tasks, joints, q0: dict, iters=200, seeds=(), settle=25, stop=False):
    """Session._ik_model, line by line.  stop: a start that only repeats itself is left (HOST2_IK_STILL)."""
    from . import spec as S

    ids = [self.J[n] for n in joints]
    lo, hi, w = self.lo[ids], self.hi[ids], self._cost(joints)
    nom = np.array([q0[n] for n in joints])
    for s in self.arm:
        for n, v in zip(self.arm[s], S.TUCKED_ARM_RAD[s]):
            if n in joints:
                nom[joints.index(n)] = v
    best = (False, dict(q0), 1e9, 1e9)
    starts = [np.array([q0[n] for n in joints])] + [np.array([sd.get(n, q0[n]) for n in joints]) for sd in seeds]
    palms = [self.palm[t.side] for t in tasks]
    K, pA, RA, mn, mx, sqrt, deg, rad = self.K, self.pAc, self.RAc, np.minimum, np.maximum, math.sqrt, math.degrees, math.radians
    POS, ROT, m = S.IK_CHECK_POS_M, S.IK_CHECK_ROT_DEG, 6 * len(tasks)
    J, e = np.empty((m, len(joints))), np.empty(m)
    for x in starts:
        x = mn(mx(x, lo), hi)
        q, left, seen = dict(q0), None, set()
        for it in range(iters + settle):
            q.update(zip(joints, x.tolist()))
            T, F = fk(K, q, palms)
            pe, re = 0.0, 0.0
            for i, (t, l) in enumerate(zip(tasks, palms)):
                R, p = T[l]
                at = p + R.dot(t.local)
                dp, dw = t.p1 - (pA + RA.dot(at)), rotvec(t.R1.dot(RA.dot(R).T))
                pe, re = max(pe, sqrt(dp.dot(dp))), max(re, deg(sqrt(dw.dot(dw))))
                a = 6 * i
                e[a:a + 3], e[a + 3:a + 6] = dp, dw
                Jc = jac(K, F, l, at, joints)
                J[a:a + 3], J[a + 3:a + 6] = RA.dot(Jc[:3]), RA.dot(Jc[3:])
            ok = pe < POS and re < ROT
            if pe + rad(re) * 0.2 < best[2] + rad(best[3]) * 0.2 or (ok and not best[0]):
                best = (ok, dict(q), pe, re)
            if ok:
                left = settle if left is None else left - 1
                if left <= 0:
                    return (True, dict(q), pe, re)
            elif it >= iters:
                break
            if stop and left is None:                        # this pose was judged before in this start: what follows is what followed then
                k = x.tobytes()
                if k in seen:
                    TURNS["stood_still"] += 1
                    break
                seen.add(k)
            near = pe < 0.02 and re < 5.0
            dq = solve(J, e, w, 0.004 if near else 0.03, mx(lo - x, -0.25), mn(hi - x, 0.25), (0.05 if near else 0.15) * (nom - x))
            x = mn(mx(x + dq, lo), hi)
        if best[0]:
            return best
    return best


def ik_still(self, tasks, joints, q0, iters=200, seeds=(), settle=25):
    """ik_model as HOST2_IK_STILL says."""
    if STILL not in ("1", "shadow"):
        return ik_model(self, tasks, joints, q0, iters, seeds, settle)
    r = ik_model(self, tasks, joints, q0, iters, seeds, settle, stop=True)
    if STILL == "1":
        return r
    was = ik_model(self, tasks, joints, q0, iters, seeds, settle)
    TURNS["compared"] += 1
    bad = not equal(r, was)
    TURNS["mismatches"] += bad
    if TURNS["compared"] % 200 == 1 or bad and TURNS["mismatches"] < 6:            # the simulator's own log is the only way to read the count from outside
        print(f"[ik_still] shadow: {TURNS['compared']} goals compared, {TURNS['mismatches']} differ", flush=True)
    return was


def equal(a, b) -> bool:
    return a[0] == b[0] and list(a[1]) == list(b[1]) and all(float(x) == float(y) for x, y in zip(a[1].values(), b[1].values())) and tuple(a[2:]) == tuple(b[2:])


def finger_on(old):
    """Which finger presses on a named object, asked for every named object of the room before every physics step (16 % of a step in lab 5): an
    object none of this hand's finger links has a force on is 0 for every finger without asking further.  One look at the contact table per
    reading and hand (new arrays at every reading, never written in place: as _contact_memo)."""
    def _finger_on(self, side, name):
        m = self.__dict__.get("_touch")
        if m is None or m[0] is not self.f_mat:
            m = self._touch = (self.f_mat, {})
        t = m[1].get(side)
        if t is None:
            t = m[1][side] = self.f_mat[[self.si[l] for ls in self.finger_links[side].values() for l in ls]].any(axis=(0, 2))
        if name in self.obj_names and not t[self.obj_names.index(name)]:
            return dict.fromkeys(self.finger_links[side], 0.0)
        return old(self, side, name)
    return _finger_on


def _bits(x):
    if isinstance(x, dict):
        return [(k, _bits(v)) for k, v in x.items()]
    if isinstance(x, (tuple, list)):
        return [_bits(v) for v in x]
    return x.tobytes() if isinstance(x, np.ndarray) else x


def _both(name, new, old):
    """Proof mode of one function: both run on the same arguments, the old result goes on."""
    st = STATS.setdefault(name, dict(compared=0, mismatches=0))

    def run(*a, **k):
        x, y = new(*a, **k), old(*a, **k)
        st["compared"] += 1
        st["mismatches"] += _bits(x) != _bits(y)
        return y
    return run


def install(Session, KM):
    """Called at the end of session.py: the whole solver, and the same three functions wherever the path planner and the motion loop use them."""
    if MODE not in ("1", "shadow"):
        return
    fk0, jac0, solve0, ik0, on0 = KM.Kin.fk, KM.Kin.jac, Session._solve, Session._ik_model, Session._finger_on

    def _fk(self, q, links=None):
        return fk0(self, q) if links is None else fk(self, q, links)

    def _solve(self, J, e, w, lam, dlo, dhi, null=None):
        return solve(J, e, w, lam, dlo, dhi, null)

    def _ik_model(self, tasks, joints, q0, iters=200, seeds=(), settle=25):
        STATS["ik"] += 1
        return ik_still(self, tasks, joints, q0, iters, seeds, settle)

    if MODE == "1":
        KM.Kin.fk, KM.Kin.jac, Session._solve, Session._ik_model, Session._finger_on = _fk, jac, _solve, _ik_model, finger_on(on0)
        return
    KM.Kin.fk, KM.Kin.jac, Session._solve = _both("fk", _fk, fk0), _both("jac", jac, jac0), _both("solve", _solve, solve0)
    Session._finger_on = _both("touch", finger_on(on0), on0)

    def shadow(self, tasks, joints, q0, iters=200, seeds=(), settle=25):
        a, b = _ik_model(self, tasks, joints, q0, iters, seeds, settle), ik0(self, tasks, joints, q0, iters, seeds, settle)
        STATS["compared"] += 1
        STATS["mismatches"] += not equal(a, b)
        return b
    Session._ik_model = shadow
