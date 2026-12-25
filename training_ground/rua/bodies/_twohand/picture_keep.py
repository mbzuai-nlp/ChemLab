"""HOST2_PICTURE_KEEP (0 = as before, default; 1; 'shadow' = proof mode: both run, the picture of the code before goes on, every difference is counted):
Finder.picture (around.py) without building the same room twice.

Why: "which way would the hand have room there" (host2/session.py _opens_here, after a miss), the first text's lines on room and reach and a start in the hand ask for 10 to 60 pictures while
nothing moves, and every one read, turned and packed the 500 to 4000 shapes round the robot anew: nine tenths of such an answer.
What is kept, and why it cannot be stale: nothing is kept by a promise that nothing moved.  Every piece is kept under the numbers it is made of, compared bit for bit:
  - a shape of the room in the root's frame: under its own turn, place and box as they come out of the same formula on the same rows; only its planes' turning is spared;
  - the things' half of the Scene (Warp arrays, box tree): under the very same shapes, in the same order, and the same root pose;
  - the body's half (links' balls) and the frames of its joints (Moving): under the joint angles of the joints that stand;
  - the boxes of the room's shapes: under the bodies' poses.
What belongs to the body's description (Finder.b) is dropped when another description is put in.
So the numbers are the same bits, by the same operations; the poses are read from the simulator at every picture as before (still(finder): once, while a caller only calculates)."""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np

MODE = os.environ.get("HOST2_PICTURE_KEEP", "0")
STATS = dict(pictures=0, bodies_kept=0, things_kept=0, shapes_kept=0, shapes=0, poses_kept=0, held=0, compared=0, mismatches=0, first=None)
# the code this follows line by line (sha1 of the source of Finder.picture, Scene.__init__, pieces_of, Moving.__init__, Finder._held, RoomShapes.near): another edit of one of them, and it stays off
FOLLOWS = ('9fe7effe245b', '478e4a316a5c', '1bde84d829d8', '027755b71208', '285b88a58bf9', '057f32ef532f')
BODIES, THINGS = 48, 24                       # how many are kept


def report() -> dict:
    return {"mode": MODE, **STATS}


def sources(AR) -> tuple:
    from .roomshapes import RoomShapes

    return tuple(hashlib.sha1(inspect.getsource(f).encode()).hexdigest()[:12] for f in (AR.Finder.__dict__["picture"], AR.Scene.__init__, AR.pieces_of, AR.Moving.__init__, AR.Finder._held, RoomShapes.near))


class _Room:
    """What is kept of one room."""

    def __init__(self, room):
        n = len(room.body)
        self.R = self.t = None                                # the poses the boxes below belong to
        self.A, self.b, self.c, self.h = np.full((n, 3, 3), np.nan), np.full((n, 3), np.nan), np.full((n, 3), np.nan), np.full((n, 3), np.nan)      # NaN is never equal: not made yet
        self.g, self.mesh = [None] * n, np.zeros(n, bool)      # the piece of each shape, as pieces_of makes it
        self.kind, self.cnt, self.r, self.hl = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n), np.zeros(n)
        self.ctr, self.ax, self.lo, self.hi = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 3))
        self.things = OrderedDict()


def _same_bits(a, b):
    return a.tobytes() == b.tobytes()


def install(AR):
    """Called at the end of around.py."""
    if MODE not in ("1", "shadow"):
        return
    if sources(AR) != FOLLOWS:
        STATS["first"] = f"off: around.py is not the code this follows {sources(AR)}"
        return
    from .roomshapes import BALL, BOX, HULL, MESH

    old, _groups = AR.Finder.picture, AR._groups

    # ------------------------------------------------------------------------------------------------ the body's half
    def body(self, joints, q, lim):
        """(Moving, its links' balls {link: (n, 4)}, the balls of the links that stand [(link, piece)]), kept under the angles of the joints that stand."""
        K = self.__dict__.setdefault("_pk_body", OrderedDict())
        names = self.__dict__.get("_pk_names")
        if names is None:
            names = self._pk_names = [j["name"] for js in self.b["tree"]["kids"].values() for j in js if j["type"] in ("prismatic", "revolute", "continuous")]
        js = tuple(joints)
        key = (js, np.array([0.0 if n in js else float(q.get(n, 0.0)) for n in names]).tobytes())
        rec = K.get(key)
        if rec is not None:
            K.move_to_end(key)
            STATS["bodies_kept"] += 1
            return rec
        mv = AR.Moving(self.b["tree"], q, joints, [lim[n][0] for n in joints], [lim[n][1] for n in joints])
        links, own, sp = {}, [], self.b["spheres"]
        for l, (f, Rl, pl) in mv.link.items():
            if l not in sp:
                continue
            if f >= 0:
                links[l] = sp[l]
            else:
                c = sp[l][:, :3] @ Rl.T + pl
                for x, r in zip(c, sp[l][:, 3]):
                    own.append((l, (BALL, np.zeros((0, 4)), x, np.zeros(3), float(r), 0.0, x - r, x + r)))
        rec = K[key] = dict(mv=mv, links=links, own=own, own_a=_rows_of([g for _l, g in own]), half={})
        while len(K) > BODIES:
            K.popitem(last=False)
        return rec

    def half(mv, links, held, solid, lead, K, sp, LINKS, PAIRS):
        """Scene.__init__, its first part: the moving links and what the hands hold."""
        wp = K["wp"]
        o = {}
        L = K["Links"]()
        A = lambda a, t: wp.array(np.asarray(a), dtype=t, device="cpu")  # noqa: E731
        L.par, L.kind, L.ax, L.n = A(mv.par.astype(np.int32), wp.int32), A(mv.kind.astype(np.int32), wp.int32), A(mv.ax.astype(np.float32), wp.vec3), int(mv.n)
        L.pre = A(np.concatenate([mv.prep, AR.quat_of(mv.preR)], 1).astype(np.float32), wp.transform)
        rows = [(l, *mv.link[l], np.asarray(s, float)) for l, s in sorted(links.items(), key=lambda x: -mv.link[x[0]][0])]
        names = [r[0] for r in rows]
        for name, link, s in held:
            f, R, p = mv.link[link]
            rows.append((name, f, R, p, np.asarray(s, float)))
            names.append("held " + name)
        sc, sr, lf, lc, lr, first, count, n = [], [], [], [], [], [], [], 0
        gf, gn, gc, gr, g1, g2 = [], [], [], [], [], []
        for i, (name, f, R, p, s) in enumerate(rows):
            key = (name, R.tobytes(), np.asarray(p, float).tobytes(), len(s)) if i < len(links) and links[name] is sp[name] else None      # a link of the body as its file has it, fixed so in its frame
            one = LINKS.get(key) if key else None
            if one is None:
                s = s[np.concatenate(_groups(name, s))]
                c = s[:, :3] @ R.T + p
                mid = 0.5 * (c.min(0) + c.max(0))
                m_, r_, l_, at = [], [], [], 0
                far = float((np.linalg.norm(c - mid, axis=1) + s[:, 3]).max())
                for g in _groups(name, s):
                    k = np.arange(at, at + len(g))
                    m = 0.5 * (c[k].min(0) + c[k].max(0))
                    m_.append(m)
                    r_.append(float((np.linalg.norm(c[k] - m, axis=1) + s[k, 3]).max()))
                    l_.append((at, len(g)))
                    at += len(g)
                one = (c, s[:, 3], mid, far, m_, r_, l_)
                if key:
                    if len(LINKS) > 4000:
                        LINKS.clear()
                    LINKS[key] = one
            c, r, mid, far, m_, r_, l_ = one
            sc.append(c)
            sr.append(r)
            lf.append(f)
            lc.append(mid)
            lr.append(far)
            first.append(n)
            count.append(len(r))
            gf.append(len(gc))
            gc += m_
            gr += r_
            g1 += [n + at for at, _k in l_]
            g2 += [k for _at, k in l_]
            gn.append(len(gc) - gf[-1])
            n += len(r)
        o["lf"] = np.array(lf)
        o["on"] = on = [r[0] for r in rows[:len(links)]] + [link for _n, link, _s in held]
        pk = (tuple(on), lead) if solid is not None else None
        pair = PAIRS.get(pk) if solid is not None else []
        if pair is None:
            side = lambda x: x.split("_")[0]  # noqa: E731
            pair = [(a, b) for a in range(len(rows)) for b in range(len(rows)) if a != b and solid(on[a], on[b])]
            pair = PAIRS[pk] = [(a, b) for a, b in pair if (b, a) not in pair or (side(on[a]) in lead, -a) > (side(on[b]) in lead, -b)]
        L.pa, L.pb, L.n_own = A(np.array([a for a, _b in pair] or [0], np.int32), wp.int32), A(np.array([b for _a, b in pair] or [0], np.int32), wp.int32), len(pair)
        L.lf, L.lc, L.lr = A(np.array(lf, np.int32), wp.int32), A(np.array(lc, np.float32), wp.vec3), A(np.array(lr, np.float32), wp.float32)
        L.gfirst, L.gcount, L.gc, L.gr = A(np.array(gf, np.int32), wp.int32), A(np.array(gn, np.int32), wp.int32), A(np.array(gc, np.float32), wp.vec3), A(np.array(gr, np.float32), wp.float32)
        L.first, L.count, L.nl = A(np.array(g1, np.int32), wp.int32), A(np.array(g2, np.int32), wp.int32), len(rows)
        L.sc, L.sr = A(np.concatenate(sc).astype(np.float32), wp.vec3), A(np.concatenate(sr).astype(np.float32), wp.float32)
        o.update(L=L, links=names, nl_body=len(links), sc=np.concatenate(sc), sr=np.concatenate(sr), first=np.array(first), count=np.array(count))
        return o, pair, len(rows), {}

    # ------------------------------------------------------------------------------------------------ the things' half
    def _rows_of(gs):
        """The columns Scene.__init__ makes of its pieces, for some of them."""
        if not gs:
            return None
        return (np.array([g[0] for g in gs], np.int32), np.array([len(g[1]) for g in gs], np.int32), np.array([g[2] for g in gs], np.float32), np.array([g[3] for g in gs], np.float32),
                np.array([g[4] for g in gs], np.float32), np.array([g[5] for g in gs], np.float32), np.array([g[6] for g in gs], np.float32), np.array([g[7] for g in gs], np.float32))

    def pieces(M, room, rows, R, t, Rr, pr):
        """pieces_of: every shape that has the same turn, place and box as last time is the one of last time.  -> (its rows that are pieces, its rows that are triangle meshes); M.g holds them."""
        A = np.einsum("ji,njk->nik", Rr, R[room.body[rows]])
        b = (t[room.body[rows]] - pr) @ Rr
        c = np.einsum("nij,nj->ni", A, room.centre[rows]) + b
        h = np.einsum("nij,nj->ni", np.abs(A), room.half[rows])
        same = (M.A[rows] == A).all((1, 2)) & (M.b[rows] == b).all(1) & (M.c[rows] == c).all(1) & (M.h[rows] == h).all(1)
        STATS["shapes"] += len(rows)
        STATS["shapes_kept"] += int(same.sum())
        for i in np.nonzero(~same)[0].tolist():
            k = int(rows[i])
            g = room.shape(k)
            M.A[k], M.b[k], M.c[k], M.h[k] = A[i], b[i], c[i], h[i]
            if g[0] == MESH:
                M.mesh[k], M.g[k] = True, None
                continue
            P = g[1]
            if g[0] == HULL and len(P):
                n = P[:, :3] @ A[i].T
                P = np.concatenate([n, (P[:, 3] + n @ b[i])[:, None]], 1)
            elif g[0] == BOX:
                P = np.concatenate([P[:, :3] @ A[i].T, P[:, 3:4]], 1)
            g = (g[0], P, A[i] @ g[2] + b[i], A[i] @ g[3], g[4], g[5], c[i] - h[i], c[i] + h[i])
            M.g[k] = (k, g)
            M.kind[k], M.cnt[k], M.ctr[k], M.ax[k], M.r[k], M.hl[k], M.lo[k], M.hi[k] = g[0], len(g[1]), g[2], g[3], g[4], g[5], g[6], g[7]
        m = M.mesh[rows]
        return rows[~m], rows[m]

    def things(self, M, room, rows, mesh, B, root, K):
        """Scene.__init__, its second part: the shapes near, the body's standing balls, the triangle meshes."""
        wp = K["wp"]
        Rr, pr = root
        pcs = [M.g[k] for k in rows.tolist()] + B["own"]
        key = (tuple(map(id, pcs)), mesh.tobytes(), Rr.tobytes(), pr.tobytes())      # (the pieces are kept alive with the record: an id is not given out again)
        rec = M.things.get(key)
        if rec is not None:
            M.things.move_to_end(key)
            STATS["things_kept"] += 1
            return rec
        A = lambda a, t: wp.array(np.asarray(a), dtype=t, device="cpu")  # noqa: E731
        W = K["Things"]()
        meshes = [(k, self._mesh(room, k)) for k in mesh.tolist()]
        o = dict(ids=[i for i, _g in pcs] + [i for i, _m in meshes])
        cols = [(M.kind[rows], M.cnt[rows], M.ctr[rows].astype(np.float32), M.ax[rows].astype(np.float32), M.r[rows].astype(np.float32), M.hl[rows].astype(np.float32), M.lo[rows].astype(np.float32),
                 M.hi[rows].astype(np.float32))] + ([B["own_a"]] if B["own_a"] is not None else [])
        kind, cnt, ctr, axx, rr, hh, lo, hi = (np.concatenate(x) for x in zip(*cols))
        fst = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32)
        pl = np.concatenate([g[1] for _i, g in pcs] + [np.zeros((1, 4))]).astype(np.float32)
        W.kind, W.first, W.count, W.plane, W.centre, W.axis = A(kind, wp.int32), A(fst, wp.int32), A(cnt, wp.int32), A(pl, wp.vec4), A(ctr, wp.vec3), A(axx, wp.vec3)
        W.r, W.h = A(rr, wp.float32), A(hh, wp.float32)
        o["_lo"], o["_hi"] = A(lo, wp.vec3), A(hi, wp.vec3)
        o["bvh"] = wp.Bvh(o["_lo"], o["_hi"])
        o["meshes"] = [m for _i, m in meshes]
        W.bvh, W.n = o["bvh"].id, len(pcs)
        W.mesh, W.n_mesh = A(np.array([m.id for m in o["meshes"]] or [0], np.uint64), wp.uint64), len(o["meshes"])
        W.out = wp.transform(wp.vec3(*[float(v) for v in pr]), wp.quat(*[float(v) for v in AR.quat_of(Rr)[0]]))
        o.update(W=W, shapes=[g for _i, g in pcs])
        body = np.concatenate([room.body[rows], np.full(len(B["own"]), -1, room.body.dtype), room.body[mesh]])
        own = np.concatenate([np.zeros(len(rows), bool), np.ones(len(B["own"]), bool), np.zeros(len(mesh), bool)])
        rec = M.things[key] = (o, body, own, room.loose(), pcs, B)
        while len(M.things) > THINGS:
            M.things.popitem(last=False)
        return rec

    # ------------------------------------------------------------------------------------------------ the picture
    def picture(self, joints, q, root, held=None, palm_w=None, q_to=None, over=None, lead=()):
        room = self._room()
        M = self.__dict__.get("_pk_room")
        if M is None or M[0] is not room or len(M[1].g) != len(room.body):
            M = self._pk_room = (room, _Room(room))
        M = M[1]
        STATS["pictures"] += 1
        if self.__dict__.get("_pk_b") is not self.b:             # another body in the finder for a while (comein.sweep: the robot with a joint more): nothing of the one before
            self._pk_b = self.b
            for n in ("_pk_body", "_pk_names", "_pk_links"):
                self.__dict__.pop(n, None)
        S = self.__dict__.get("_pk_still")
        if S is not None and S[0] is not None:
            R, t = S[0]
            STATS["poses_kept"] += 1
        else:
            R, t = room.poses()
            if S is not None:
                S[0] = (R, t)
        lim = self.b["limits"]
        B = body(self, joints, q, lim)
        mv = B["mv"]
        Rr, pr = (np.asarray(x, float) for x in root)
        lo, hi = np.full(3, 1e9), np.full(3, -1e9)
        F = mv.fk([[q[n] for n in joints]] if over is None else over)
        for s, js in self.b["arms"].items():
            if js[0] in joints or over is not None:
                for x in mv.at(F, self.b["shoulder"][s])[0]:
                    c = pr + Rr @ x
                    lo, hi = np.minimum(lo, c - AR.REACH_M), np.maximum(hi, c + AR.REACH_M)
        if any(n in joints for n in self.b["torso"]):
            lo, hi = lo - 0.15, hi + 0.15
        held_s, held_rows = self._held(room, R, t, held, palm_w, mv) if held else ([], [])
        STATS["held"] += bool(held)
        if M.R is None or not (_same_bits(M.R, R) and _same_bits(M.t, t)):
            M.R, M.t = R, t
            c = np.einsum("nij,nj->ni", R[room.body], room.centre) + t[room.body]
            h = np.einsum("nij,nj->ni", np.abs(R[room.body]), room.half)
            M.up, M.down = c + h, c - h
        rows = np.nonzero(np.all((M.up >= np.asarray(lo)) & (M.down <= np.asarray(hi)), 1))[0]
        if held_rows:
            rows = rows[~np.isin(rows, held_rows)]
        rows, mesh = pieces(M, room, rows, R, t, Rr, pr)
        if not len(rows) and not B["own"]:                       # (no shape at all: the code before has its own way with that)
            return old(self, joints, q, root, held, palm_w, q_to, over, lead)
        K = AR._kernels()
        links = B["links"]
        if q_to:
            links, sp = dict(links), self.b["spheres"]
            to = [AR.Moving(self.b["tree"], {**q, **{n: q[n] + (v - q[n]) * u for n, v in q_to.items()}}, joints, mv.lo, mv.hi) for u in (0.5, 1.0)]
            for l in links:
                _f, Rl, pl = mv.link[l]
                for m2 in to:
                    _f, R2, p2 = m2.link[l]
                    if np.abs(p2 - pl).max() > 0.002 or np.abs(R2 - Rl).max() > 0.02:
                        links[l] = np.concatenate([links[l], np.column_stack([(sp[l][:, :3] @ R2.T + p2 - pl) @ Rl, sp[l][:, 3]])])
        solid, own_key = self.b.get("solid"), tuple(lead)
        if held_s or q_to:
            H = half(mv, links, held_s, solid, own_key, K, self.b["spheres"], *self.__dict__.setdefault("_pk_links", ({}, {})))
        else:
            H = B["half"].get(own_key)
            if H is None:
                H = B["half"][own_key] = half(mv, links, held_s, solid, own_key, K, self.b["spheres"], *self.__dict__.setdefault("_pk_links", ({}, {})))
        T, body_of, own, loose, _p, _b = tid = things(self, M, room, rows, mesh, B, (Rr, pr), K)
        o, pair, nl, tables = H
        sc = object.__new__(AR.Scene)
        sc.__dict__.update(mv=mv, K=K, dev="cpu", checked=0, **o, **T)
        base = len(sc.ids)
        k = tables.get(id(tid))
        if k is None or k[0] is not tid:
            ids = sc.ids + sc.links if pair else sc.ids
            S_ = np.zeros((nl, len(ids)), bool)
            seen = {}
            for p, i in enumerate(sc.ids if solid is not None else ()):
                if isinstance(i, str):
                    if i not in seen:
                        seen[i] = [bool(solid(a, i) or solid(i, a)) for a in sc.on]
                    S_[:, p] = seen[i]
            for a, b in pair:
                S_[a, base + b] = True
            of = np.concatenate([body_of, np.full(len(ids) - base, -1, body_of.dtype)])
            ow = np.concatenate([own, np.ones(len(ids) - base, bool)])
            nb = self.b.get("near_body", ())
            k = (tid, dict(ids=ids, solid=S_, rides=np.arange(len(ids)) >= base, n=len(ids), of_body=of, loose=np.append(loose, False)[of], own=ow, ghost=ow[None] & ~S_,
                           is_held=np.array([l.startswith("held ") for l in sc.links]), skip_own=np.array([any(w in l for w in nb) for l in sc.links])))
            if len(tables) > THINGS:
                tables.clear()
            tables[id(tid)] = k
        sc.__dict__.update(k[1])
        sc.room, sc.pose = room, (R, t, Rr, pr)
        sc.half = np.array([float(s[:, 3].max()) for _n, _l, s in held_s]).reshape(-1, 1)
        sc.slim = np.minimum(AR.FREE_TOL_HELD_M, AR.SLIM * sc.half)
        sc.gate = np.minimum(AR.FREE_TOL_HELD_M, sc.half)
        sc.held_balls = [np.asarray(s) for _n, _l, s in held_s]
        sc.line = np.array([self._line_of(s) for _n, _l, s in held_s]).reshape(-1, 3)
        return mv, sc

    def shadow(self, *a, **k):
        new, was = picture(self, *a, **k), old(self, *a, **k)
        d = differs(new, was)
        STATS["compared"] += 1
        if d:
            STATS["mismatches"] += 1
            STATS["first"] = STATS["first"] or d
        if STATS["compared"] % 200 == 1 or d and STATS["mismatches"] < 6:          # the simulator's own log is the only way to read the count from outside
            print(f"[picture_keep] shadow: {STATS['compared']} pictures compared, {STATS['mismatches']} differ {STATS['first'] or ''}", flush=True)
        return was

    AR.Finder.picture = picture if MODE == "1" else shadow


@contextmanager
def still(finder):
    """with still(finder): the caller only calculates in here (no physics step, nothing is put anywhere): the bodies' poses are read from the simulator once."""
    if MODE not in ("1", "shadow") or finder is None:
        yield
        return
    was = finder.__dict__.get("_pk_still")
    finder._pk_still = was or [None]
    try:
        yield
    finally:
        finder._pk_still = was


def calculates(fn):
    """A method of a host session (rua/host2/session.py) that only calculates: still() around it, for the finder of its body (.bs)."""
    @functools.wraps(fn)
    def run(self, *a, **k):
        with still(getattr(getattr(self, "bs", None), "_finder", None)):
            return fn(self, *a, **k)
    return run


def _bits(x):
    if isinstance(x, np.ndarray):
        return (x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, (list, tuple)):
        return [_bits(v) for v in x]
    if isinstance(x, dict):
        return {k: _bits(v) for k, v in x.items()}
    if hasattr(x, "numpy") and hasattr(x, "dtype"):
        return _bits(x.numpy())
    return float(x) if isinstance(x, (float, np.floating)) else int(x) if isinstance(x, (bool, int, np.integer)) else x


def differs(a, b) -> str | None:
    """The first field in which two (Moving, Scene) are not the same bits; None: none."""
    (m0, s0), (m1, s1) = a, b
    for n in sorted(set(m0.__dict__) | set(m1.__dict__)):
        if _bits(m0.__dict__.get(n)) != _bits(m1.__dict__.get(n)):
            return f"Moving.{n}"
    for n in sorted(set(s0.__dict__) | set(s1.__dict__)):
        if n in ("mv", "K", "room", "bvh", "meshes", "checked"):
            continue
        x, y = s0.__dict__.get(n), s1.__dict__.get(n)
        if n in ("L", "W"):
            for f in type(y).vars if hasattr(type(y), "vars") else y._cls.vars:
                if f != "bvh" and _bits(getattr(x, f)) != _bits(getattr(y, f)):
                    return f"Scene.{n}.{f}"
        elif _bits(x) != _bits(y):
            return f"Scene.{n}"
    return None if [id(m) for m in s0.meshes] == [id(m) for m in s1.meshes] and s0.room is s1.room else "Scene.meshes"
