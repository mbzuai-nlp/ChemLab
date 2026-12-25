"""The Warp kernels of around.py (a module of its own: Warp reads the type notes of these functions, so no postponed annotations here).
Compiled once for the processor (about 10 s, kept in Warp's kernel cache), run on the CPU of the simulator's own process."""
import warp as wp

wp.config.quiet = True


KERNELS = 1222_4                        # must be the number in around.py: the arguments of the kernels as it launches them


@wp.struct
class Things:
    kind: wp.array(dtype=wp.int32)
    first: wp.array(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)
    plane: wp.array(dtype=wp.vec4)
    centre: wp.array(dtype=wp.vec3)
    axis: wp.array(dtype=wp.vec3)
    r: wp.array(dtype=wp.float32)
    h: wp.array(dtype=wp.float32)
    bvh: wp.uint64
    n: wp.int32
    mesh: wp.array(dtype=wp.uint64)
    n_mesh: wp.int32
    out: wp.transform                    # root frame -> world (the triangle meshes stay in the world)

@wp.struct
class Links:
    par: wp.array(dtype=wp.int32)        # moving frames, one per moving joint: parent frame (-1 = root), pose before the joint, axis, kind (1 turn, 2 slide)
    pre: wp.array(dtype=wp.transform)
    ax: wp.array(dtype=wp.vec3)
    kind: wp.array(dtype=wp.int32)
    n: wp.int32
    lf: wp.array(dtype=wp.int32)         # links: frame, bounding ball, its spheres first .. first + count
    lc: wp.array(dtype=wp.vec3)
    lr: wp.array(dtype=wp.float32)
    gfirst: wp.array(dtype=wp.int32)     # its spheres in groups gfirst .. gfirst + gcount: ball around each, its spheres first .. first + count
    gcount: wp.array(dtype=wp.int32)
    gc: wp.array(dtype=wp.vec3)
    gr: wp.array(dtype=wp.float32)
    first: wp.array(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)
    nl: wp.int32
    sc: wp.array(dtype=wp.vec3)
    sr: wp.array(dtype=wp.float32)
    pa: wp.array(dtype=wp.int32)         # pairs of moving links that are solid for each other (the two arms): link pa against link pb; the wanted distance: column n + n_mesh + pb
    pb: wp.array(dtype=wp.int32)
    n_own: wp.int32

@wp.func
def face(c: wp.vec3, k: int, W: Things):
    """The plane of hull k that c is furthest out of (0 for the other shapes): the one that settles most of the points near c."""
    if W.kind[k] != 0:
        return 0
    m = float(-1.0e6)
    a = W.first[k]
    b = int(a)
    for i in range(a, a + W.count[k]):
        p = W.plane[i]
        v = p[0] * c[0] + p[1] * c[1] + p[2] * c[2] - p[3]
        if v > m:
            m = v
            b = i
    return b

@wp.func
def dist(c: wp.vec3, k: int, W: Things, cut: float, i0: int):
    """Distance of point c from shape k; a hull stops at the first plane that is cut or more away (i0: the plane looked at first)."""
    t = W.kind[k]
    if t == 0:                           # hull: the largest plane distance (exact inside and over a face, less than true past an edge)
        p = W.plane[i0]
        m = p[0] * c[0] + p[1] * c[1] + p[2] * c[2] - p[3]
        if m >= cut:
            return m
        a = W.first[k]
        for i in range(a, a + W.count[k]):
            p = W.plane[i]
            v = p[0] * c[0] + p[1] * c[1] + p[2] * c[2] - p[3]
            if v > m:
                m = v
                if m >= cut:
                    return m
        return m
    d = c - W.centre[k]
    if t == 4:                           # box: three axes with their half lengths
        s = float(0.0)
        m = float(-1.0e6)
        a = W.first[k]
        for i in range(a, a + 3):
            p = W.plane[i]
            v = wp.abs(p[0] * d[0] + p[1] * d[1] + p[2] * d[2]) - p[3]
            if v > m:
                m = v
            if v > 0.0:
                s = s + v * v
        if s > 0.0:
            return wp.sqrt(s)
        return m
    if t == 2:
        return wp.length(d) - W.r[k]
    x = wp.dot(d, W.axis[k])
    if t == 3:
        y = wp.clamp(x, -W.h[k], W.h[k])
        return wp.length(d - W.axis[k] * y) - W.r[k]
    q = wp.length(d - W.axis[k] * x) - W.r[k]
    e = wp.abs(x) - W.h[k]
    if q > 0.0 and e > 0.0:
        return wp.sqrt(q * q + e * e)
    return wp.max(q, e)

@wp.func
def place(X: wp.array2d(dtype=wp.float32), b: int, L: Links, T: wp.array2d(dtype=wp.transform)):
    for j in range(L.n):
        if L.kind[j] == 1:
            loc = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_from_axis_angle(L.ax[j], X[b, j]))
        else:
            loc = wp.transform(L.ax[j] * X[b, j], wp.quat_identity())
        t = wp.transform_multiply(L.pre[j], loc)
        if L.par[j] >= 0:
            t = wp.transform_multiply(T[b, L.par[j]], t)
        T[b, j] = t
    return 0

@wp.func
def link(l: int, f: wp.transform, best: float, L: Links, W: Things, req: wp.array2d(dtype=wp.float32), rmax: wp.array(dtype=wp.float32), far: float):
    """Link l with its frame at f: (the smallest distance - wanted distance when that is below best, else best; the thing)."""
    who = float(-1.0)
    low = float(best)
    C = wp.transform_point(f, L.lc[l])
    R = L.lr[l]
    e = R + rmax[l] + far
    w = wp.vec3(e, e, e)
    q = wp.bvh_query_aabb(W.bvh, C - w, C + w)
    k = int(0)
    while wp.bvh_query_next(q, k):
        rq = req[l, k]
        top = low + rq                                       # only what is nearer than this counts
        i0 = face(C, k, W)
        if dist(C, k, W, R + top, i0) - R < top:
            for g in range(L.gfirst[l], L.gfirst[l] + L.gcount[l]):
                if dist(wp.transform_point(f, L.gc[g]), k, W, L.gr[g] + top, i0) - L.gr[g] >= top:
                    continue
                for i in range(L.first[g], L.first[g] + L.count[g]):
                    d = dist(wp.transform_point(f, L.sc[i]), k, W, L.sr[i] + top, i0) - L.sr[i]
                    if d < top:
                        top = d
                        low = d - rq
                        who = float(k)
    for m in range(W.n_mesh):
        rq = req[l, W.n + m]
        u = wp.mesh_query_point_no_sign(W.mesh[m], wp.transform_point(W.out, C), R + wp.max(rq, 0.0) + far)
        if u.result:
            for g in range(L.gfirst[l], L.gfirst[l] + L.gcount[l]):
                cg = wp.transform_point(W.out, wp.transform_point(f, L.gc[g]))
                if L.count[g] > 1:
                    z = wp.mesh_query_point_no_sign(W.mesh[m], cg, L.gr[g] + wp.max(rq, 0.0) + far)
                    if not z.result:
                        continue
                for i in range(L.first[g], L.first[g] + L.count[g]):
                    cw = wp.transform_point(W.out, wp.transform_point(f, L.sc[i]))
                    h = wp.mesh_query_point_no_sign(W.mesh[m], cw, L.sr[i] + wp.max(rq, 0.0) + far)
                    if h.result:
                        d = wp.length(cw - wp.mesh_eval_position(W.mesh[m], h.face, h.u, h.v)) - L.sr[i] - rq
                        if d < low:
                            low = d
                            who = float(W.n + m)
    return wp.vec2(low, who)

@wp.func
def own(k: int, b: int, T: wp.array2d(dtype=wp.transform), best: float, rq: float, L: Links):
    """Pair k of the body's own links, balls against balls: their distance - wanted distance rq when that is below best, else best."""
    l = L.pa[k]
    m = L.pb[k]
    low = float(best)
    f = wp.transform_multiply(wp.transform_inverse(T[b, L.lf[m]]), T[b, L.lf[l]])
    if wp.length(wp.transform_point(f, L.lc[l]) - L.lc[m]) - L.lr[l] - L.lr[m] - rq >= low:
        return low
    for g in range(L.gfirst[l], L.gfirst[l] + L.gcount[l]):
        c = wp.transform_point(f, L.gc[g])
        if wp.length(c - L.lc[m]) - L.gr[g] - L.lr[m] - rq >= low:
            continue
        for h in range(L.gfirst[m], L.gfirst[m] + L.gcount[m]):
            if wp.length(c - L.gc[h]) - L.gr[g] - L.gr[h] - rq >= low:
                continue
            for i in range(L.first[g], L.first[g] + L.count[g]):
                p = wp.transform_point(f, L.sc[i])
                if wp.length(p - L.gc[h]) - L.sr[i] - L.gr[h] - rq >= low:
                    continue
                for j in range(L.first[h], L.first[h] + L.count[h]):
                    d = wp.length(p - L.sc[j]) - L.sr[i] - L.sr[j] - rq
                    if d < low:
                        low = d
    return low

@wp.kernel
def clear(X: wp.array2d(dtype=wp.float32), L: Links, W: Things, T: wp.array2d(dtype=wp.transform), req: wp.array2d(dtype=wp.float32), rmax: wp.array(dtype=wp.float32),
          far: float, stop: int, v: wp.array(dtype=wp.float32), vl: wp.array(dtype=wp.int32), vp: wp.array(dtype=wp.int32)):
    """Per arm pose: the smallest (distance - wanted distance) over all link - thing pairs, and which pair (far = nothing that near)."""
    b = wp.tid()
    place(X, b, L, T)
    best = far
    bl = int(-1)
    bp = int(-1)
    for l in range(L.nl):
        if stop == 1 and best < 0.0:
            break
        r = link(l, T[b, L.lf[l]], best, L, W, req, rmax, far)
        if r[0] < best:
            best = r[0]
            bl = l
            bp = int(r[1])
    for k in range(L.n_own):
        if stop == 1 and best < 0.0:
            break
        rq = req[L.pa[k], W.n + W.n_mesh + L.pb[k]]
        if rq > -0.9:                                        # (-1: this pair does not count)
            d = own(k, b, T, best, rq, L)
            if d < best:
                best = d
                bl = L.pa[k]
                bp = W.n + W.n_mesh + L.pb[k]
    v[b] = best
    vl[b] = bl
    vp[b] = bp

@wp.kernel
def clear_at(T: wp.array(dtype=wp.transform), frame: int, L: Links, W: Things, req: wp.array2d(dtype=wp.float32), rmax: wp.array(dtype=wp.float32), far: float,
             v: wp.array(dtype=wp.float32)):
    """The links of one frame alone, the frame at T[b] (a hand as it is, moved without its arm): the smallest (distance - wanted distance)."""
    b = wp.tid()
    best = float(far)
    for l in range(L.nl):
        if L.lf[l] == frame and best >= 0.0:
            r = link(l, T[b], best, L, W, req, rmax, far)
            best = wp.min(best, r[0])
    v[b] = best

@wp.kernel
def pairs(X: wp.array2d(dtype=wp.float32), L: Links, W: Things, T: wp.array2d(dtype=wp.transform), far: float, D: wp.array3d(dtype=wp.float32)):
    """Per arm pose: the distance of every link - thing pair, where below far."""
    b = wp.tid()
    place(X, b, L, T)
    for l in range(L.nl):
        f = T[b, L.lf[l]]
        C = wp.transform_point(f, L.lc[l])
        R = L.lr[l]
        w = wp.vec3(R + far, R + far, R + far)
        q = wp.bvh_query_aabb(W.bvh, C - w, C + w)
        k = int(0)
        while wp.bvh_query_next(q, k):
            i0 = face(C, k, W)
            if dist(C, k, W, R + far, i0) - R < far:
                top = D[b, l, k]
                for g in range(L.gfirst[l], L.gfirst[l] + L.gcount[l]):
                    if dist(wp.transform_point(f, L.gc[g]), k, W, L.gr[g] + top, i0) - L.gr[g] >= top:
                        continue
                    for i in range(L.first[g], L.first[g] + L.count[g]):
                        d = dist(wp.transform_point(f, L.sc[i]), k, W, L.sr[i] + top, i0) - L.sr[i]
                        if d < top:
                            top = d
                D[b, l, k] = top
        for m in range(W.n_mesh):
            u = wp.mesh_query_point_no_sign(W.mesh[m], wp.transform_point(W.out, C), R + far)
            if not u.result:
                continue
            top = D[b, l, W.n + m]
            for g in range(L.gfirst[l], L.gfirst[l] + L.gcount[l]):
                cg = wp.transform_point(W.out, wp.transform_point(f, L.gc[g]))
                z = wp.mesh_query_point_no_sign(W.mesh[m], cg, L.gr[g] + top)
                if not z.result:
                    continue
                for i in range(L.first[g], L.first[g] + L.count[g]):
                    cw = wp.transform_point(W.out, wp.transform_point(f, L.sc[i]))
                    h = wp.mesh_query_point_no_sign(W.mesh[m], cw, wp.max(L.sr[i] + top, 0.0001))
                    if h.result:
                        d = wp.length(cw - wp.mesh_eval_position(W.mesh[m], h.face, h.u, h.v)) - L.sr[i]
                        if d < top:
                            top = d
            D[b, l, W.n + m] = top
    for k in range(L.n_own):
        D[b, L.pa[k], W.n + W.n_mesh + L.pb[k]] = own(k, b, T, far, 0.0, L)
