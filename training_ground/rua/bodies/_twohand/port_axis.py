"""HOST2_PORT_AXIS=1 (default 0): a thing that goes into an opening that LIES (a syringe into the channel of the NanoAssemblr Ignite's turning block) goes in along the opening's axis.

What was wrong.  The channel's wall stands 25.5 mm out from the port all round (18.4 mm across, the barrel 16.4: 1.0 mm of play).  The way finder led the hand to a goal in there by any line that touches nothing by more
than 4.9 mm (a held thing's balls are coarse): from beside, 5 to 6 mm off the axis when the tip came to the wall's edge; there the syringe stopped with 14 N, 24 mm short, and was pushed back in the fingers.  PLGA k 98
and 206, run6: straight to the seat 1 of 7; by hand on 12-25, one hold, 44 mm over the tip: straight 0 of 2, by way of the point 60 mm out on the axis 1 of 1.  The model goes straight to the seat it is told in most tries,
as a person would say "into the channel": that the last stretch is straight in is the arm's business.  Things up to 12 mm thick have had that way since 12-22 (_by_its_line), upright holes for thicker ones have
HOST2_HOLE_AXIS (0: no gain shown there); this is the same way for thick things in openings that do not stand upright.  No other place has one in the seven tasks (seat_axis, 12-24: of 154 places only these two lie).

What it does.  At the goal the held thing stands in an opening, shut all round, and lies (its axis more than 45 deg from upright): the arm poses along its own axis out of there are reckoned, until 15 mm of air are round it.  A way that
comes into that stretch more than BESIDE_M beside the axis or more than BESIDE_DEG askew counts as one that meets the opening, and the last stretch goes along the axis.  A way that is on the axis already is not touched.
No such way found: as before.  The last stretch goes at INTO_M_S at most, as a hand slows down before a narrow hole.  Motion of the arm only; no text, no judge, no pay."""
from __future__ import annotations

import math
import os
import time

import numpy as np

LIES_Z, BESIDE_M, BESIDE_DEG, SNAP_DEG, LONG = 0.7, 0.0012, 2.5, 6.0, 2.0
OUT_M, IN_STEP_M = 0.060, 0.010
BENDS, SPREAD_RAD, MORE, ROOM_M = 48, 0.6, 3, 0.005                          # other bends of the arm looked at, tried after the first, and the room the arm (not the hand) should have on the way in
SIDE_M, SHUT_M = 0.010, 0.003
INTO_M_S = 0.05                                             # into an opening with 1 mm of play: at 0.15 m/s the arm's joints trailed their targets by up to 15 mrad and the end drifted 1.2 -> 3.3 mm off the axis on those 45 mm (k 206)


def on() -> bool:
    return os.environ.get("HOST2_PORT_AXIS", "0") == "1"


def own_line(ball, line, axes) -> np.ndarray:
    """A held thing's long axis in the palm's frame.  ball (n, 4): its balls; line: the axis laid through them (zeros: Finder._line_of finds it too thick for its length, as a syringe with its finger flange); axes: the
    thing's own three axes there (columns).  The own axis within SNAP_DEG of the line (the flange turns that by a degree); without a line the own axis along which the thing is LONG times as long as across."""
    A = np.asarray(axes, float)
    if np.abs(line).any():
        c = A.T @ np.asarray(line, float)
        k = int(np.abs(c).argmax())
        return A[:, k] * math.copysign(1.0, c[k]) if abs(c[k]) > math.cos(math.radians(SNAP_DEG)) else np.asarray(line, float)
    b = np.asarray(ball, float)
    e = [float((b[:, :3] @ A[:, k] + b[:, 3]).max() - (b[:, :3] @ A[:, k] - b[:, 3]).min()) for k in range(3)]
    k = int(np.argmax(e))
    return A[:, k] if e[k] > LONG * max(e[i] for i in range(3) if i != k) else np.zeros(3)


def at_port(fd, mv, sc, x, side, held, palm_w, near_m, thin_m, thick_m) -> bool:
    """Whether the long thing in this hand (half as thick as thin_m to thick_m: thinner ones have their way since 12-22) stands in an opening at arm pose x, the goal, and lies there; its long axis then stands in sc.line,
    for this one plan, and sc.at_port is True.  An opening: SIDE_M to any side of its axis it would be in what stands round it (a bottle that lies over a beaker's rim to pour is in none)."""
    if "line_was" in sc.__dict__:                            # (a picture that was kept from a plan before)
        sc.line, sc.at_port = sc.line_was, False
        del sc.line_was
    link = fd.b["palms"][side][0]
    F = D = None
    for n, i in enumerate(np.nonzero(sc.is_held)[0]):
        if sc.on[i] != link or not thin_m < float(sc.half[n, 0]) <= thick_m:
            continue
        b = [k for k, w in enumerate(sc.room.bodies) if sc.links[i] in (fd.name(w), "held " + fd.name(w)) and any(w == h or w.startswith(h + "/") for h in held[side])]
        if not b:                                            # something that rides on the thing held
            continue
        u = own_line(sc.held_balls[n], sc.line[n], np.asarray(palm_w[side][0]).T @ sc.pose[0][b[0]])
        if not np.abs(u).any():
            continue
        F = mv.fk(np.asarray(x, float)[None]) if F is None else F
        u_r = mv.at(F, link)[1][0] @ u
        if abs(float(u_r[2])) >= LIES_Z:
            continue
        D = sc.pairs(np.asarray(x, float)[None])[0] if D is None else D
        if float(np.where(sc.own | sc.ghost[i], 1.0, D[i]).min()) < near_m and shut_round(mv, sc, F, link, i, u_r):
            sc.line_was, sc.line = sc.line, np.array(sc.line, float)
            sc.line[n], sc.at_port = u, True
            sc.port_out = outward(mv, sc, x, link, i, u_r)     # out of it, in the root's frame
            return True
    return False


def shut_round(mv, sc, F, link, i, u) -> bool:
    """Whether the held thing (row i), moved SIDE_M to any of eight sides of its axis u, is in what stands round it."""
    t = np.full((len(sc.links), sc.n), -1.0)
    t[i, ~(sc.own | sc.rides | sc.ghost[i])] = 0.0
    a = np.cross(u, [0.0, 0.0, 1.0])
    a /= np.linalg.norm(a)
    b, f = np.cross(u, a), mv.link[link][0]
    v = sc.clear_at(f, F[0][f][0], np.stack([F[1][f][0]] + [F[1][f][0] + SIDE_M * (math.cos(k * math.pi / 4) * a + math.sin(k * math.pi / 4) * b) for k in range(8)]), sc.req(t), far=0.03)
    return float(np.max(v[1:])) < min(-SHUT_M, float(v[0]) - SHUT_M)


def outward(mv, sc, x, link, i, u, steps=(0.015, 0.030, 0.045, 0.060)) -> np.ndarray:
    """u or -u: the one along which the held thing (row i) comes free of what stands round it (looked at over 60 mm: an opening may go right through)."""
    t = np.full((len(sc.links), sc.n), -1.0)
    t[i, ~(sc.own | sc.rides | sc.ghost[i])] = 0.0
    f = mv.link[link][0]
    F = mv.fk(np.asarray(x, float)[None])
    v = sc.clear_at(f, F[0][f][0], np.stack([F[1][f][0] + k * s * u for k in (1.0, -1.0) for s in steps]), sc.req(t), far=0.03)
    v = np.minimum(np.asarray(v, float), 0.03).reshape(2, -1).sum(1)
    return u if v[0] >= v[1] else -u


def from_outside(mv, sc, x, starts, h, cost) -> list:
    """Arm poses at the goal x's hand place that an arm comes to which stands OUT_M out on the axis first and goes straight in from there (as the port's line tells it, and as the body's look finds it free)."""
    (g,), (R,) = mv.at(mv.fk(x[None]), *h)
    n = len(starts)
    y = np.asarray(starts, float)
    for k in range(int(round(OUT_M / IN_STEP_M)), -1, -1):
        y, ok = mv.solve(y, [h], [(np.repeat((g + k * IN_STEP_M * sc.port_out)[None], n, 0), np.repeat(R[None], n, 0))], cost, iters=60, nom=y, **({} if k else dict(pos_tol=3e-4, rot_tol=2e-3)))
        if not ok.any():
            return []
        y, n = y[ok], int(ok.sum())
    return list(y)


def bends(mv, x, own, h, g, R, cost) -> np.ndarray:
    """Arm poses round x with the hand (h) at g, turned R: near a pose taken by chance first, then exactly there without a pull to that pose (both at once: 1 of 48 came out, the wrist at its limit; so: 30)."""
    X0 = x + np.random.default_rng(0).normal(0.0, 1.0, (BENDS, len(x))) * np.where(own, SPREAD_RAD, 0.0) * np.linspace(0.2, 1.8, BENDS)[:, None]
    to = [(np.repeat(g[None], BENDS, 0), np.repeat(R[None], BENDS, 0))]
    Y, _ok = mv.solve(X0, [h], to, cost, iters=60, nom=X0)
    Y, ok = mv.solve(Y, [h], to, cost, iters=80, null=0.0, pos_tol=1e-4, rot_tol=4e-4)
    return np.asarray(Y)[np.asarray(ok, bool)]


def drawn_out(mv, sc, Y, h, g, R, cost, room) -> np.ndarray:
    """The hand drawn out along the axis from each arm pose of Y, all at once: the least room the arm has on the way (below zero: it is in something, or no arm pose leads on)."""
    Y, n = np.array(Y, float), len(Y)
    r, on_ = np.full(n, 1.0), np.ones(n, bool)
    for k in range(1, int(round(OUT_M / IN_STEP_M)) + 1):
        Y, ok = mv.solve(Y, [h], [(np.repeat((g + k * IN_STEP_M * sc.port_out)[None], n, 0), np.repeat(R[None], n, 0))], cost, nom=Y)
        on_ &= np.asarray(ok, bool)
        r = np.minimum(r, room(Y))
    return np.where(on_, r, -1.0)


def legs(fd, mv, sc, X, side, limit_s=1.5):
    """Finder._line_out from the goal X[-1], one after the other: with the arm bent as it was planned; when the arm itself meets something on that line (the elbow, a housing), from other bends of the arm with the hand in the
    same place: first those it has when it comes from outside, then the nearest; those that pass everything by ROOM_M, last those that only touch nothing, the roomiest first.  Nothing comes: none leads out along the
    axis; the way stays as it was."""
    X = np.asarray(X, float)
    h, x = fd.b["palms"][side], X[-1]
    got = fd._line_out(mv, sc, x, side, True)
    if got is not None:
        yield got
        return                                               # (as it was planned: nothing else is looked at)
    arm = ~sc.is_held & (sc.lf != mv.link[h[0]][0])          # (hand and fingers stand the same at every bend)
    if not arm.any():
        return
    off = np.broadcast_to(sc.own[None, :] | sc.ghost, (len(sc.links), sc.n))

    def room(Y):
        return np.where(off[None], 1.0, sc.pairs(np.asarray(Y, float)))[:, arm].reshape(len(Y), -1).min(1)

    (g,), (R,) = mv.at(mv.fk(x[None]), *h)
    own = np.array([all(j not in js for s, js in fd.b["arms"].items() if s != side) for j in mv.joints])
    cost = np.where(own, [fd.b.get("cost", {}).get(j, 1.0) for j in mv.joints], 1e6)
    Z = from_outside(mv, sc, x, X[np.unique(np.linspace(0, len(X) - 1, 5).astype(int))], h, cost)
    Z = np.array([*Z, *bends(mv, x, own, h, g, R, cost)])
    if len(Z):
        r = np.minimum(room(Z), drawn_out(mv, sc, Z, h, g, R, cost, room))
        far = np.abs(Z - x).max(1)
        Z = Z[[k for k in np.lexsort((np.where(r >= ROOM_M, far, -r), r < ROOM_M)) if r[k] >= -ROOM_M]]      # with room to spare: the nearest first; then the roomiest first
    tried, less, t0 = [x], [], time.perf_counter()           # (the time for the bends themselves: a busy machine still looks at one)
    for z in Z:
        if min(float(np.abs(z - v).max()) for v in tried) < 0.1:
            continue                                         # as good as one that was looked at
        if len(tried) > 1 and time.perf_counter() - t0 > limit_s:
            break
        tried.append(z)
        got = fd._line_out(mv, sc, z, side, True)
        r = -1.0 if got is None else float(room(got).min())
        if r >= ROOM_M:
            t1 = time.perf_counter()
            yield got
            t0 += time.perf_counter() - t1                   # (what the caller does with it is not this one's time)
        elif r >= 0.0:
            less.append((r, got))
    yield from (got for _r, got in sorted(less, key=lambda v: -v[0]))


def slowly(cum, n, step_m, dt) -> np.ndarray:
    """cum: the physics steps at which each point of a way is due; its last n pieces, step_m each, not faster than INTO_M_S."""
    d = np.diff(cum)
    d[len(d) - n:] = np.maximum(d[len(d) - n:], step_m / (INTO_M_S * dt))
    return np.concatenate([[0.0], np.cumsum(d)])


def beside(fd, mv, sc, X, side, leg, over_m) -> tuple | None:
    """leg: arm poses from the goal out along the axis (Finder._line_out).  -> (index of the first arm pose of the way X that is in the opening's stretch beside or askew of the axis, row of the held thing, thing it stands in)."""
    link = fd.b["palms"][side][0]
    rows = [(n, i) for n, i in enumerate(np.nonzero(sc.is_held)[0]) if sc.on[i] == link and np.abs(sc.line[n]).any()]
    if not rows or len(leg) < 2:
        return None
    n, i = rows[0]
    (p0, p1), (R0, _R1) = mv.at(mv.fk(np.asarray(leg)[[0, -1]]), link)
    long = float(np.linalg.norm(p1 - p0))
    if long < 1e-6:
        return None
    u = (p1 - p0) / long
    ball = sc.held_balls[n][:, :3]
    s = ball @ (R0.T @ u)
    c = sc.line[n] if float((R0 @ sc.line[n]) @ u) >= 0.0 else -sc.line[n]
    foot = ball[int(s.argmin())]
    foot = ball.mean(0) + c * float((foot - ball.mean(0)) @ c)          # the end that goes in, on the thing's own axis
    p, R = mv.at(mv.fk(np.asarray(X, float)), link)
    e = p + np.einsum("bij,j->bi", R, foot) - (p0 + R0 @ foot)
    along = e @ u
    off = np.linalg.norm(e - along[:, None] * u, axis=1)
    askew = np.degrees(np.arccos(np.clip(np.einsum("bij,j->bi", R, c) @ u, -1.0, 1.0)))
    k = np.nonzero((along < long - over_m + 0.004) & (along > 0.001) & (off < 0.08) & ((off > BESIDE_M) | (askew > BESIDE_DEG)))[0]
    if not len(k):
        return None
    D = np.where(sc.own, 1.0, sc.pairs(np.asarray(leg)[[0]])[0][i])
    return int(k[0]), int(i), int(D.argmin())
