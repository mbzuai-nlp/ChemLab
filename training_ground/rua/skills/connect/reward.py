"""connect: for every port the verb names, one tube end: a hand comes to the tube (0 .. 0.2), has it (0.3), its nut face comes to the port
(0.3 .. 0.85), it is seated (1).  The mean over the ports, each tube end counted for one port only (12-22: one held between two ports
stood for both, 0.78, and seating it fell to 0.48).  A tube end newly on another port: half."""
from __future__ import annotations

import itertools
import math

import numpy as np

from rua.skills import _reward as RW


def tube_dist(plug, n):
    """h -> distance of a hand's grasp point from the free length of tube end n (its nut left out: the hold rule is on the tube)."""
    p, z = plug.stub_pose(n)
    S = plug.PAS.SPEC.STUB
    a = np.asarray(p, float) + float(S["nut_len_m"]) * np.asarray(z, float)
    b = np.asarray(p, float) + float(S["tube_len_m"]) * np.asarray(z, float)

    def f(h):
        t = max(0.0, min(1.0, float((h.p - a) @ (b - a)) / max(1e-12, float((b - a) @ (b - a)))))
        return float(np.linalg.norm(h.p - a - t * (b - a)))
    return f


@RW.judged("connect")
def phi(inner, ctx, r):
    plug, ends, stubs = ctx.get("plug"), r.get("ends") or [], r.get("stubs") or {}
    if plug is None or not ends:
        return RW.missing()
    seated = r.get("seated") or {}
    free = [n for n, s in stubs.items() if s["seated"] not in ends]
    todo, worth, dmin, dport = [p for p in ends if not seated.get(p)], {}, None, None
    for p in todo:
        P, _n = plug.port(p)
        for n in free:
            near_, d = RW.reach(ctx, n, tube_dist(plug, n))
            dp = math.dist(stubs[n]["nut_face"], P)
            to = RW.way(dp, RW.start(ctx, ("port0", n, p), dp))
            worth[p, n] = 0.3 + 0.55 * to if stubs[n]["held"] else (0.2 * near_ if RW.touch_item(ctx, n)[0] <= 0.0 else 0.25)
            dmin = d if dmin is None or (d is not None and d < dmin) else dmin
            dport = dp if dport is None else min(dport, dp)
    who = itertools.permutations(free + [None] * len(todo), len(todo))                    # which tube end for which port: the best way round
    p = (len(ends) - len(todo) + max(sum(worth.get(k, 0.0) for k in zip(todo, ns)) for ns in who)) / len(ends)
    if r.get("wrong_port"):
        p *= 0.5
    held = any(s["held"] for s in stubs.values())
    return RW.out(0.95 * p, "carry" if held else ("release" if not todo else "reach"), hand_m=dmin, to_port_m=dport,
                  seated=len(ends) - len(todo), ports=len(ends))
