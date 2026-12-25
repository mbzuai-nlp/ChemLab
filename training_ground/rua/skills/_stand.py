"""The ring with which a tool's stand holds it, measured once for everybody who asks.

ring(inner, name): level rays from the axis of the tool AT ITS HOME (inner._dock_pose, so it does not matter where the tool is now, and new homes are followed), every 8 mm of its height, 24
directions; the ring is where 12 or more of them meet something within 30 mm, its open side the sum of the directions that meet nothing within 80 mm.  The same rays and limits as the start facts
(rua/skills/_facts.stand_line), which say it in words.  Asked by: the text's place for the hand on the way back (_tool_words, HOST2_STAND_NOTCH) and the place where the robot stands at the
start (host2/labtask/start_reach.py: the tool has to come out of its stand, and in again)."""
from __future__ import annotations

import math

import numpy as np

STEP_M, RAYS, NEAR_M, FAR_M, ROUND = 0.008, 24, 0.03, 0.08, 12
LIFT_M = 0.008                      # so high over its home a tool is brought in: its handle then slides over the ring, not into it, and the hand's lower finger is off the ring
TAKES_M, TAKES_DEG = 0.025, 12.0    # let go within these the stand takes the tool (the scene's dock); a fact of the build, read by nobody's judge from here


def ring_of(axis, look, dirs) -> dict | None:
    """axis: [points up the tool]; look(point, dir) -> (distance m, name) or None; pure.  {"lo", "hi": first and last index of the axis with a ring round it, "open": sum of the free directions, "who"}"""
    ks, out, who = [], np.zeros(3), {}
    for k, x in enumerate(axis):
        hits = [look(x, d) for d in dirs]
        close = [h for h in hits if h is not None and h[0] < NEAR_M]
        if len(close) < ROUND:
            continue
        ks.append(k)
        for h in close:
            n = h[1].split("/")[0].removeprefix("Prop_")
            who[n] = who.get(n, 0) + 1
        out += sum((d for d, h in zip(dirs, hits) if h is None), np.zeros(3))
    return {"lo": ks[0], "hi": ks[-1], "n": len(ks), "open": out, "who": max(who, key=who.get)} if ks else None


def ring(inner, name) -> dict | None:
    """{"home": (p, R) as the scene keeps it, "open": unit vector (world, level) or None when no side is open, "lo_m", "hi_m": the heights over the tool's working end between which the stand is
    round it, "who": the stand}; None: nothing is round it (the tool has no such stand)."""
    from matterix_tasks.chemlab_embodied import tools as T
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    p, q = inner._dock_pose(name)
    p, R = np.asarray([float(c) for c in p]), np.asarray(OB.qmat([float(c) for c in q]), float)
    t = T.TOOLS[inner.scene.tool_objs[name][1]]
    g, w = (p + R @ np.asarray([float(c) for c in v], float) for v in (t.tcp_local, t.work_local))
    o, sk, u, n = np.asarray(OB.env_origin(inner), float), CL._skip(inner, [name]), g - w, float(np.linalg.norm(g - w))
    ss = np.arange(0.4, 1.15, STEP_M / max(0.05, n))
    dirs = [np.array([math.cos(a), math.sin(a), 0.0]) for a in (2.0 * math.pi * k / RAYS for k in range(RAYS))]
    r = ring_of([w + s * u + o for s in ss], lambda x, d: CL.first_other(CL._rays(x, d, FAR_M), sk), dirs)
    if r is None:
        return None
    m = float(np.linalg.norm(r["open"]))
    return {"home": (p, R), "open": r["open"] / m if m > 0.5 * r["n"] else None, "lo_m": float(ss[r["lo"]]) * n, "hi_m": float(ss[r["hi"]]) * n, "who": r["who"]}
