"""where the surface a container stands on ends, in the first message of an uncap.

HOST2_SURFACE_ENDS=1 (default 0).  An uncap ends with the cap set down where the policy likes, and nothing said where the bench ends to the left, to the right or behind the bottle: "Free space around .. : +y
more than 400 mm" is about what stands beside it, not about what is under it.  Lab 2's four weighing tables are 1.8 m wide with 0.2 m between them; the acid bottle stands 0.17 m from the left end of its table
(y 0.21).  The cap was carried to y 0.200 and let go 20 and 50 mm over the table in two runs (run3 slot 9 k 191, run4 slot 14 k 55) and lay on the floor between the tables: CAP_DROPPED.

The front edge alone is no line of its own: "Between the robot and .." has it.  Rays straight down from just above the level of the container's base, in the four directions of the action frame."""
from __future__ import annotations

import math
import os

import numpy as np

SWITCH = "HOST2_SURFACE_ENDS"
REACH_M, STEP_M, ABOVE_M = 0.45, 0.005, 0.02
DROP_M = 0.06              # lower than this under the base: the surface has ended (a pad, a mat or a rack's foot on a bench is not an end)
SEAM_M = 0.015             # a joint between two tops is not an end
SIDES = (("to the left", 1, 1), ("to the right", 1, -1), ("behind it", 0, 1), ("toward the robot", 0, -1))         # (words, axis of the action frame, sign)


def on() -> bool:
    return (os.environ.get(SWITCH) or "0") not in ("0", "")


def ends(level, x, y, z, r) -> list:
    """[(words, axis, coordinate where it ends, coordinate where one as high begins again | None, what is under the gap: (z, name))].  level(x, y, z0) -> [(z, name)]: everything under that point, z0 down."""
    out = []
    for words, ax, sg in SIDES:
        n, edge, below, back = int(round(REACH_M / STEP_M)), None, None, None
        for k in range(int(math.ceil(r / STEP_M)), n + 1):
            p = [x, y]
            p[ax] += sg * k * STEP_M
            under = level(p[0], p[1], z + ABOVE_M)
            if any(h >= z - DROP_M for h, _w in under):
                if edge is not None:
                    if k * STEP_M - edge >= SEAM_M:
                        back = k * STEP_M
                        break
                    edge = below = None
            elif edge is None:
                edge, below = k * STEP_M, max(under, default=(0.0, "floor"))
        if edge is not None and (back is not None or n * STEP_M - edge >= SEAM_M):
            at0 = (x, y)[ax]
            out.append((words, ax, at0 + sg * edge, None if back is None else at0 + sg * back, below))
    return out


def say(what, z, rows) -> str | None:
    """None where nothing but the front edge ends within reach."""
    if not any(w != "toward the robot" for w, *_r in rows):
        return None
    part = []
    for words, ax, e, back, (bz, who) in rows:
        c = "xy"[ax]
        part.append(f"{words} at {c} {e:.2f} (under it " + ("the floor" if bz < 0.02 else f"z {bz:.3f}, {who}") + (f", as far as {c} {back:.2f}" if back is not None else "") + ")")
    return f"The surface {what} stands on (z {z:.3f}) ends " + "; ".join(part) + "."


def _level(sess):
    """level() of the running simulator: every collider under a point of the action frame but the robot's own."""
    from rua.host2.manual import agent_facts
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    inner = sess.inner
    T, o, sk = np.asarray(OB.T_world_base(inner), float), np.asarray(OB.env_origin(inner), float), CL._skip(inner, ())

    def level(x, y, z0):
        w = T[:3, :3] @ np.array([x, y, z0]) + T[:3, 3] + o
        rows = []
        for dist, body, coll in CL._rays(w, np.array([0.0, 0.0, -1.0]), z0 + 0.2):
            path = body or coll
            if not any(path.startswith(p) or str(coll).startswith(p) for p in sk):
                rows.append((z0 - float(dist), agent_facts(CL.body_label(path, coll))))
        return rows
    return level


def line(sess, cid, d) -> str | None:
    if not on() or d.get("held") or float(d.get("tilt") or 0.0) > 15.0:
        return None
    from rua.skills import _facts as F

    b = F.at(sess, d["base"])
    return say(cid, b[2], ends(_level(sess), b[0], b[1], b[2], float(d["r"])))
