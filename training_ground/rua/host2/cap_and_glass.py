"""HOST2_CAP_AND_GLASS=1 (default 0): a hand with its thumb on a standing vessel and its fingers on that vessel's own cap (or the other way round) is told so.

While the vessel stands, vessel and cap are two things to the hand (session._finger_on), so neither "holding" nor "gripped" is set and the line ended "holding nothing": the policy opened again.  run3
(a measuring program): 438 such closings in 188 tries, opened again 205, lifted next 113; of those 113 lifts 69 took the vessel along.  Words only: gripped() and every rule that uses it stay as they are."""
from __future__ import annotations

import os

import numpy as np

ENV, LEAST_N = "HOST2_CAP_AND_GLASS", 0.3            # N of each side: the body's HOLD_FINGER_N


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def _screwed(sess, name) -> bool:
    from rua.skills import _facts as F
    d = sess._in_body_frame(lambda: F.item(sess, name))
    return bool(d and d.get("cap") and d["cap"].get("on"))


def each_on(sess, side) -> dict:
    """{"each_on": [thumb's, fingers'], "one_piece": vessel}, or {}."""
    if not on():
        return {}
    try:
        b = sess.bs
        for n in b.obj_names:
            if n.endswith("_cap") or f"{n}_cap" not in b.obj_names:
                continue
            g, c = b.obj_names.index(n), b.obj_names.index(f"{n}_cap")
            f = {d: [float(np.linalg.norm(sum(b.f_mat[b.si[l], k] for l in ls))) for k in (g, c)] for d, ls in b.finger_links[side].items()}
            fingers = [max(f[d][i] for d in f if d != "thumb") for i in (0, 1)]
            for i, j in ((0, 1), (1, 0)):
                if f["thumb"][i] >= LEAST_N and fingers[j] >= LEAST_N and _screwed(sess, n):
                    return {"each_on": [(n, f"{n}_cap")[i], (n, f"{n}_cap")[j]], "one_piece": n}
    except Exception:  # noqa: BLE001 - a fact for the state, never the end of a motion
        pass
    return {}


def words(v, thing=str) -> str:
    n = v.get("one_piece")
    return f"; that cap is screwed on, so {thing(n)} with its cap is between them" if n else ""
