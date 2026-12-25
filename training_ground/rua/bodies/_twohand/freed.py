"""HOST2_FREED_GOAL=1 (default 0): a hand that was told to open and could not, because something at its place holds its fingers back, is judged at the GOAL with its fingers as
ordered.  The finder counts such fingers at three places at once: as they are held back now, half way, and as ordered (picture(): q_to).  Near the start that is right; at the goal the hand has come away and the
fingers have opened.  run6, rounds 1 to 10: 24 moves after a hand() whose thumb had stopped on the instrument in front of it (hand open 55 mm as the move began, 177 mm ordered) were refused, "the end of the right
index finger would be 13 mm inside ..", with "there the hand stands clear with shape power, value 1.00" behind it: the very opening that had been ordered.
Only asked where the finder has refused the goal itself for a finger of that hand, only for an empty hand, only for fingers that OPEN; taken only when the way then reaches the goal, else the first word stands."""
from __future__ import annotations

import os

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def on() -> bool:
    return os.environ.get("HOST2_FREED_GOAL", "0") == "1"


def spread(b, q, side) -> float:
    """how far the thumb's last link stands from the index finger's (m): grows when the hand opens"""
    from . import around as AR

    last = {f: [l for l in b["spheres"] if l.startswith(side) and f in l][-1] for f in ("thumb", "index")}
    T = AR.Moving(b["tree"], q, [], [], []).link
    c = {f: np.asarray(T[l][1]) @ np.asarray(b["spheres"][l])[:, :3].mean(0) + np.asarray(T[l][2]) for f, l in last.items()}
    return float(np.linalg.norm(c["thumb"] - c["index"]))


def again(b, w, q, q_to, held, ask):
    """w: the finder's word with the fingers held back; ask(q, q_to): the same question with other finger angles.  -> the word that counts."""
    if not on() or w is None or not q_to:
        return w
    part = str((w.info.get("goal_inside") or {}).get("part") or "")
    side = part.split("_")[0]
    if side not in ("left", "right") or held.get(side) or not any(f in part for f in FINGERS):
        return w
    to = {n: v for n, v in q_to.items() if n.split("_")[0] == side}
    if not to or spread(b, {**q, **to}, side) <= spread(b, q, side) + 0.003:
        return w
    w2 = ask({**q, **to}, {n: v for n, v in q_to.items() if n not in to})
    return w2 if w2 is None or w2.Q is not None and not (w2.goals or w2.info.get("goal_inside")) else w          # (Q None: no way was found)
