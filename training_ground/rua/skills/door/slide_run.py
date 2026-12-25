"""HOST2_SLIDE_RUN=1, default 0: a part that slides on a level leaf with a low knob on it: along which line the ends of the digits run while a hand closes and opens at that knob.

The balance's top door, all 158 tries of run5 and run6, every call read: with the fingers forward and the palm down the digits' ends run along the line the door slides on, just over or on the pane, and it slides with
0.9 N: a closing took it 15 mm or more toward the robot in 279 of 607, an opening away from the robot in 210 of 343, the wrong way for the step in 180 of 950.  Nothing in the text said so.

Said: how far fingers and thumb run along the slide and which way, for the ways a hand stands clear there; and the ways (also fingers across, palm down, which the look tries for such a part) in which they run
across it.  Only for a knob that stands LOW_GRIP's 3 to 25 mm out of a leaf that lies level, with no room under it for a digit, and a body whose module knows its digits' ends (closing.ends_run)."""
from __future__ import annotations

import os
import re

import numpy as np

ACROSS = (("left", "down"), ("right", "down"))
ALONG_MM, SIDE_MM = 40.0, 15.0         # it is said to run along the slide from the first on, across it up to the second
GAP_M = 0.003                          # room under it in which no digit goes
LIGHT_N = 3.0                          # a slide that a digit rubbing on it takes along (the balance's: 0.9)


def on() -> bool:
    return os.environ.get("HOST2_SLIDE_RUN", "0") == "1"


def level_knob(sess, P) -> bool:
    from rua.skills import _facts as AF
    from rua.skills import _low_grip as LG

    if not P.slide:
        return False
    g = AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit"))
    b, n, p = g.get("grip"), g.get("out"), g.get("proud")
    return bool(b and n is not None and p is not None and LG.LOW_M <= p <= LG.HIGH_M and (g.get("gap") or 0.0) <= GAP_M and AF.way(sess, n, 4)[2] >= LG.LEVEL_COS)


def runs(C, opens, axis) -> list:
    """[(fingers, palm, shape, how far (mm) the fingers' ends run along axis while the hand closes, the thumb's end)] for every way of opens; axis: the slide in the action frame."""
    from rua.host2 import hand_words as HW

    out = []
    for (h, f, m), shapes in opens.items():
        R = np.asarray(HW.rot(HW.orientation({"fingers": f, "palm": m}, [0.0, 0.0, 0.0, 1.0])), float)
        for s in shapes:
            e = C.ends_run(s)
            out.append((f, m, s, *(1e3 * float(R @ np.asarray(C.of_hand(e[d], h), float) @ np.asarray(axis, float)) for d in ("fingers", "thumb"))))
    return out


def told(rows, axis, fr) -> str | None:
    """The sentence of runs(): None where no way runs along the slide."""
    along, across = {}, []
    for f, m, s, a, b in rows:
        if max(abs(a), abs(b)) >= ALONG_MM:
            along.setdefault((f"fingers {f}, palm {m}", a > 0.0), {})[s] = (round(abs(a)), a * b < 0.0)
        elif max(abs(a), abs(b)) <= SIDE_MM and (f, m) not in across:
            across.append((f, m))
    if not along:
        return None
    way = lambda up: str([round(float(c) * (1.0 if up else -1.0), 2) + 0.0 for c in axis])      # noqa: E731
    t = "; ".join(f"with {w} the ends of its fingers run along {way(up)} ({', '.join(f'{s} up to {v[0]} mm' for s, v in sh.items())}){" and its thumb's the other way" if all(v[1] for v in sh.values()) else ''}; while it opens each runs back" for (w, up), sh in along.items())
    return f"While a hand closes at the middle of that grip: {t}. The leaf slides with {fr:.1f} N and goes along with what rubs on it or meets its grip." + (f" With {'; '.join(f'fingers {w[0]} {w[1]}' for w in _grouped(across))} they run across the slide." if across else "")


def _grouped(ways) -> list:
    """[("left", "down"), ("right", "down")] -> [("left or right,", "palm down")]"""
    by = {}
    for f, m in ways:
        by.setdefault(m, []).append(f)
    return [(f"{' or '.join(fs)},", f"palm {m}") for m, fs in by.items()]


def lines(sess, P, v, opens) -> list:
    from rua.skills import _facts as AF

    try:
        C = AF.closing(sess)
        if not opens or not hasattr(C, "ends_run") or not level_knob(sess, P):
            return []
        u, j = sess.step["instrument"], sess.step["gesture"]["joint"]
        fr = re.search(r"([\d.]+) N of friction", AF.part_force(sess, u, j, AF.part_geometry(sess, u, j, unit=sess.step["gesture"].get("unit"))) or "")
        if fr is None or float(fr[1]) > LIGHT_N:
            return []
        axis = AF.way(sess, P.axis)
        t = told(runs(C, opens, axis), axis, float(fr[1]))
        return [t] if t else []
    except Exception:  # noqa: BLE001 - the lines after this one stay
        return []
