"""HOST2_SEAT_HEIGHTS=1, default 0: a recap's text names the heights at which thumb and finger meet the cap where it LIES; this names them for the cap where it is TURNED, on the mouth, and
says for both how much of the cap's side then lies between the ends of the digits.

Why (copper at the balance, k 33, cap 46 mm across and 17 mm tall, 720 deg; every simulated step recorded, 12-24 20:35 to 20:50, only the first 90 deg): grip point 18 mm over the cap's middle: the count held
to the end in 3 of 4 (lean of the cap at most 10 deg, bottle pushed 0 to 4 mm a stroke); 21 to 26 mm: 1 of 7 (the cap tips about the digits' ends to 23 .. 47 deg, from 20 deg on no thread has it, the count goes
back to 0, the bottle is pushed 3 to 29 mm), from the bench 0 of 3, let go and gripped anew at that height 1 of 4.  On the bench the ends meet what the cap lies on: 21 mm is the lowest there; on the mouth there is
room below.  Played again on run6's next version (22:05 to 22:10, the same seven moves): 18 mm 3 of 3, 21 and 22 mm
1 of 4; whole recaps 4 of 5 gripped anew at 18 to 20 mm, 2 of 5 in the grip from the bench: how often it holds, not a wall.  In run4 + run5 20 of the 22 first grips of caps 17 to 19 mm tall were at 20 mm or more; for caps 27 mm tall the height made no difference between 12 and 30 mm (301 turns).
Facts only: nothing about which of the heights is better."""

from __future__ import annotations

import math
import os

import numpy as np


FLAT_M = 0.022                                               # said only for caps up to 22 mm tall: at 27 mm the height made no difference between 12 and 30 mm (301 turns), at 17 to 19 mm it did


def on() -> bool:
    return os.environ.get("HOST2_SEAT_HEIGHTS", "0") == "1"


def scene(sess, d) -> dict | None:
    """The cap as it will sit: _levels._scene's dict; None: it is on already, it is taller than FLAT_M, its container leans more than 20 deg, or it has no thread."""
    from rua.isaac import observe as OB
    from rua.skills import _facts as F
    from rua.skills import _levels as LV
    c, cfg = d["cap"], getattr(sess.inner.P(f"{d['n']}/ScrewCap"), "cfg", None)
    if c is None or c["on"] or cfg is None or getattr(cfg, "seat_pos", None) is None or abs(float(d["axis"][2])) < 0.94 or float(c["h"]) > FLAT_M:
        return None
    ax = np.asarray(d["axis"], float)
    foot = np.asarray(d["p"], float) + OB.qmat([float(x) for x in sess.inner.pose(d["n"])[1]]) @ np.asarray([float(x) for x in cfg.seat_pos])
    top = foot + ax * float(c["h"])
    lo, hi = F.at(sess, foot)[2], F.at(sess, top)[2]
    wide_under = float(c["r"]) - 0.0005 <= float(d["r"]) < float(c["r"]) + 0.003                             # a vial as wide as its cap
    seat = dict(c, lo=foot, hi=top, p=0.5 * (foot + top), axis=ax)
    return dict(lo=lo, hi=hi, wide=2.0 * float(c["r"]), rim=lo if wide_under else None, on=True, start=float(getattr(cfg, "thread_start_m", 0.005)), level=LV.levels(sess, seat, (f"{d['n']}_cap",)))


def line(sess, d) -> str | None:
    from rua.skills import _facts as F
    from rua.skills import _levels as LV
    if not on():
        return None
    C = F.closing(sess)
    k = scene(sess, d) if hasattr(C, "meets") else None
    if k is None:
        return None
    rows, none = LV.ways(C, k)
    now = None if F.holder(sess, f"{d['n']}_cap") else LV._scene(sess, d)                 # in a hand: nothing it lies on
    return text(C, k, rows, none, (now, LV.ways(C, now)[0]) if now is not None and not now["on"] else None)


def between_mm(row, high) -> int | None:
    """How much (mm) of a cap's side lies between thumb and finger: from the higher of their two ends up to its upper edge.  row: one of closing.meets()["rows"].  Pure."""
    fs = [v[0] for k, v in row.items() if k != "thumb" and v is not None]
    if row.get("thumb") is None or not fs:
        return None
    return int(round(max(0.0, min(high, 0.5 * high - max(row["thumb"][0], min(fs))))))


def ways_text(C, k, rows, loose=None) -> str:
    """'<way>: <shape> a to b mm (n to m of its h mm between them; where it lies now not under c mm, p)'"""
    from rua.skills import _levels as LV
    high, wide = round(1e3 * (k["hi"] - k["lo"]), 1), round(1e3 * k["wide"], 1)
    by = {LV._words_of(w): (p, r) for w, p, r in getattr(C, "CAP_WAYS", C.WAYS)}
    over = lambda q, z: int(round(1e3 * (z - 0.5 * (q["lo"] + q["hi"]))))                 # noqa: E731
    now = {(w, s): over(loose[0], a) for w, got in loose[1] for s, a, _b in got} if loose else {}

    def one(w, s, a, b):
        m = C.meets(s, wide, high, tuple(C.up_in_hand(*by[w])))
        n = lambda o: between_mm(m["rows"].get(o) or {}, high)                              # noqa: E731
        a, b, c = over(k, a), over(k, b), now.get((w, s))
        r = lambda x, y: f"{x}" + (f" to {y}" if y != x else "")                          # noqa: E731
        lies = "" if c is None or c <= a or n(c) is None else f"; where it lies now not under {c} mm, {n(c)}"
        return f"{s} {r(a, b)} mm" + ("" if None in (n(a), n(b)) else f" ({r(n(a), n(b))} of its {high:.0f} mm between them{lies})")
    return "; ".join(f"{w}: " + ", ".join(one(w, *g) for g in got) for w, got in rows)


def text(C, k, rows, none, loose=None) -> str:
    """loose: (scene, ways) of the same cap where it lies now, or None.  Pure but for the rays of k["level"]."""
    from rua.skills import _levels as LV
    s = ways_text(C, k, rows, loose) if rows else "no height in any of the ways looked at"
    return (f"Where the digits meet the cap once it is on the mouth (its middle is then at z {0.5 * (k['lo'] + k['hi']):.3f} at its seat, up to {1e3 * k.get('start', 0.005):.0f} mm higher on the thread start): with the grip point so far over the cap's middle, "
            f"thumb and finger of a closing hand press on its side, each within {LV.LEVEL_DEG:.0f} deg of level, and so much of its side lies between their ends and its upper edge: {s}."
            + (f" On the mouth at no height: {'; '.join(w for w, _m in none)}." if none and rows else ""))
