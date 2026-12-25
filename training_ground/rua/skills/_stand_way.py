"""HOST2_STAND_WAY=1 (default 0 = no word): whether move() finds a way for the empty hand from where it is now to a pipette's held place in its stand, for the ways and openings named clear there.

"Openings at which a hand with its grip point at the held place now touches nothing there" looks at the place, not at the way: of 50 moves that followed it (run5, run6) 24 arrived and 22
were stopped on the way by the neighbours in the stand.  Asked of the body's own search (bodies.HandBody.way_in), the fingers put so in a stand-in; nothing moves.  That search is limited in time and may
answer otherwise the next time, so "none" is asked twice.  Facts; no judge, no motion."""
from __future__ import annotations

import os

ASKED = 6          # pairs of a turn and an opening put to that search at most


def on() -> bool:
    return os.environ.get("HOST2_STAND_WAY", "0") == "1"


def line(sess, rows) -> str:
    """rows: [(hand, words of the turn, rotation, {shape: grasp point}, {shape: [free openings, m]})] -> one sentence, or '' (a body that does not say)"""
    ask = getattr(sess.ad, "way_why", None)
    if ask is None:
        return ""
    todo = [(h, w, R, s, p[s], v) for h, w, R, p, o in rows for s, free in o.items() if free for v in dict.fromkeys((min(free), max(free)))]
    todo = sorted(todo, key=lambda r: r[3] != "pinch")[:ASKED]
    def way(h, p, R, s, v):
        """True: a way; False: none, asked twice; None: the place itself is no place for that hand (inside something, out of reach): nothing about the way"""
        for _i in (0, 1):
            y = ask(sess.bs, h, [float(c) for c in p], R, s, v)
            if y != "in_the_way":
                return True if y is None else None
        return False
    got = [r for r in ((h, w, s, v, way(h, p, R, s, v)) for h, w, R, s, p, v in todo) if r[4] is not None]
    if not got:
        return ""

    def of(k):
        d = {}
        for h, w, s, v, ok in got:
            if ok is k:
                d.setdefault((h, w, s), []).append(f"{1e3 * v:.0f}")
        return "; ".join(f"{h} hand, {w}, {s} open {' or '.join(v)} mm" for (h, w, s), v in d.items())
    yes, no = of(True), of(False)
    if not no:
        return f" From where the hands are now, in one move, a way to it was found for each one asked ({yes})."
    return f" From where the hands are now, in one move, a way to it was found for: {yes}; none for: {no}." if yes else f" From where the hands are now, in one move, no way to it was found ({no})."
