"""HOST2_WAYS_LOOKED=1 (default 0; the simulator): of the other shapes and other turns that a refused move names ("there the hand stands clear with shape pinch, ..", "turned
otherwise, its grip point there, ..") it is also asked whether move() finds a way to them from where the hand stands now; where none is found that is said behind the one named.
Followed to the letter 105 of 178 such moves arrived (run5 rounds 15 to 21, run6 rounds 1 to 8): 29 of the others stopped "in the way", 17 inside something, 27 at a contact.  A contact is not seen
beforehand by this look either.  The search is limited in time and may answer differently twice (bodies.stands_so): "no way" is only said after two of two."""
from __future__ import annotations

import os
import time

NOTE = " (from where the hand stands now no way to it was found)"
MOST_S = 4.0                 # so long at most a refusal; what was not asked by then stands as before
WAYS, SHAPES = 3, 2          # so many turns, so many shapes of each


def on() -> bool:
    return os.environ.get("HOST2_WAYS_LOOKED", "0") == "1"


def _none(sess, hand, at, shape, opens) -> bool:
    ask = getattr(sess.ad, "way_in", None)
    if ask is None:
        return False
    v = sorted(float(x) for x in opens)
    return not any(ask(sess.bs, hand, [float(c) for c in at[0]], at[1], shape, v[len(v) // 2]) for _i in (0, 1))


def keep(sess, way, at, r, ss) -> None:
    """While the turns are gone through: what the words will name, by the words' own turn."""
    if on():
        sess.__dict__.setdefault("_ways_at", {})[way] = [(s, at[s], r[s]) for s in ss if r.get(s)]


def mark(sess, hand, out, at, r) -> dict:
    """out: the answer of _opens_here, its words marked in place."""
    ways, t0, told = sess.__dict__.pop("_ways_at", {}), time.perf_counter(), []
    if not on() or not out:
        return out
    here = [s for s, v in (r or {}).items() if v]
    rows = [(out["clear_words"], i, at[s], s, r[s]) for i, s in enumerate(here[:SHAPES]) if s in at] if len(out.get("clear_words") or []) == len(here) else []
    for way, fit in (out.get("clear_ways") or [])[:WAYS]:
        k = ways.get(way) or []
        rows += [(fit, i, a, s, v) for i, (s, a, v) in enumerate(k[:SHAPES])] if len(k) == len(fit) else []
    for words, i, a, s, v in rows:
        if time.perf_counter() - t0 > MOST_S:
            break
        t1 = time.perf_counter()
        if _none(sess, hand, a, s, v):
            words[i] += NOTE
        told.append((s, words[i].endswith(NOTE), round(time.perf_counter() - t1, 2)))
    sess._ways_looked = told
    return out
