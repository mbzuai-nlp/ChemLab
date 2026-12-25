"""Whether the holds that stand clear at a slide's grip now still stand clear where the asked value takes the grip (HOST2_FITS_GOAL=1, default 0).

Why: facts.fits_line asks the check where the grip is now.  A photometer's cover slides 165 mm toward the robot; the one hold named with the palm down is clear at the start, and 24 to 32 mm before the end its
thumb comes to the housing's front edge: 8 of 8 shuttings of run5 stopped there, the next pushes slid the cover back open (3 lost, half of the others 14 answers and more).  The same question to the same
check at the grip's place at the asked value, the hand closed to the grip; where
one does not reach it, the sides a push moves the part by are named too (facts.way_lines, shutfits.lines), as where no hold is clear at all."""
from __future__ import annotations

import os

import numpy as np

SPARE_M = 0.004            # how much wider than the grip the closed fingers stand
TRAVEL_M = 0.05            # a shorter way: the part itself, which stands where it is now, would be taken for something in the hand's way
DRIVE_COS = 0.86           # a side that looks against the way (within 30 deg)
LOW_M = 0.003              # so much of it out of the leaf (_low_grip.LOW_M)


def on() -> bool:
    return os.environ.get("HOST2_FITS_GOAL", "0") == "1"


def ends(sess, P, v, goal, seen, bar) -> list:
    """[(hold of seen, it stands clear at the asked value)] for the holds the body can say it of."""
    from rua.host2 import hand_words as HW

    o0, c = np.asarray(sess._o0(), float), np.asarray(P.leaf(v)[0], float)
    a, b = (np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float) for p in (c, P.move(c, goal - v)))
    out = []
    for h, f, m, xyz, q, shape, wide in seen:
        mm = tuple(sorted({round(1e3 * (bar + SPARE_M)), round(1e3 * 0.5 * (bar + SPARE_M + wide)), round(1e3 * wide)}))
        r = (sess.ad.openings(sess.bs, h, {shape: (list(np.asarray(xyz, float) + b - a), HW.rot(q))}, tried={shape: mm}) or {}).get(shape)
        if r is not None:                                 # (None: the arm does not get there; far.held_lines and the reach lines say that)
            out.append(((h, f, m, shape), any(abs(1e3 * float(w) - mm[0]) < 1.0 for w in r)))      # closed to the grip: held is how it gets there (the hood's sash, fingers up: clear there 100 mm open only; run5 stopped 36 mm short)
    return out


def lines(sess, P, v, goal, seen, bar) -> list:
    if not on() or not P.slide or not seen or bar is None or abs(goal - v) < TRAVEL_M:
        return []
    got = ends(sess, P, v, goal, seen, float(bar))
    if all(ok for _h, ok in got):
        return []                                         # (as now: nothing to add)
    say = {True: {}, False: {}}
    for (h, f, m, shape), ok in got:
        say[ok].setdefault((f, m, shape), []).append(h)
    words = lambda d: "; ".join(f"fingers {f}, palm {m}, shape {s} ({' or '.join(dict.fromkeys(hs))} hand)" for (f, m, s), hs in d.items())          # noqa: E731
    L = []
    if say[True]:
        L.append(f"Such a hold stands clear at the asked opening too: {words(say[True])}.")
    L.append(f"{'Not clear' if say[True] else 'Clear now, but not'} at the asked opening, where the hand would be inside a fixed thing: {words(say[False])}.")
    return L + own_side(sess, P, v, goal)


def own_side(sess, P, v, goal) -> list:
    """The side of its grip that takes a push toward the asked value, where far.push_lines leaves it out: a low ridge (the photometer's: 5 mm) has the leaf itself in front of that side, so
    swing.faces finds no room there; the end of a closed hand's finger stands beside it all the same (_low_grip.line says at what heights)."""
    from rua.skills import _facts as AF
    from rua.skills.door import swing as SW

    g = AF.part_geometry(sess, sess.step["instrument"], sess.step["gesture"]["joint"], unit=sess.step["gesture"].get("unit")).get("grip")
    B, sign = P.boxes(v), 1.0 if goal >= v else -1.0
    i = min(range(len(B)), key=lambda k: float(np.linalg.norm(np.asarray(B[k][0], float) - np.asarray(g["c"], float)))) if g else None       # (the piece the text calls its grip; stand_clear.grip_index takes the leaf here)
    if i is None or float(np.linalg.norm(np.asarray(B[i][0], float) - np.asarray(g["c"], float))) > LOW_M:
        return []
    c, R, h = (np.asarray(x, float) for x in B[i])
    if i == max(range(len(B)), key=lambda k: float(np.prod(B[k][2]))) or any(f["box"] == i and -float(f["n"] @ P.toward(f["c"], sign)) >= DRIVE_COS for f in SW.faces(P, v, sign, False)):
        return []
    for k, s in ((k, s) for k in range(3) for s in (1.0, -1.0)):
        n = s * R[:, k]
        if -float(n @ P.toward(c + n * h[k], sign)) < DRIVE_COS:
            continue
        u, w = sorted((j for j in range(3) if j != k), key=lambda j: -h[j])
        q = np.array([c + n * (h[k] + 0.001) + a * h[u] * R[:, u] + b * h[w] * R[:, w] for a in np.linspace(-0.9, 0.9, 7) for b in np.linspace(-0.95, 0.95, 20)])
        out = ~np.any([SW._in_box(q, b) for j, b in enumerate(B) if j != i], axis=0)
        high = 2.0 * float(h[w]) * float(out.mean())
        if high >= LOW_M:
            return [f"A push without a hold also moves it toward the asked value on the side of its grip that looks along {AF.way(sess, n)} ({2e3 * h[u]:.0f} mm wide, {1e3 * high:.0f} mm of it out of the leaf, "
                    f"the middle of that at {AF.at(sess, q[out].mean(axis=0))}), pushed along {AF.way(sess, -n)}."]
    return []
