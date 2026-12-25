"""Where the opening of a pour's receiver is (HOST2_POUR_TRUE_MOUTH=1, default 0).  The count of what goes in (pour_check.evaluate) takes the opening straight above the receiver's own place, rim height up, as if
it stood upright.  A 50 mL tube loose in its holder leans 5 deg: its mouth is 10 mm from there, its opening 13.5 mm in radius; run5, k 323: a waste bottle leaning 8 deg took 8.8 mL from a lip 24 mm beside its real mouth
(17 mm in radius); one that lies on its side is counted open above its foot.  Here the count gets the receiver's place moved so that the opening it reads is the one that is there; a leaning opening is narrower for what falls
straight down, by the cosine of its lean, and one that lies takes nothing.  Upright: the very same numbers."""
from __future__ import annotations

import math
import os

LIES = 0.1                             # the cosine of its lean from which on a receiver lies (84 deg): nothing falls into it
FAR_M = 10.0                           # what misses the leaning opening: the opening is put this far up for that sample, as a closed one is (closed.py)


def on() -> bool:
    return os.environ.get("HOST2_POUR_TRUE_MOUTH", "0") == "1"


def centre(p, q, rim_m) -> tuple:
    """((x, y, z), up): the place from which 'rim_m straight up' is the middle of the mouth where it is now; up: the receiver's own upright.  rim_m: the rim's height over the receiver's place (its base offset taken off)."""
    from matterix_tasks.chemlab_embodied import pour_check as PC

    up = [float(c) for c in PC.qapply(q, (0.0, 0.0, 1.0))]
    return [float(p[0]) + rim_m * up[0], float(p[1]) + rim_m * up[1], float(p[2]) + rim_m * (up[2] - 1.0)], up


def takes(c, up, r_m, lip) -> bool:
    """Does what falls straight down from lip meet the opening (radius r_m, middle c, square to up)?"""
    if up[2] <= LIES:
        return False
    x, y, n = float(lip[0]) - c[0], float(lip[1]) - c[1], math.hypot(up[0], up[1])
    if n < 1e-6:
        return math.hypot(x, y) <= r_m
    along, across = (x * up[0] + y * up[1]) / n, (x * up[1] - y * up[0]) / n
    return math.hypot(along / up[2], across) <= r_m


def place(watch, p, q, pt, qt) -> list:
    """The receiver's place as one sample of the pour's track takes it: pt as it is while the switch is off or the receiver has no known opening."""
    if not on():
        return pt
    from matterix_tasks.chemlab_embodied import pour_check as PC
    from rua.skills import _reward as RW

    a = watch.inner.scene.assets
    op, pr = PC.opening(a[watch.tgt]), PC.profile(a[watch.src])
    if op is None or pr is None:
        return pt
    c, up = centre(pt, qt, float(op[0]) - RW.base_offset(watch.inner, watch.tgt))
    lip = PC.lip_point(pr, p, q, RW.base_offset(watch.inner, watch.src))[0]
    beside = math.dist([float(v) for v in lip[:2]], c[:2]) <= float(op[1]) and not takes(c, up, float(op[1]), lip)
    return [c[0], c[1], c[2] + (FAR_M if beside else 0.0)]
