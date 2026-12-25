"""HOST2_FIT_SQUARE=1 (default 0): a thing that is not round, held over a place that is a hole which is not round either: how much room the hole leaves it as it is turned about the upright now, and turned to fit.

What was wrong (the photometer's cell, lab 4 and the sensitiser lab).  A 12 mm square cuvette goes into a 16 mm square hole.  The hand comes to the instrument turned 20 deg, so the cuvette hangs 20 deg askew of the hole: 0.3 mm
to a side are left of 2.  run5, rounds 1 to 12: 11 of 13 such cuvettes were let go 15 to 22 deg askew, 3 of them stood; by hand at 20 deg it stood on the rim and fell over, at 0 deg 3 of 3 stood.  The text measured the hole for a
round thing as wide as the cuvette's corners ("the wall stands 0 mm from it all round": not so at any turn) and named the hand's place "as it is turned now".
A person sees the edges stand askew.  Measured here, by level rays: the thing's outline (its own collider, in its own frame) and the hole's walls.  Facts only: the room now, the turn at which it is widest and the room then; the
hand's place that is told is asked at those turns first.  No judge, no motion, no thing and no instrument is named here."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_FIT_SQUARE"
HEIGHTS_MM, NEAR_MM = (5, 10, 15, 20, 30), 25.0        # over the place: where the walls are looked for, and how far they may be (as _facts.hole_line)
STEP = 2                                              # deg between two level rays
ROUND_MM, LEAST_MM, GAIN_MM = 0.5, 1.5, 1.0             # an outline rounder than this is round; said only where the room now is under LEAST_MM and a turn gives GAIN_MM more
UP_M = (0.005, 0.008, 0.010, 0.015, 0.020)              # so far over its place the hand is asked where at the place itself it is not clear
TOUCH_M = 0.004                                        # .. and asked so much lower than told (_place_air.TOUCH_M)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def table(own, wall) -> np.ndarray:
    """own: the thing's outline, wall: the hole's, both (radius (mm) at every STEP deg) about the axis they share.  -> for the thing turned by 0, STEP, .. deg the least distance (mm) of its outline from the wall, below 0: it is in it."""
    a = np.radians(np.arange(0, 360, STEP))
    w = np.stack([wall * np.cos(a), wall * np.sin(a)], 1)
    e = np.roll(w, -1, 0) - w
    n = np.stack([e[:, 1], -e[:, 0]], 1) / np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]          # outward (counter-clockwise outline)
    ee, out = np.maximum((e * e).sum(1), 1e-12), np.empty(360 // STEP)
    for i_t in range(360 // STEP):
        b = a + math.radians(i_t * STEP)
        p = np.stack([own * np.cos(b), own * np.sin(b)], 1)
        k = p[:, None, :] - w[None]
        s = np.clip((k * e[None]).sum(2) / ee[None], 0.0, 1.0)
        dist = np.linalg.norm(k - s[..., None] * e[None], axis=2)
        i = dist.argmin(1)
        r_wall = np.interp((np.degrees(b)) % 360.0, np.arange(0, 361, STEP), np.append(wall, wall[0]))
        out[i_t] = np.where(own <= r_wall, dist[np.arange(len(p)), i], -dist[np.arange(len(p)), i]).min()
    return out


def turns_of(tab, yaw) -> dict:
    """{"now": room (mm) as turned now, "best": the widest, "turns": [deg to turn on from now, the nearest first, each at one of the widest places]}"""
    at = lambda t: float(np.interp((yaw + t) % 360.0, np.arange(0, 361, STEP), np.append(tab, tab[0])))      # noqa: E731
    best = float(tab.max())
    rows = [t for t in range(-180, 180) if at(t) >= best - 0.15]
    runs, had = [], []
    for t in rows:                                                              # one turn of each window: its middle
        if had and t == had[-1] + 1:
            had.append(t)
        else:
            runs, had = runs + ([had] if had else []), [t]
    runs += [had] if had else []
    if len(runs) > 1 and runs[0][0] == -180 and runs[-1][-1] == 179:              # the window over the seam of the circle
        runs[0] = [t - 360 for t in runs.pop()] + runs[0]
    mid = [(r[0] + r[-1]) / 2.0 for r in runs]
    return {"now": at(0.0), "best": best, "turns": sorted({round((m + 180.0) % 360.0 - 180.0) for m in mid}, key=abs)}


def _own(sess, d):
    """The outline of the thing in its own frame (mm at every STEP deg), the narrowest thing that holds it all: the widest of three heights near its foot; None: round, or not seen."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    paths = [p for p in (CL._prim_path(sess.inner, m) for m in (d["n"], f"{d['n']}_cap")) if p]
    o, R, far = np.asarray(OB.env_origin(sess.inner), float), np.asarray(d["R"], float), float(CL.outer_radius(d["spec"])) + 0.010
    rows = []
    for f in (0.1, 0.25, 0.4):
        c, row = np.asarray(d["base"], float) + o + np.asarray(d["axis"], float) * f * float(d["h"]), []
        for k in range(0, 360, STEP):
            a = math.radians(k)
            u = R @ np.array([math.cos(a), math.sin(a), 0.0])
            hit = next((x for x in CL._rays(c + far * u, -u, far) if any(str(x[1] or x[2]).startswith(p) or str(x[2]).startswith(p) for p in paths)), None)
            row.append(np.nan if hit is None else 1e3 * (far - float(hit[0])))
        rows.append(row)
    a = np.array(rows, float)
    if np.isnan(a).all(0).any():
        return None
    r = np.nanmax(a, 0)
    return None if r.max() - r.min() < ROUND_MM else r


def _wall(sess, d, rest):
    """The hole's walls about the place rest (mm at every STEP deg), the nearest of the heights at which one stands all round; None: no such hole, or a round one."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    skip, o, rows = CL._skip(sess.inner, (d["n"], f"{d['n']}_cap")), np.asarray(OB.env_origin(sess.inner), float), []
    for mm in HEIGHTS_MM:
        if mm > 1e3 * float(d["h"]):
            break
        c, row = np.asarray(rest, float) + o + np.array([0.0, 0.0, 1e-3 * mm]), []
        for k in range(0, 360, STEP):
            a = math.radians(k)
            hit = CL.first_other(CL._rays(c, (math.cos(a), math.sin(a), 0.0), 1e-3 * NEAR_MM), skip)
            if hit is None:
                break
            row.append(1e3 * float(hit[0]))
        if len(row) == 360 // STEP:
            rows.append(row)
    if not rows:
        return None
    r = np.array(rows, float).min(0)
    return None if r.max() - r.min() < ROUND_MM else r


def look(sess, d, rest) -> dict | None:
    """turns_of() for the thing d (_facts.item) at the place rest (env frame); None: off, one of the two is round, or it fits well enough as it is turned."""
    if not on():
        return None
    try:
        kept = sess.ctx.setdefault("fit_square", {})
        key = (d["n"], *(round(float(c), 3) for c in rest))
        if key not in kept:
            own = _own(sess, d)
            wall = None if own is None else _wall(sess, d, rest)
            kept[key] = None if wall is None else table(own, wall)
        if kept[key] is None:
            return None
        from rua.host2 import hand_words as HW

        R, ax = np.asarray(d["R"], float), [float(c) for c in d["axis"]]
        x = HW.mul(HW.carry(ax, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]), [float(c) for c in R[:, 0]])                    # its own x once it stands upright
        r = turns_of(kept[key], math.degrees(math.atan2(float(x[1]), float(x[0]))))
        return r if r["now"] < LEAST_MM and r["best"] >= r["now"] + GAIN_MM and r["best"] > 0 else None
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] fit_square: not measured: {exc!r}"[:300], flush=True)
        return None


def _mm(x) -> str:
    return f"{x:.1f} mm of play to a side" if x >= 0.05 else "no room"


def words(cid, r, where="it") -> str:
    """The room now and at the nearest turn that gives the most."""
    t = r["turns"][0]
    return f"as {cid} is turned about the upright now it has {_mm(r['now'])} in {where}, turned on by {t} deg {_mm(r['best'])}"


def hole_words(sess, cid, rest) -> str | None:
    """Instead of "just above its floor the wall stands N mm from X's all round" (_facts.hole_line), which measures for a round thing."""
    from . import _facts as F

    if not on():
        return None
    r = look(sess, F.item(sess, cid), rest)
    return None if r is None else words(cid, r)


def told(sess, d, h, v, goal_w, there_at, xyz_of) -> str | None:
    """(hole_line says why, a few lines on.)  hand_at's sentence, the hand asked at the turns that fit: at the place, else at the lowest height over it; None: it fits as it is turned, or at none of these turns the hand stands clear with a way to it."""
    r = look(sess, d, goal_w)
    if r is None:
        return None
    from . import _clear_turn as CT

    goal = [float(c) for c in goal_w]
    a = CT.beside(sess.inner, sess.bs, sess.ad, d["n"], h, goal, [(0.0, 0.0, 0.0)] + [(0.0, 0.0, u - TOUCH_M) for u in UP_M], r["turns"])
    if not a or not a["free"]:
        return None
    return say(sess, d, h, v, goal_w, a["turn"], float(a["off"][2]) + TOUCH_M if a["off"][2] else 0.0, there_at, xyz_of)


def say(sess, d, h, v, goal_w, turn, up, there_at, xyz_of) -> str | None:
    """hand_at's sentence of the hand turned by turn deg, the thing's foot up (m) over its place; the [target] line is told the same."""
    from . import _facts as F, _fit_upright as FU

    pose = F.turned_pose(sess, d, h, v, turn, fine=FU.limit(sess, d, goal_w) is not None)
    if pose is None:
        return None
    off = [0.0, 0.0, up]
    spot = [float(p) + q for p, q in zip(there_at(sess, goal_w), off)]
    F._turn_told(sess, h, pose[0], off)
    y, p, q = pose[0]
    at = f"its base centre is {1e3 * up:.0f} mm above its place, at {xyz_of(spot)}," if up else "its base centre is there"
    return (f"It stands upright with the {h} hand at yaw_deg {y}, pitch_deg {p}, roll_deg {q}; turned so, {at} when that hand's xyz is {xyz_of([float(m) + s for m, s in zip(pose[1], spot)])}. "
            + ("With its base centre at its place itself that hand, turned so, does not get there. " if up else "")).rstrip()


def target_words(r, cid) -> str:
    """Behind the [target] line of the thing in the hand."""
    return f"; {words(cid, r, 'the hole that place is')}"
