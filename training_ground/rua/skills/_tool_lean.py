"""(reading PLGA k 26 cold): HOST2_TOOL_LEAN=1 (default 0): a loaded spatula over a vessel under something (a balance's roof): the lean at which tool and hand have room there.

The [target] line of a loaded scrape says that upright the hand would be so far inside the balance, or that the place is out of reach, "at no turn about the upright (30, 60, 90 deg to either side) does it stand clear
there", and nothing of what does.  By hand k 26 was done leaning (47 to 51 deg, the handle's end to the robot's right, wheels at u_m 0.6: 4 of 4 loads in the vial); at 33 deg the tool met the balance's rail.  In run6
that step is 0 of 5.  The same lack at a pour is said by HOST2_POUR_LEANED.
Asked in the robot's own model (rua/bodies/<body>/startway.py: arm, trunk and tool against the room as it is now): as the tool leans now, then LEANS to the four sides, the hand turned with it, coming level from the side its
handle leans to, over the rim, down into the place; the wheels where they are, then along the station's line.  A fact of room and reach: nothing moves, no judge knows of it."""
from __future__ import annotations

import importlib
import math
import os
import time

import numpy as np

ENV = "HOST2_TOOL_LEAN"
LEANS, SIDES = (20, 35, 50, 60), {"left": (0.0, 1.0), "right": (0.0, -1.0), "back": (-1.0, 0.0), "front": (1.0, 0.0)}
FROM_M, OVER_M, IN_M = 0.12, 0.001, 0.003      # comes in over the rim from so far; so deep the tool's balls (coarser than the tool) may be in a thing: over the rim, down into the vessel (as _from_u)
LEANS_NOW, ASK_S, AGAIN = 10.0, 4.0, 4         # it leans now: from so many deg; seconds; turns after which a "none" is asked again


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def onto(a, b):
    """The least rotation that brings the direction a onto b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c) if c > -0.999 else np.diag([1.0, -1.0, -1.0])


def leaned(axis, deg, side):
    """The rotation (action frame) that brings the tool from how it stands now (axis: from its end to its handle) to leaning deg with its handle's end to that side."""
    s, c = math.sin(math.radians(deg)), math.cos(math.radians(deg))
    return onto(axis, (SIDES[side][0] * s, SIDES[side][1] * s, c))


def coming(p, over, axis):
    """[(place of the tool's end, so deep it may be in a thing)]: level from the side the handle leans to, over the rim, down into the place."""
    h = np.array([axis[0], axis[1], 0.0])
    n = float(np.linalg.norm(h))
    side = np.asarray(over, float) + (FROM_M * h / n if n > 1e-6 else 0.0)
    return [(side, OVER_M), (np.asarray(over, float), OVER_M), (np.asarray(p, float), IN_M)]


def ask(sess, tu, side, tip, axis, p, over, cid, now_only=False, until=None) -> dict | None:
    """{"lean", "side" (None: as it leans now), "R": the hand's turn (action frame), "u": [lo, hi], "at": u now}; None: nowhere looked at in the time.  tip: the tool's end now, axis: from there to its handle, p, over:
    where that end goes, in the place and over the rim (action frame)."""
    from rua.skills import _from_u as FR

    bs, prim = sess.bs, (lambda v: v if isinstance(v, str) else v[1])
    BW = importlib.import_module(type(bs).__module__.rsplit(".", 1)[0] + ".startway")
    until = until or time.perf_counter() + ASK_S
    RA, oA, M = np.asarray(bs.RA, float), np.asarray(bs.oA, float), np.asarray(bs.M[side], float)
    ph, Rp = (np.asarray(x, float) for x in bs.hand_pose(side))
    took, rel = (RA @ Rp @ M.T, RA @ ph + oA), ph - np.asarray(tip, float)
    tool = [prim(bs.objects[tu.name])]
    leave = [prim(bs.objects[n]) for n in (sess.inner.scene.containers.get(cid),) if n in bs.objects]
    b = np.asarray(axis, float) / np.linalg.norm(axis)
    deg = math.degrees(math.acos(max(-1.0, min(1.0, float(b[2])))))
    todo = [(None, round(deg), np.eye(3))] if deg >= LEANS_NOW else []
    todo += [] if now_only else [(s, L, leaned(axis, L, s)) for L in LEANS for s in SIDES]
    if not todo:
        return None
    turns = [(RA @ D @ Rp @ M.T, [(RA @ (q + D @ rel) + oA, deep) for q, deep in coming(p, over, D @ b)]) for _s, _L, D in todo]
    u0, at = FR.roots(bs)
    a = min(at)
    slope = (at[max(at)][1] - at[a][1]) / (max(at) - a) if max(at) > a else np.zeros(3)

    def look(u, which):
        W = BW.Way(bs, side, tool, root=(f"u {u:g}", at[a][0], at[a][1] + (u - a) * slope), took=took, leave=leave)
        return [not why for why, _i in W.walk([turns[i] for i in which])]
    got = [i for i, ok in enumerate(look(u0, range(len(turns)))) if ok]
    if got:
        s, L, D = todo[got[0]]
        return {"lean": L, "side": s, "R": D @ Rp, "u": [round(u0, 3)] * 2, "at": round(u0, 3)}
    if now_only:
        return None
    out = float(((at[a][0].T @ (RA @ np.asarray(over, float) + oA - at[a][1]))[1]))      # the vessel, to the left of the robot with the wheels at a
    left = lambda u: out - (u - a) * float((at[a][0].T @ slope)[1])      # noqa: E731
    best = FR.SIDE_BEST_M if side == "left" else -FR.SIDE_BEST_M
    us, found = sorted((u for u in at if abs(left(u)) <= FR.SIDE_M), key=lambda u: abs(left(u) - best)), None
    for u in us:
        if time.perf_counter() >= until:
            return None
        w = [i for i, ok in enumerate(look(u, range(len(turns)))) if ok]
        if w:
            found = (u, w[0])
            break
    if not found:
        return None
    run, i = [found[0]], found[1]
    for step in (FR.STEP_M, -FR.STEP_M):
        u = round(found[0] + step, 3)
        while u in at and time.perf_counter() < until and look(u, [i])[0]:
            run.append(u)
            u = round(u + step, 3)
    lo, hi = min(run), max(run)
    if hi - lo > 1.5 * FR.STEP_M:                          # its two ends left out: the move's own joints are not the ones found here (_tool_hold.wheels)
        lo, hi = round(lo + FR.STEP_M, 3), round(hi - FR.STEP_M, 3)
    s, L, D = todo[i]
    return {"lean": L, "side": s, "R": D @ Rp, "u": [lo + 0.0, hi + 0.0], "at": round(u0, 3)}


def add(sess, tu, side, d, n, work, up) -> None:
    """The [target] line of a loaded scrape: n (the release place) gets "leaned" where the hand has no room there or does not get there as told.  work: the tool's end, up: from there to its handle (env frame)."""
    r = n.get("room") or {}
    if not on() or getattr(tu, "verb", None) != "scrape" or n.get("what") != "release" or n.get("far") or not n.get("mouth") or not n.get("way") or not r.get("why") or r["why"].get("why") == "in_the_way" or r.get("clear"):
        return
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    try:
        tip = np.asarray(F.at(sess, [float(c) for c in work]), float)
        axis = np.asarray(F.at(sess, [float(w) + float(v) for w, v in zip(work, up)]), float) - tip
        p, over = tip + np.asarray(n["way"], float), tip + np.asarray(n["mouth"]["over"], float)
        ph, R = (np.asarray(x, float) for x in sess.bs.hand_pose(side))
        g, t0 = np.asarray(F.model_xyz(sess, side), float), time.perf_counter()
        b = axis / np.linalg.norm(axis)
        hold = tuple(np.round(np.concatenate([R.T @ b, 20.0 * (R.T @ (ph - tip))]), 1) + 0.0)
        key = (tu.name, side, n.get("in"), d["done"], hold, sess.bs.station, *(round(float(c), 1) for c in sess.bs.root_p[:2]))
        k, mem = ask(sess, tu, side, tip, axis, p, over, n["in"], now_only=True), sess.reward_mem
        if k is None:
            was = mem.get(ENV)
            if was is None or was[0] != key or was[1] is None and was[2] >= AGAIN:
                was = [key, ask(sess, tu, side, tip, axis, p, over, n["in"]), 0]
            was[2] += 1
            mem[ENV], k = was, was[1]
        if k is None:
            return
        D = np.asarray(k["R"], float) @ R.T
        q = ((sess.ad.observe(sess.bs).get("hands") or {}).get(side) or {}).get("quat_xyzw")
        n["leaned"] = {"lean": k["lean"], "side": k["side"], "u": k["u"], "now": round(float(k["at"]), 2) + 0.0, "here": k["u"][0] - 0.02 <= k["at"] <= k["u"][1] + 0.02, "station": sess.bs.station, "hand": side,
                       "over_at": [round(float(c), 3) + 0.0 for c in over + D @ (g - tip)], "in_at": [round(float(c), 3) + 0.0 for c in p + D @ (g - tip)],
                       "ypr": [round(float(c)) for c in HW.angles(HW.quat((D @ np.asarray(HW.rot(q), float)).tolist()))], "s": round(time.perf_counter() - t0, 2)}
    except Exception as exc:  # noqa: BLE001 - a fact for a line, never the end of a turn
        n["lean_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"


def words(k) -> str:
    """Pure."""
    if not k:
        return ""
    to = {"left": "to the left", "right": "to the right", "back": "toward the robot", "front": "away from the robot"}
    how = f"leaning {k['lean']} deg as now" if k["side"] is None else f"leaned {k['lean']} deg with its handle's end {to[k['side']]}"
    s = f"; {how}, ypr {k['ypr']}, tool and hand have room there, coming level over the rim from the side of its handle's end, then down"
    if k["here"]:
        return s + f": over the opening with the {k['hand']} hand at {k['over_at']}, in the release place with it at {k['in_at']}"
    lo, hi = k["u"]
    return s + f", with the wheels at u_m {lo:g}{'' if hi == lo else f' to {hi:g}'} of {k['station']} (now {k['now']:g})"
