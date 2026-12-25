"""for the last line: one full pose of a hand that stands clear at the part as it stands NOW: which hand, opening, grip point, how it is turned.

The [target] line of a door named such a pose only for a leaf that stands open and is opened further (far.now_words); at the handle of a shut one, at a leaf to be shut and at a part a hand can only
push at it named none.  Asked is the body's own look (HandBody.openings, stands_so, follows: the hand on the robot model, as it gets there from where the robot stands, against the room as it is);
nothing moves.  NOT asked: whether the arm has a way to the pose.  No words here: numbers for the line that says them."""
from __future__ import annotations

import math
import os

import numpy as np

STEP = 2.0                                    # looked for again only when the part (deg, or 5 mm of a slide) or the base (cm, deg) has moved more than this
PUSH_IN_M = (0.12, 0.05, 0.20)                # an open hand flat on the side to be pushed: its grip point so far in from the free edge
UP_M = (0.0, 0.25, -0.25)                     # ... and so far over or under the grip's own height (the bar stands out of the outer side there)
WORDS = (("up", (0.0, 0.0, 1.0)), ("forward", (1.0, 0.0, 0.0)), ("left", (0.0, 1.0, 0.0)), ("right", (0.0, -1.0, 0.0)), ("down", (0.0, 0.0, -1.0)))


def holding(d) -> str | None:
    """The hand that has the part between thumb and a finger already (d: facts.now_of's values): it needs no pose."""
    by = {}
    for h, n, _w, f in (d or {}).get("touch") or ():
        by.setdefault(h, set()).add("thumb" if str(n).startswith("thumb") else "finger")
    return next((h for h, s in by.items() if len(s) == 2), None)


def now(sess, d=None) -> dict | None:
    """{"pose": {"at": 'its grip' | 'its inner side' | 'its outer side' | 'a side of it' | 'a side of its grip', "hand", "shape", "open_mm" (None: all the way), "xyz" (the grip point, action frame),
    "fingers", "palm" (words or a direction), "to_deg" (how far the arm's joints go round with it; None: not asked)} or None, "looked": how many were looked at}; None: nothing to say
    (no part, a hand holds it, a body that does not answer).  Kept until the part or the base moves."""
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR

    m = DF.moving(sess)
    if m is None or holding(d):
        return None
    P, _unit, _name, v, goal = m
    here = FAR._part_and_base(sess, P, v) + _hands_at(sess)
    mem = getattr(sess, "reward_mem", None)
    was = (mem or {}).get("door_pose")
    if was is not None and len(was[0]) == len(here) and max(abs(a - b) for a, b in zip(was[0], here)) < STEP:
        return was[1]
    out = _look(sess, P, v, goal)
    if mem is not None:
        mem["door_pose"] = (here, out)
    return out


def _hands_at(sess) -> list:
    """Where both hands are (5 cm = STEP): a hand that let go stands in the other one's place until it is drawn back."""
    st = (sess.observe() or {}).get("state") or {}
    return [x for _k, h in sorted((st.get("hands") or {}).items()) for x in [4e1 * float(c) for c in h.get("xyz") or ()] + [9.0 * bool(h.get("holding") or h.get("gripped"))]]


def _look(sess, P, v, goal) -> dict | None:
    from rua.skills.door import far as FAR

    opens, upright = (goal - v) * P.opening(v) > 0.0, not P.slide and abs(float(P.axis[2])) > 0.9
    away = 0.0 if P.slide else math.degrees(abs(v - P.shut))
    n = 0
    if opens and not (upright and away >= FAR.FROM_DEG):
        pose, n = at_grip(sess, P, v, goal)
        if pose is None:
            pose, k = at_side(sess, P, v, goal)
            n += k
    elif opens:
        pose, n = on_leaf(sess, P, v, goal, "inner")
        if pose is None and away < 60.0:      # no room behind it yet: at the grip still
            pose, k = at_grip(sess, P, v, goal)
            n += k
    elif upright:
        pose, n = on_leaf(sess, P, v, goal, "outer")
    else:
        pose, n = at_side(sess, P, v, goal)
    return {"pose": pose, "looked": n} if n else None


def _hands(sess, y) -> list:
    """the hands that hold nothing (12-23: a door is shut with the bottle just taken out in the other hand), nearest side first"""
    st = ((sess.observe() or {}).get("state") or {}).get("hands") or {}
    return sorted((h for h in sess.ad.hands(sess.bs) if not ((st.get(h) or {}).get("holding") or (st.get(h) or {}).get("gripped"))), key=lambda h: (h == "left") != (y >= 0.0))


def _row(at, h, shape, open_m, p, f, m, to=None) -> dict:
    say = lambda a: a if isinstance(a, str) else [round(float(x) + 0.0, 2) for x in a]      # noqa: E731
    return {"at": at, "hand": h, "shape": shape, "open_mm": None if open_m is None else int(round(1e3 * float(open_m))), "xyz": [round(float(x), 3) for x in p], "fingers": say(f), "palm": say(m),
            "to_deg": None if to is None else int(round(float(to)))}


def at_grip(sess, P, v, goal) -> tuple:
    """(the hold of the grip that takes the part farthest, how many ways were looked at): facts.fits_line's holds, of them those at which the whole robot has room.  Where the part and the base have not
    moved since the start text, its own holds (far.held_lines); else only the ways that were clear at the start are asked again."""
    from rua.host2 import hand_words as HW
    from rua.host2.labtask.stand_clear import grip_index
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR
    from rua.skills.door import near as NR                                   # HOST2_FITS_NEAR: no room at the middle of the grip: the place in front of it that has the most

    B = P.boxes(v)
    i = grip_index(P)
    if i == max(range(len(B)), key=lambda k: float(np.prod(B[k][2]))):
        return None, 0                                                       # no grip of its own
    w = np.asarray(B[i][0], float)
    p = np.asarray(sess.ad.to_action(sess.bs, w + np.asarray(sess._o0(), float)), float)
    deg, was, n = math.degrees(goal - v), (getattr(sess, "reward_mem", None) or {}).get("door_holds"), len(DF.FITS) * len(sess.ad.hands(sess.bs))
    if was is not None and max(abs(a - b) for a, b in zip(was[0], FAR._part_and_base(sess, P, v))) < STEP:
        rows = was[1]
    else:
        first, seen, rows = [(r[1], r[2]) for r in was[1]] if was is not None else [], [], []
        poses = tuple(dict.fromkeys(first)) or DF.FITS
        DF.fits_at(sess, w, "its grip", poses, seen)
        if NR.on() and not seen:
            NR.lines(sess, B[i], DF.outward(P, v), seen, poses)              # the same place as in the text
        n = len(poses) * len(sess.ad.hands(sess.bs))
        turn = None if P.slide or not hasattr(sess.ad, "follows") else FAR.frame(sess, P)
        for h, f, m, xyz, q, shape, wide in seen:
            if any(r[:3] == (h, f, m) for r in rows):
                continue
            to = 0.0 if turn is None else sess.ad.follows(sess.bs, h, xyz, HW.rot(q), turn[0], turn[1], deg, **_asked(shape, (sess.reward_mem or {}).get("door_bar") or wide))
            if to is not None:
                rows.append((h, f, m, shape, wide, float(to), not hasattr(sess.ad, "stands_so") or bool(sess.ad.stands_so(sess.bs, h, xyz, HW.rot(q), shape, wide)["room"]), FAR.hold_at(sess, h, xyz, q, shape)))
    near = _hands(sess, float(p[1]))
    best = max((r for r in rows if r[6] and r[0] in near), key=lambda r: (round(r[5]), -near.index(r[0])), default=None)
    if best is None:
        return None, n
    at = np.asarray(best[7], float) if NR.on() and len(best) > 7 and float(np.linalg.norm(np.asarray(best[7], float) - p)) > 2e-3 else p      # in front of the middle: that place
    return _row("its grip", best[0], best[3], best[4], at, best[1], best[2], None if P.slide else abs(math.degrees(v - P.shut)) + best[5]), n


def _asked(shape, open_m) -> dict:
    """ With HOST2_TURN_LED the turn's own plan is asked, which counts the hand against the robot itself: with the fingers as they are then."""
    return {"fingers": (shape, open_m)} if os.environ.get("HOST2_TURN_LED", "0") == "1" else {}


def on_leaf(sess, P, v, goal, side) -> tuple:
    """(an open hand flat on that side of a leaf with an upright hinge, its fingers toward the hinge: of the places tried the one that goes round farthest; how many were looked at).
    The place is grip point GAP_M off the side, as far.flat's."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import facts as DF
    from rua.skills.door import far as FAR

    C, pts = AF.closing(sess), AF.shape_points(sess)
    if C is None or not pts or "open" not in pts or not hasattr(sess.ad, "follows"):
        return None, 0
    q0, o0 = sess.reward_mem.get("now_part") or {}, np.asarray(sess._o0(), float)
    z = float(np.asarray(q0["at"](v), float)[2]) if q0.get("at") and (q0.get("grip") or q0.get("edge")) else float(P.leaf(v)[0][2])
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    c, _R, half = P.leaf(v)
    sg = 1.0 if side == "inner" else -1.0
    n = sg * (A(c + DF.outward(P, v)) - A(c))                       # the way the push goes: out of the other side
    hinge, k = FAR.frame(sess, P)
    deg, best, looked = math.degrees(goal - v), None, 0
    for up in (UP_M if side == "outer" else UP_M[:1]):
        e = A(DF.free_edge(P, v, z + up))
        r = e - hinge
        along = r - k * float(r @ k)
        along = along - n * float(along @ n)
        along = along / float(np.linalg.norm(along))
        for h in _hands(sess, e[1]):
            for s in PUSH_IN_M:
                p = e - along * s - n * (float(np.min(half)) + FAR.gap(sess))
                q = HW.orientation({"fingers": [float(x) for x in -along], "palm": [float(x) for x in n]}, [0.0, 0.0, 0.0, 1.0])
                x = HW.shift([float(t) for t in p], q, C.of_hand(pts["open"], h), -1.0)
                looked += 1
                if not sess.ad.stands_so(sess.bs, h, x, HW.rot(q))["room"]:
                    continue
                to = sess.ad.follows(sess.bs, h, x, HW.rot(q), hinge, k, deg, **_asked("open", None))
                if to is None or (best is not None and to <= best[0] + 1.0):
                    continue
                best = (to, _row(f"its {side} side", h, "open", None, p, -along, n, abs(math.degrees(v - P.shut)) + (to if side == "inner" else -to)))
                if to >= abs(deg) - math.degrees(0.055):
                    return best[1], looked
        if best is not None:                                        # a height that has a place: the others are not asked
            break
    return (best[1] if best else None), looked


def at_side(sess, P, v, goal) -> tuple:
    """(an open hand flat before the side a push on which takes the part toward the asked value: far.push_lines' sides; how many were looked at)."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import far as FAR

    C, pts = AF.closing(sess), AF.shape_points(sess)
    if C is None or not pts or "open" not in pts or not hasattr(sess.ad, "stands_so"):
        return None, 0
    o0, looked = np.asarray(sess._o0(), float), 0
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    from rua.skills.door import push_room as PR
    for f, own in FAR.push_sides(sess, P, v, goal)[:2]:
        r = PR.hand(sess, f)                                         # HOST2_PUSH_ROOM: a side named instead of the part's own bore: closed to tip, where that hand has room
        if r:
            return _row("a side of it", r["hand"], "tip", PR.CLOSED_M, r["xyz"], r["fingers"], r["palm"]), looked + r["looked"]
        c = A(f["c"])
        n = A(np.asarray(f["c"], float) + np.asarray(f["n"], float)) - c
        p = c + n * FAR.gap(sess)
        for h in _hands(sess, c[1]):
            for _w, a in WORDS:
                t = np.asarray(a, float) - n * float(np.asarray(a, float) @ n)
                if float(np.linalg.norm(t)) < 0.7:
                    continue
                t = t / float(np.linalg.norm(t))
                q = HW.orientation({"fingers": [float(x) for x in t], "palm": [float(x) for x in -n]}, [0.0, 0.0, 0.0, 1.0])
                looked += 1
                if sess.ad.stands_so(sess.bs, h, HW.shift([float(x) for x in p], q, C.of_hand(pts["open"], h), -1.0), HW.rot(q))["room"]:
                    return _row("a side of its grip" if own else "a side of it", h, "open", None, p, t, -n), looked
    return None, looked
