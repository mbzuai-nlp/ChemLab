"""HOST2_PUSH_ROOM=1, default 0: the sides of a part that a push moves, named by the room a hand has there.

far.push_sides took the two sides that drive the part most directly.  At the Parr's vessel both are the wall of its own bore, 25 mm across: no hand gets in.  The top of its heater, whose front edge stands
free (nothing over it for 400 mm), was third and never named.  Opened by the model 5 of 27 times by 21:50 of 12-23 (run3 1 of 11, run4 4 of 16); by hand, pushed down on that edge along its slide, 0 to 200 mm in one reply.
Only parts with such a bore change: where every side has room, and where none has, the line is as before.  The room in front of the side is measured in the scene (a ray from it to the next thing that is
not the part), and where it moves is said for a slanting push.  22:47: with it which hand has room there (hand): of 12 first replies of the policy to the
line 10 went to the place named, 4 of them were played by hand and opened it 0 of 4: the open hand's fingers reach 93 mm ahead and met the rim.  Closed to tip from the place where it has room: 200 mm in one push; open from
where an open one has room: 0 mm, it passes by."""
from __future__ import annotations

import os

import numpy as np

BORE_M = 0.06            # a side with another piece of the part itself nearer than this in front of it: the inside of a hole or a slot
LOOK_M = 0.4
SLANT = 0.75             # a push that drives the part with less than this share of it: where the part goes is said


def on() -> bool:
    return os.environ.get("HOST2_PUSH_ROOM", "0") == "1"


def order(rows, me) -> list:
    """push_sides' rows (N, -share, m from the robot, N, face) without the ones in a bore, where others are left; then the sides that look away from the robot after the others, weak ones last."""
    wide = [r for r in rows if r[4]["room"] >= BORE_M]
    if not on() or len(wide) in (0, len(rows)):
        return rows

    def cls(r):
        d = (np.asarray(r[4]["c"], float) - me)[:2]
        return 2 if -r[1] < 0.5 else int(float(np.asarray(r[4]["n"], float)[:2] @ d) > 0.5 * float(np.linalg.norm(d)))
    return [(r[0] + 1e3 * cls(r), *r[1:]) for r in wide]


def ahead(sess, f) -> float | None:
    """Free way (m) straight out from the middle of the face to the next thing that is not the part itself, up to LOOK_M; None: the scene cannot be asked."""
    try:
        from rua.isaac import clearance as CL

        o = np.asarray(sess._o0(), float)
        c, n = np.asarray(f["c"], float) + o, np.asarray(f["n"], float)
        own = CL._rays(c + 0.004 * n, -n, 0.02)
        hits = [h[0] for h in CL._rays(c + 0.002 * n, n, LOOK_M) if not own or h[1] != own[0][1]]
        return min(hits, default=float("inf"))
    except Exception:  # noqa: BLE001 - no scene to ask (offline): the room as worked out from the part's own pieces
        return None


def pick(sess, same) -> dict:
    """Of the pieces that count as one side the one nearest to the robot with room in front of it, with that room."""
    rows = sorted(same, key=lambda r: r[2])
    for r in rows[:12]:
        a = ahead(sess, r[4])
        if a is None:
            break
        if a >= BORE_M:
            return dict(r[4], room=a, instead=True)
    return dict(rows[0][4], instead=True)


def goes(sess, P, f, sign) -> str:
    """', under which it moves along [..]' for a side named instead of a bore whose push does not go the way the part goes."""
    from rua.skills import _facts as AF

    t = P.toward(f["c"], sign)
    if not f.get("instead") or t is None or -float(np.asarray(f["n"], float) @ t) >= SLANT:
        return ""
    return f", under which it moves along {AF.way(sess, t)}"


BACK_M = (0.0, 0.01, 0.02)        # the grip point this far behind the face's middle, against the fingers: closed to tip they reach 22 mm ahead of it
OVER_M = 0.012                    # and off the face
CLOSED_M = 0.010                  # what shape tip has left between its fingers when it is closed
LOOKS = 12                        # 0.3 s each
WAYS = (("forward", (1.0, 0.0, 0.0)), ("left", (0.0, 1.0, 0.0)), ("right", (0.0, -1.0, 0.0)), ("up", (0.0, 0.0, 1.0)), ("down", (0.0, 0.0, -1.0)))


def hand(sess, f) -> dict | None:
    """_hand's answer, kept while the face stands where it stood and the same hands are free (a place is asked 0.3 s, up to LOOKS of them, and a [target] line comes with every reply)."""
    from rua.skills.door import pose as DP

    if not on() or not f.get("instead") or not hasattr(sess.ad, "stands_so"):
        return None
    c = np.asarray(sess.ad.to_action(sess.bs, np.asarray(f["c"], float) + np.asarray(sess._o0(), float)), float)
    key, mem = (tuple(round(float(x), 2) for x in c), tuple(sorted(DP._hands(sess, 0.0)))), getattr(sess, "reward_mem", None)
    was = (mem or {}).get("push_hand") or {}
    if key not in was:
        was = {**was, key: _hand(sess, f)}
        if mem is not None:
            mem["push_hand"] = was
        return was[key]
    return was[key] and {**was[key], "looked": 0}


def _hand(sess, f) -> dict | None:
    """The first hand that has room with its fingertips over the face when it is closed to tip, the palm toward the face: {"hand", "xyz" (its grip point), "fingers", "palm" (action frame), "open": whether an open hand has room
    there too, "looked"}.  The whole robot is asked (the body's stands_so: its goal only, no way to it).  None: not a side named here, a body that does not answer, or none of LOOKS had room."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF
    from rua.skills.door import pose as DP

    C, pts, o0 = AF.closing(sess), AF.shape_points(sess), np.asarray(sess._o0(), float)
    if C is None or not pts or "tip" not in pts or "open" not in pts:
        return None
    A = lambda p: np.asarray(sess.ad.to_action(sess.bs, np.asarray(p, float) + o0), float)      # noqa: E731
    c = A(f["c"])
    n = A(np.asarray(f["c"], float) + np.asarray(f["n"], float)) - c
    looked = 0
    for h in DP._hands(sess, float(c[1])):
        for _w, a in WAYS:
            t = np.asarray(a, float) - n * float(np.asarray(a, float) @ n)
            if float(np.linalg.norm(t)) < 0.7:
                continue
            t = t / float(np.linalg.norm(t))
            q = HW.orientation({"fingers": [float(x) for x in t], "palm": [float(x) for x in -n]}, [0.0, 0.0, 0.0, 1.0])
            for back in BACK_M:
                if looked >= LOOKS:
                    return None
                p = c + n * OVER_M - t * back
                room = lambda s, w, p=p, q=q, h=h: bool(sess.ad.stands_so(sess.bs, h, HW.shift([float(x) for x in p], q, C.of_hand(pts[s], h), -1.0), HW.rot(q), s, w)["room"])      # noqa: E731
                looked += 1
                if room("tip", CLOSED_M):
                    return {"hand": h, "xyz": [round(float(x), 3) for x in p], "fingers": [float(x) for x in t], "palm": [float(x) for x in -n], "open": room("open", None), "looked": looked + 1}
    return None


def word(a) -> str:
    """'forward' .. 'down' for a direction within 3 deg of it, else the vector; both are words move() takes."""
    a = np.asarray(a, float)
    w = {**dict(WAYS), "back": (-1.0, 0.0, 0.0)}
    k = max(w, key=lambda x: float(a @ np.asarray(w[x])))
    return k if float(a @ np.asarray(w[k])) > 0.9986 else str([round(float(x) + 0.0, 2) for x in a])


def said(sess, sides) -> str:
    """The sentence behind the sides: with which hand there is room at them ('' : none asked or none has any)."""
    out = []
    for i, f in enumerate(sides):
        r = hand(sess, f)
        if r:
            out.append(f"the {('first', 'second')[min(i, 1)]} place: the {r['hand']} hand closed to tip, fingers {word(r['fingers'])}, palm {word(r['palm'])}, its grip point at {r['xyz']}"
                       + ("" if r["open"] else "; an open hand has no room there"))
    return " A hand has room with its fingertips over " + "; over ".join(out) + "." if out else ""
