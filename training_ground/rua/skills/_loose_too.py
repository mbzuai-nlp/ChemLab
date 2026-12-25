"""HOST2_LOOSE_TOO=1 (default 0): the told place of a held thing is asked for the things that stand loose there too.

What was wrong (the NMR rack in lab 4's hood).  The place the text names for the hand is asked of move()'s own look (bodies.would), and that lets a hand meet at its goal what stands loose: a bottle may be pushed aside.  A tube rack stands
loose as well, but its decks do not give way: the text took the hand to a point at which a finger is 8 mm inside the rack's middle deck (hand on its side) or 20 to 60 mm inside its upper deck (palm down); the move stopped there with
14 to 20 N, the tube still over its seat.  run5, rounds 1 to 12: 11 of 44 first carries to that rack ended so, 2 of them done; run4, rounds 41 to 61: 15 of 46, 3 done.

Only at a place with a wall all round (a hole, a rack: _tenths.play): on a pad a neighbour is still pushed aside.  Here the told turn is looked at once more with the hand's own look (stands_clear, everything but the held thing counts).  Clear: as before.  Not clear: the same turn a few mm over the place, where the thing's foot is in the hole already
and its upper end is led by the rack; else the turns the text asks anyway, at the place itself; else as before (pushed aside, as move() does).  Facts; no judge, no motion."""
from __future__ import annotations

import os

ENV = "HOST2_LOOSE_TOO"
UP_M = (0.005, 0.008, 0.010, 0.015)                 # so far over the place the same turn is asked
TOUCH_M = 0.004                                   # .. and asked so much lower than told (_place_air.TOUCH_M: the look lets 4 mm of overlap pass)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def better(sess, d, h, goal_w, turn) -> dict | None:
    """{"turn", "off": (0, 0, m)} instead of `turn` at the place itself; None: that one is clear, or nothing better was found."""
    from . import _clear_turn as CT, _tenths as TE

    if getattr(sess.ad, "stands_clear", None) is None:
        return None
    if TE.play(sess, d, goal_w) is None:                              # open round it: what stands loose beside it gives way
        return None
    goal, ask = [float(c) for c in goal_w], lambda offs, turns: CT.beside(sess.inner, sess.bs, sess.ad, d["n"], h, goal, offs, turns)       # noqa: E731
    if clear(sess, d, h, goal, turn):
        return None
    for offs, turns in (([(0.0, 0.0, u - TOUCH_M) for u in UP_M], (turn,)), ([(0.0, 0.0, 0.0)], tuple(t for t in CT.TURNS_DEG + CT.FINE_DEG if t != turn))):
        a = ask(offs, turns)
        if a and a["free"]:
            up = float(a["off"][2])
            return {"turn": a["turn"], "off": (0.0, 0.0, round(up + TOUCH_M, 4) if offs[0][2] else 0.0)}
    return None


def clear(sess, d, h, goal, turn) -> bool:
    """Does that hand stand clear of everything but the held thing, turned by `turn` deg, the thing's foot at goal (env frame)?"""
    import numpy as np

    from rua.host2.room.carry import q2R

    from . import _clear_turn as CT, _reward as RW

    inner, bs, n = sess.inner, sess.bs, d["n"]
    o = np.asarray([float(c) for c in inner.env.scene.env_origins[int(getattr(inner, "env_index", 0))]], float)
    at = lambda p: np.asarray(bs.to_action(np.asarray(p, float) + o), float)      # noqa: E731
    p, q = inner.pose(n)
    up = q2R(q)[:, 2]
    foot = np.asarray([float(c) for c in p], float) - up * float(RW.base_offset(inner, n) or 0.0)
    a, b = at(foot), at(foot + 0.1 * up)
    ph, Rh = bs.hand_pose(h)
    x, R = CT.hand_goal(ph, Rh, a, b - a, at(goal), turn)
    return sess.ad.stands_clear(bs, h, x, R, (n, f"{n}_cap")) is not False


def told(sess, d, h, v, goal_w, turn, there_at, xyz_of):
    """-> (turn, None): hand_at goes on with that turn; (turn, sentence): the place a few mm over it."""
    try:
        b = better(sess, d, h, goal_w, turn)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] loose_too: not asked: {exc!r}"[:300], flush=True)
        return turn, None
    if b is None or not b["off"][2]:
        return (b["turn"] if b else turn), None
    from . import _fit_square as FQ

    s = FQ.say(sess, d, h, v, goal_w, b["turn"], b["off"][2], there_at, xyz_of)
    return b["turn"], s
