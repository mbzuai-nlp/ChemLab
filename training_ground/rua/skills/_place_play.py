"""HOST2_PLACE_PLAY=1 (default 0): where a held thing's hand is clear at no turn with the thing exactly at its place, the start's text also looks inside the play the place allows, for places that
allow less than 30 mm.

Why.  _facts.hand_at asks beside the point only from 30 mm of play on (a pad, half of it, eight ways).  The balance's pan allows 22: the text said of the waste jar "From here it does not stand clear at that exact
point turned about the upright by any other angle" and named no place, 28 tries of run4, 1 done.  By hand (the hold as it was handed over) it went in at once 21 mm beside the point, turned 30 deg.
Here the hand is looked at alone at all spots and turns in one go (the body's play_room.py), the most room first, and the best are put to move()'s own check; what comes back is what _clear_turn.beside gives, and
the sentence is the one it always was, with the true distance.  A fact, no advice; the judge, the hold and the place are as before."""
from __future__ import annotations

import importlib
import math
import os

import numpy as np

LEAST_M, FROM_M = 0.008, 0.03                  # less play than this: a seat; from FROM_M on the old look is asked
UP_M = 0.004                                  # the thing's foot so far over the place: at its very height the way in runs a mm under the pan's edge and met it, 2 of 2 by hand
PARTS = (0.4, 0.6, 0.8)                        # of the play: so far beside the point (a hand arrives 1 to 3 mm off)
ASKED_TURNS = 9                                # .. with HOST2_PLAY_TURNS=1: so many turns, one spot each
ROOM_M, ASKED = 0.0, 4                         # the hand alone must be clear; so many are put to move()'s check at most


def on() -> bool:
    return os.environ.get("HOST2_PLACE_PLAY", "0") == "1"


def turns_on() -> bool:
    """HOST2_PLAY_TURNS=1 (default 0; with HOST2_PLACE_PLAY=1): each turn of the hand is asked once, at its own best spot, before any is asked again.  Before, the four asked were four spots
    of one turn: a crucible held with the fingers 45 deg down has as much air over the balance's pan at turn 0, where no arm gets, as at 30 and 45, where it does."""
    return on() and os.environ.get("HOST2_PLAY_TURNS", "0") == "1"


def order(best) -> list:
    """What is put to move()'s check, in this order.  best: [(air, turn, spot, ..)]"""
    rows, had, out = sorted(best, key=lambda k: (-round(k[0], 3), abs(k[1]))), set(), []
    if not turns_on():
        for r in rows:
            if (r[1], r[2]) not in had and len(had) < ASKED:
                had |= {(r[1], r[2])}
                out.append(r)
        return out
    for r in rows:
        if r[1] not in had:
            had |= {r[1]}
            out.append(r)
    return out[:ASKED_TURNS]


def furnace_on() -> bool:
    """HOST2_PLAY_FURNACE=1 (default 0; with HOST2_PLACE_PLAY=1): the look inside the play also at a furnace's slot.  Its play was put to 0 when the slot was judged to 8 mm; it is 25 now
    (HOST2_FURNACE_PLACE_MM).  hearth_3, run5: 13 of 23 starts name no hand pose, 0 of 13 done; with one named 9 of 10. The look finds one 20 mm to the left with 8 mm of air: by hand done with one move."""
    return on() and os.environ.get("HOST2_PLAY_FURNACE", "0") == "1"


def beside(sess, n, hand, goal_env, side, told=None) -> dict | None:
    """{turn, off, free, why, play: True, mm} or None: nothing clear, a seat, or a body that does not say."""
    from rua.host2.room.carry import q2R
    from rua.skills import _clear_turn as CT, _reward as RW, _terms as TM

    if not (on() and LEAST_M <= side < FROM_M) or getattr(sess.ad, "would", None) is None:
        return None
    try:
        B = importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.play_room")
    except Exception:  # noqa: BLE001 - a body without one: the text as before
        return None
    inner, bs = sess.inner, sess.bs
    o = np.asarray([float(c) for c in inner.env.scene.env_origins[int(getattr(inner, "env_index", 0))]], float)
    at = lambda p: np.asarray(bs.to_action(np.asarray(p, float) + o), float)      # noqa: E731
    p, q = inner.pose(n)
    up = q2R(q)[:, 2]
    foot = np.asarray([float(c) for c in p], float) - up * float(RW.base_offset(inner, n) or 0.0)
    a, b, g = at(foot), at(foot + 0.1 * up), at(goal_env) + np.array([0.0, 0.0, UP_M])
    ph, Rh = bs.hand_pose(hand)
    offs, best, pics = spots(side), [], {}
    for t in (*CT.TURNS_DEG, *CT.FINE_DEG):
        x, R = CT.hand_goal(ph, Rh, a, b - a, g, t)
        r = B.room(bs, hand, x + np.array([(*f, 0.0) for f in offs]), R, (n, f"{n}_cap"), pics)
        if r is None:
            return None
        best += [(float(c), t, f, x + np.array([*f, 0.0]), R) for c, f in zip(r, offs) if c >= ROOM_M]
    kept = None
    for c, t, f, x, R in order(best):
        r = dict(sess.ad.would(bs, hand, x, R), turn=t, off=(*f, UP_M), play=True, mm=1e3 * math.hypot(*f))
        if told is not None:                                                  # (HOST2_POSE_AS_SAID)
            from . import _as_said as AS

            r = AS.again(sess.ad, bs, hand, r, told, t, (*f, UP_M))
        if r["free"]:
            return r
        if r.get("why") == "in_the_way" and kept is None:
            kept = r
    return kept


def spots(side) -> list:
    """The places beside the point that are looked at (m, action frame): eight ways, PARTS of the play."""
    return [(round(k * side * math.cos(i * math.pi / 4), 4), round(k * side * math.sin(i * math.pi / 4), 4)) for k in PARTS for i in range(8)]


def where(b) -> str:
    """The words between the distance and "that point": beside and above it."""
    return f"beside and {1e3 * b['off'][2]:.0f} mm above"


def apart(b, side) -> float:
    """How far (mm) the sentence says the spot lies beside the point: the old look's half of the play, or the true distance."""
    return float(b["mm"]) if b.get("play") else 500.0 * side
