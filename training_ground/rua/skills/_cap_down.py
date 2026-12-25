"""HOST2_CAP_DOWN_AT=1: of a loose cap in the hand over a bench, the place of that hand with the cap on the bench.

run4 rounds 41 to 61 and run5 1 to 8, 445 uncaps of the policy's that were done: 271 let the cap fall more than 40 mm; let go at 5 to 40 mm it lay top up in 86 %, higher in 52 %, and 63 of the 67 that ended open
side up (own recap of these: 3 of 44 done, against 80 of 183) came from there.  The line says how far its lowest point is over the bench (HOST2_CAP_UP_SAID), a move takes the hand's place: in 28 of run5's 73
high ones the reply said "I'll lower the cap onto the bench", moved 5 to 40 mm of the 47 to 136 said, and opened.  The same number as the hand's place, as cap_hand_at and _place_way name it.  A fact, straight
down from where the cap is now and held as now.  0 = the line as before.
12-24 15:40 (a find on next_h_try7, ester k 161: the place was named six times where the palm stands 25 mm inside the fume hood's wall, and the cap stayed in the hand): move()'s own look is asked for
that place, and where the hand has no room there the line says that instead."""
from __future__ import annotations

import os

UP_MM = 4.0


def on() -> bool:
    return os.environ.get("HOST2_CAP_DOWN_AT", "0") == "1"


def place(hand_xyz, air_mm) -> list:
    """the hand's place (its grip point, as a move takes it) with what hangs air_mm over the bench on the bench"""
    x, y, z = (float(v) for v in hand_xyz)
    return [round(x, 3), round(y, 3), round(z - 1e-3 * float(air_mm), 3)]


def no_room(sess, hand, air_mm, on="") -> dict | None:
    """What keeps the hand, turned as now, out of that place ({part, thing, mm}, as move() finds it before it moves), or None.  Asked UP_MM higher: the look lets a few mm of overlap pass and a told
    number is rounded.  The pad the cap is let down on is not in the way of it (an instrument's own floor is: its walls bear the same name).  Asked once for a place of the hand; a look that fails says nothing."""
    import importlib

    ad, bs = sess.ad, sess.bs
    if getattr(ad, "would", None) is None:
        return None
    ph, Rh = bs.hand_pose(hand)
    to = [float(ph[0]), float(ph[1]), float(ph[2]) - 1e-3 * max(0.0, float(air_mm) - UP_MM)]
    key = (hand, tuple(round(c, 3) for c in to), tuple(round(float(c), 2) for r in Rh for c in r))
    was = sess.reward_mem.get("cap_down_room")
    if was and was[0] == key:
        return was[1]
    f = None
    try:
        f = importlib.import_module(type(bs).__module__.rsplit(".", 1)[0] + ".around").finder(bs)
        f.goal_only = True                                   # only whether it stands clear: the search for a way takes most of the time and is not said
    except Exception:  # noqa: BLE001 - another body: the whole look
        f = None
    try:
        r = ad.would(bs, hand, to, Rh)
    finally:
        if f is not None:
            f.goal_only = False
    no = None                                                # "goes" (HOST2_FALSE_NO): what the hand meets there stands loose and gives way: no "no room"
    if r.get("why") == "goal_inside" and not r.get("goes") and not (":" in str(on) and str(r.get("thing") or "").split(":")[0] == str(on).split(":")[0]):
        no = {k: r.get(k) for k in ("part", "thing", "mm")}
    elif r.get("why") not in (None, "goal_inside", "in_the_way"):
        no = {"part": None, "thing": None, "mm": None}       # the arm does not get there
    sess.reward_mem["cap_down_room"] = (key, no)
    return no


def said(d) -> str:
    """behind "its lowest point 116 mm over bench_pad:P4"; "" without a place"""
    p = d.get("over_at")
    no = d.get("over_no") if p else None
    if no:
        why = f"its {no['part']} would stand {float(no['mm'] or 0):.0f} mm inside {no['thing']}" if no.get("thing") else "the arm does not get there"
        return f" (the {d['hand']} hand, turned as now, has no room to set it down there: {why})"
    return "" if not p else f" (on it with the {d['hand']} hand at [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}], turned as now)"
