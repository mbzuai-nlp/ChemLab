"""HOST2_STAND_FRONT=1 (default 0): the place before a tool stand's opening is named where the tool's thin end has room, and higher where something stands low there.

What was wrong.  PLGA k 302, the 10 mL pipette back into its stand: the line named "60 mm out on the open side" with the tip 74 mm under the top of the Litesizer, whose edge is 35 mm from the pipette
in its stand.  move() went there and met it (2 tries, 4 moves).  The look at a place (would) lets a held thing be up to 10 mm deep in something, and a thin end that has gone
through a surface is never deeper in it than its own ball: the tip of 8.5 mm counted as clear at every depth.  The look along a way knows this since HOST2_THIN_HELD, the look at the place did not.
What it does.  Only for the places before the opening: every ball of the held tool by itself, with the limits of rua/bodies/_twohand/thinheld.py.  Has the tool no room there at the height of its place, the
same places are looked at in steps of 20 mm higher, up to UP_MM[-1]; the line then names three places: before the opening at that height, straight in from there, straight down.  Text only."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_STAND_FRONT"
UP_MM = tuple(range(20, 181, 20))
OVER_MM, THERE_MM = 20.0, 15.0            # the tool stands over its place (sideways); it is at the place before the opening


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def front(thin, plain, hand_at, side, outs) -> list | None:
    """[mm out, xyz of the hand] or [mm out, xyz, {"up_mm", "thing"}].  thin(v), plain(v): would() with the hand moved by v (metres) from its place at the stand, the first with the look at every ball
    of the tool; hand_at: that place as the line names it; side: the open side (unit vector); outs: mm, the nearest first.  Pure but for the looks."""
    said = lambda v: [round(float(c) + float(b), 3) for c, b in zip(hand_at, v)]           # noqa: E731
    ok, thing = lambda w: bool(w.get("free") or w.get("why") == "in_the_way"), None        # noqa: E731
    for mm in outs:
        v = 1e-3 * mm * np.asarray(side, float)
        w = thin(v)
        if ok(w):
            return [mm, said(v)]
        thing = thing or (w.get("thing") if w.get("why") == "goal_inside" else None)
    if thing is None:                      # out of reach, not in the way: higher is no nearer
        return None
    for up in UP_MM:
        z = np.array([0.0, 0.0, 1e-3 * up])
        v = 1e-3 * outs[0] * np.asarray(side, float) + z
        if ok(thin(v)) and ok(plain(z)):
            return [outs[0], said(v), {"up_mm": up, "thing": thing}]
    return None


def words(n, hand, last, xyz, home="") -> str:
    """The way into the stand when its first place lies higher (front with a third entry), from where the tool is now; last: "the tool right over its place, 8 mm above it"."""
    mm, x, up = n["ways"]["front"]
    a = n["hand_at"]
    over, turned = [a[0], a[1], a[2] + 1e-3 * up["up_mm"]], f"to ypr {n['hand_ypr']}" if n.get("hand_ypr") else "as now"
    way = -1e3 * np.asarray(n["way"], float)                          # where the tool is, from its place in the stand
    v = way - 1e3 * (np.asarray(x, float) - np.asarray(a, float))
    if not n.get("hand_ypr") and float(np.linalg.norm(way[:2])) <= OVER_MM and way[2] > 0:
        return f"; it is over its place now; straight down from here: the {hand} hand at {xyz(a)}, turned as now, {last}"
    if not n.get("hand_ypr") and float(np.linalg.norm(v[:2])) <= THERE_MM and way[2] >= up["up_mm"] - THERE_MM:
        return f"; it is before the opening now, over {up['thing']}; the {hand} hand's places from here, turned as now: {xyz(over[:2] + [max(over[2], a[2] + 1e-3 * (float(way[2]) - float(n.get('lift_mm') or 0.0)))])} straight in; {xyz(a)} straight down from there, {last}"
    return (f"; the {hand} hand's places on the way into it, turned {turned}: {home}{xyz(x)} before its opening, {mm} mm out on the open side and {up['up_mm']} mm higher than the last place"
            f" (lower, {up['thing']} stands in the way there); {xyz(over)} straight in from there; {xyz(a)} straight down from there, {last}")


def more(b) -> str:
    """What stand_words adds behind "60 mm out on the open side"."""
    return f" and {b[2]['up_mm']} mm higher (lower, {b[2]['thing']} stands in the way there)" if len(b) > 2 else ""
