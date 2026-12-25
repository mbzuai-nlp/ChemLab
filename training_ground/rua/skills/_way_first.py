"""(HOST2_WAY_FIRST=1, default 0; with HOST2_WAY_OUT=1 and HOST2_WAY_CLEAR=1): the way of an empty held pipette from beside its stand to over the first mouth, where something stands in it.

Why (12-24: acetanilide's pipette steps by hand): the height at which the way is clear was told for the way from one vessel to the next (_tool_words.way_over) and for the way back to the stand
(over_home), never for the first way; by hand it went only up first, then level at z 1.448, then down.
How: the same question as for the other two (_tool_words.clear_level: rays at the tool's own height, then move()'s own look over the thing), kept as long as neither end has moved by 15 mm.
Not asked: the tool still among the arms of its stand, a stroke made already (way_over says it), a turn needed at the mouth.  Nothing between: no word.  No judge, no reward, nothing moved."""
from __future__ import annotations

import os


def on() -> bool:
    from . import _tool_words as TW
    return os.environ.get("HOST2_WAY_FIRST", "0") == "1" and TW.clear_on()


def of(sess, tu, h, n, d, g, tip) -> dict | None:
    """{"thing", "out": the hand's place straight up from here (None: it is that high), "level": level with that over the opening (None: no height was found clear), "drop_mm"}; None: nothing stands between."""
    from . import _now as N
    from . import _tool_words as TW
    if not on() or getattr(tu, "verb", None) != "pipette" or not n.get("over") or n.get("hand_ypr") or n.get("cross") or n.get("still") or not n.get("hand_at"):
        return None
    if d.get("loaded") or d.get("done") or d.get("off_mm") is None or float(d["off_mm"]) < N.IN_STAND_MM:
        return None
    g, x = [float(c) for c in g], [float(c) for c in n["hand_at"]]
    z = max(g[2], x[2])
    r = TW.level_of(sess, tu, {"hand": h, "g": g, "tip": tip}, (g[0], g[1], z), (x[0], x[1], z), (n.get("in"),))
    if not r or not r.get("thing"):
        return None
    if r["up_mm"] is None:
        return {"thing": r["thing"], "out": None, "level": None, "drop_mm": None}
    top = z + 1e-3 * r["up_mm"]
    return {"thing": r["thing"], "out": [round(g[0], 3), round(g[1], 3), round(top, 3)] if g[2] < top - 0.003 else None, "level": [round(x[0], 3), round(x[1], 3), round(top, 3)],
            "drop_mm": round(1e3 * (top - x[2]))}


def not_there(n) -> bool:
    """The place over the opening itself is not to be had, turned as now (_now.tip_more asks move() after this file has looked at the way): "over it the way is clear by these places .., straight down
    from there it is 10 mm above the rim" stood in one line with "over the opening, turned as now, the root of the right index finger would be 22 mm inside esco_efa5uduvw" (an earlier check: such a place in 17
    of 43 later lines of run6 in which the way may be told)."""
    return ((n.get("room") or {}).get("why") or {}).get("why") not in (None, "in_the_way")


def told(n) -> bool:
    """a clear way over what stands between is in the line"""
    return bool((n.get("first_way") or {}).get("level")) and not not_there(n)


def words(d, n) -> str:
    from . import _now as N
    from . import _plain as PL
    from . import _tool_words as TW
    k = n.get("first_way")
    if not k or not d.get("hand") or not_there(n):
        return ""
    if k["level"] is None:
        return f"; {PL.thing(k['thing'])} stands in the straight way there, and no height up to {1e3 * TW.HIGHER_M[-1]:.0f} mm more was found clear of it"
    return (f"; {PL.thing(k['thing'])} stands in the straight way there; over it the way is clear by these places of the {d['hand']} hand, turned as now: "
            + (f"{N.xyz(k['out'])} straight up; {N.xyz(k['level'])} level from there" if k["out"] else f"{N.xyz(k['level'])} level with where it is now")
            + f", over the middle of the opening; {k['drop_mm']} mm straight down from there it is 10 mm above the rim")
