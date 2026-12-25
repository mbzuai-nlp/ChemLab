"""HOST2_ASKED_GOAL=1 (default 0): after a move that was made again to the nearest place the hand gets to, r['message'] says how far the hand is from the goal ASKED.

A move that is refused because the hand gets not quite there (at most 50 mm short) is made again to that nearest place (step_session.move_part).  Status, reason and the call's own line then speak of the
goal asked ("as near as the hand gets to that pose from here; .. 43 mm from the goal"); the message, and the number pos_err_mm beside it, stayed those of the second move ("reached: 0.4 mm / 0.0 deg from
the goal"), and that is what the policy's own code gets and prints; where the second move ended in no progress, the call's line quotes it too.
Only these two change, before the line is worded; status, reason, state, reward and judge do not.  The distance is the one the line gives already: from the hand's grip point in the state to the xyz
asked; the angle stays the second move's, which was asked with the same turn of the hand.

A turn the joints allow only in part is made as that part (step_session.turn_part), and its message said "turned 65.0 deg (commanded 65)" where 90 were asked: turned() says both.  Only in the copy for the
policy's code, after the line is worded: the line says it already ("turned 65 deg of the 90 deg asked: ..") and drops the message's own count by its words (one_word.stopped_turn).
Read by the DRIVER: it needs its line in the PLAN."""
from __future__ import annotations

import math
import os
import re

_FAR = re.compile(r"(reached: )?[\d.]+ mm / ([\d.]+) deg from the goal")
_TURNED = re.compile(r"turned (-?[\d.]+) (?:deg \(commanded (-?[\d.]+)\)|of (-?[\d.]+) deg)")


_GOAL = re.compile(r"([\d.]+ mm / [\d.]+ deg) from the goal")


def on() -> bool:
    return os.environ.get("HOST2_ASKED_GOAL", "0") in ("1", "2")


def part_end(out):
    """HOST2_ASKED_GOAL=2 (an earlier check left it open): a turn made in part that does not get to the end of that part (steps used up: 54 lines of run4; a joint's end: 3) said "the hand is 183.5 mm /
    15.8 deg from the goal": from the end of the 56 deg commanded, where 90 were asked and 40 made.  The numbers stay, the words say from where; before the line is worded, so line and message say the same."""
    if os.environ.get("HOST2_ASKED_GOAL", "0") != "2" or not isinstance(out, dict) or not isinstance(out.get("part_deg"), (int, float)) or not isinstance(out.get("message"), str):
        return out
    new = _GOAL.sub(lambda m: f"{m[1]} from the end of the {out['part_deg']:g} deg commanded", out["message"])
    return out if new == out["message"] else type(out)(dict(out, message=new))


def plain(out, asked, near):
    """The outcome with the distance to the goal asked; near: the place the move was made to instead of the one asked, None = it was not made again.  `out` itself is not touched."""
    if near is None or not on() or not isinstance(out, dict) or out.get("status") == "refused":
        return part_end(out)
    at, goal = ((out.get("hands") or {}).get(asked.get("hand")) or {}).get("xyz"), asked.get("xyz")
    if not at or not goal or len(goal) != 3:
        return out
    mm = 1e3 * math.dist(at, [float(c) for c in goal])
    new = {}
    if isinstance(out.get("message"), str):
        new["message"] = _FAR.sub(lambda m: ("as near as the hand gets to that pose from here: " if m[1] else "") + f"{mm:.0f} mm / {m[2]} deg from the goal", out["message"], count=1)
    if isinstance(out.get("pos_err_mm"), (int, float)):
        new["pos_err_mm"] = round(mm, 2)
    return type(out)(dict(out, **new))


def turned(out, asked):
    """The outcome of a turn made in part (it has "part_deg") as the policy's code gets it: what was turned, of what was asked, and how much of that was commanded.  `out` itself is not touched."""
    part, angle = (out.get("part_deg"), asked.get("angle_deg")) if on() and isinstance(out, dict) else (None, None)
    if not isinstance(part, (int, float)) or not isinstance(angle, (int, float)) or out.get("status") == "refused":
        return out

    def both(m):
        return f"turned {m[1]} of the {angle:g} deg asked ({part:g} of them commanded)" if abs(float(m[2] or m[3]) - part) < 0.51 else m[0]
    new = {"message": _TURNED.sub(both, out["message"], count=1)} if isinstance(out.get("message"), str) else {}
    if "commanded_deg" in out:
        new["commanded_deg"] = angle
    return type(out)(dict(out, **new))
