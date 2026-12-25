"""(17:24: "a wrong no costs more than a missing word"): HOST2_NARROW_NO=1 (default 0 = the words as before): four sentences that denied more than had been looked at.

Held against the records of run5 and run6 (rounds 1 to 21 and 1 to 6, 8,448 tries; a record of the project):
1. "no way around was found".  The search ends by the clock (_twohand/around.py: 1.2 s, 2.4 s with a thing in the hand) and begins where the hand stands.  1,463 answers; the same move (10 mm, 10 deg) asked again with nothing
   in between went 12 times of 70, after another move of that hand 107 of 340; 934 times it was never asked again.  Now it says how long was looked and from where.
2. "neither hand is clear across it as it lies".  Asked are the grips straight across the lying thing, up to 20 deg to either side (_fallen.stages).  8 of 19 picks that read it took the thing all the same, the fingers 14 to
   81 deg off that (tip and nip, palm down).  Now it says which grips were asked.
3. A loose cap: "The left hand with fingers forward (yaw 0) has none: open 177 mm the end of the left index finger would be 6 mm inside ..".  Asked is room at EVERY opening; 5 of the 7 recaps that closed that hand so held the cap.
4. A pipette in the hand: "at no turn about the upright (30, 60, 90 deg to either side) does it stand clear there" stands also where the place is only out of the arm's reach (8 of 24 tries): six turns are asked, and at
   each both room and reach.  Now it says so.
5. HOST2_NARROW_NO=2 only: "nor in any closing shape with the palm sideways, down or back" after a refused move of an empty hand.  Asked are five ways, all with yaw 0 (closing.WAYS); a pick is asked with turns about the vertical
   too and says so, a put-down, a recap, an uncap, a pipette are not (594 tries; at 1,516 such points another yaw was asked 90 times and went once, so mostly the no holds; at the balance's floor it is false: an earlier check,
   HOST2_LOOSE_TURN, which LOOKS and is the better mend where it speaks).
Words only: no search, no check, no judge, no motion."""
from __future__ import annotations

import os

ENV = "HOST2_NARROW_NO"


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2")


def no_way(plan_ms) -> str:
    """plan_ms: what the search took (Way's plan_ms); None: not known, or none was made."""
    s = "no way around was found"
    return s + f" in the {max(0.1, 1e-3 * float(plan_ms)):.1f} s it was looked for, from where the hand stood" if on() and plan_ms else s


def across(who) -> str:
    """who: 'neither hand is' / 'the left hand is not'"""
    return f"{who} clear straight across it (up to 20 deg to either side) as it lies" if on() else f"{who} clear across it as it lies"


def tool_turns() -> str:
    return ("; at none of the six other turns about the upright tried there (30, 60, 90 deg to either side) does the hand have room and the arm get there from where the robot stands now" if on()
            else "; at no turn about the upright (30, 60, 90 deg to either side) does it stand clear there")


def closing(tried) -> str:
    """tried: the palms asked (session._clear_open: clear_tried)"""
    if os.environ.get(ENV) != "2" or "turned about" in tried or "forward" in tried:           # (a door is asked across and along its grip too)
        return f"nor in any closing shape with the palm {tried}"
    return f"nor with the fingers forward or down in any closing shape with the palm {tried} (turned about the vertical: not looked at)"


def forward(h, v) -> str:
    return f" The {h} hand with fingers forward (yaw 0) has too little room at one opening or more: {v}." if on() else f" The {h} hand with fingers forward (yaw 0) has none: {v}."
