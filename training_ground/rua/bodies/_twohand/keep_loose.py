"""HOST2_KEEP_LOOSE=1 (default 0; words only): base()'s text and its refusals say what happens to a loose thing in a hand that is NOT kept.

keep_hands (HOST2_BASE_KEEP) came for a door's bar: the hand stays where it is in the room while the wheels go.  Its text says "that hand stays where it is in the room with what it holds", and nothing said
that a hand which is not named takes along what it holds.  run5 (rounds 0 to 14), pipettings with a vessel or the stand at another bench: 38 drives with keep_hands = the hand with the pipette, 12 refused,
18 stopped, 8 arrived (none of them a drive to the other bench), 0 of 5 of those tries done; "let me base-move to pads_analysis with the left hand keeping the pipette".  run4, before that text: 85 of 93
drives with a pipette in the hand arrived.  Nothing moves otherwise, no control is changed.

=2: the refusals also say how far that hand's place would be from the robot where the drive ends, when no arm reaches so far.  The rehearsal (value 1), pipettings with the vessel at another
bench: 4 drives with keep_hands refused, "the arm's joints .. allow 26 deg of that; not kept, .."; 2 tries drove again without it, done; 1 asked for the turn in portions (20, 50, 15, 15 deg), 1 turned on the
spot into the stool; both lost.  The degrees sound as if portions would do; the kept place was 3.4 m from where the robot was to stand.
15:10: also where the drive was not refused but stopped on its way ("go along for 18 deg .. and 0.36 m of that way, no further": lab 1 k 282, the vessel at the next bench, 2 of 2 tries lost with
8 and 11 such drives asked again); and the line the policy reads is not cut within these words (say() ends a refusal after 260 letters: ".. is 3.4 m from the r", and what the hand takes along was gone)."""
from __future__ import annotations

# =3: where that place is out of reach from the drive's end and the hand holds something loose, that is what the refusal says, first and alone, and nothing moves.  Values 1 and 2 begin with
# the wheels' first turn and the degrees the arm would allow of it.  run5 and the rehearsal: 15 pipettings whose first drive kept the hand, 3 done, 8 to 14 drives a try, the turn asked in portions of 20,
# 15, 4, 2 deg; and a drive that went as far as the arm could (18 deg, 0.36 m) left it stretched out over the bench: every later drive was refused, the arms do not come in from there (lab 1 k 282, 2 of 2).

import math
import os

FAR_M = 1.5                      # the texts' own number (skills/_now.py FAR_M): a move goes no farther than this from where the robot stands


def on() -> bool:
    return os.environ.get("HOST2_KEEP_LOOSE", "0") in ("1", "2", "3")


def manual() -> str:
    """Behind keep_hands in the text of base()."""
    return " A hand that is not kept takes what it holds along with the robot (a tool, a bottle, a cap)." if on() else ""


NO_FARTHER = f"(a move goes no farther than {FAR_M:g} m from where the robot stands)"


def shown(m, most) -> str:
    """A refusal as the policy's line has it: its first `most` letters, as before; whole when this file's words are in it: what they push over the end is where the robot stands at its station
    (rehearsal, value 1: 41 refusals lost that)."""
    return m if NO_FARTHER in m or "; not kept, the" in m else m[:most]


def far(world, end, what="that drive") -> str:
    """=2: the kept hands' places (side -> room position first) from where the drive would end, when that is farther than a move goes; else nothing."""
    if os.environ.get("HOST2_KEEP_LOOSE", "0") not in ("2", "3"):
        return ""
    d = {s: math.dist([float(c) for c in w[0][:2]], [float(c) for c in end[:2]]) for s, w in (world or {}).items()}
    s = max(d, key=d.get, default=None)
    return "" if s is None or d[s] <= FAR_M else f"; where {what} ends, the {s} hand's place here is {d[s]:.1f} m from the robot {NO_FARTHER}"


def gone(world, end, loose) -> str:
    """=3: a refusal of its own for a drive that ends out of reach of the place where a hand with something loose in it is to stay; else ''."""
    loose = list(loose)
    if os.environ.get("HOST2_KEEP_LOOSE", "0") != "3" or not loose:
        return ""
    d = {s: math.dist([float(c) for c in world[s][0][:2]], [float(c) for c in end[:2]]) for s in loose if s in (world or {})}
    s = max(d, key=d.get, default=None)
    if s is None or d[s] <= FAR_M:
        return ""
    return f"a hand that is kept stays at its place in the room, and that drive ends {d[s]:.1f} m from the {s} hand's {NO_FARTHER}" + _said(loose)


def cut_short(world, end, loose) -> str:
    """=2: behind a drive that stopped on its way because the kept hand's arm goes along no further: the same two facts, when the hand's place is that far from the end asked for."""
    w = far(world, end, "the whole way")
    return w and said(loose, w)


def said(loose, away="") -> str:
    """Behind a refusal of a base with a hand kept.  loose: the kept hands that hold something which is not fixed; away: far()'s words."""
    s = list(loose) if on() else []
    return away + _said(s)


def _said(s) -> str:
    return f"; not kept, the {s[0]} hand takes what it holds along with the robot" if len(s) == 1 else "; not kept, the hands take what they hold along with the robot" if s else ""
