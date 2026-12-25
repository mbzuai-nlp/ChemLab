"""(the count 19:26), HOST2_ABOVE_NOT_PLACE=1 (default 0: the words as before).  Read by the simulator (rua/skills/_facts.py) and by the driver's own form of
the [target] line (rua/host2/first_text.py): the switch must stand in both environments, as HOST2_SAY_ALL.

The [target] line of a place the hand does not get to, held as it is, went on: "; it stands clear with the base centre 60 mm higher: once the right hand is at [..], turned as now".  The line of every other
place reads "it stands there once the right hand is at [..]": the two read alike, and in run4's first round 7 of 7 first replies sent the hand to that point and opened it there in the same block (a tube
into its rack from 20 mm: 1 done; cuvettes into hach_dr6000:cell from 20, 45 and 60 mm: 0 of 6, all fell over; run3, without the words, the same steps: 6 of 12).

With the switch the same measured point is said as what it is: a point over the place at which the hand stands clear, the thing's base centre still so many mm above its place, not in its place there.
A fact of where the hand passes; no advice (what to do from there is not said), no judge, no new number.

Asked of the policies on lane B (20:15 to 20:22, the 14 such first messages of run4 until then, one reply each, temperature 1): as recorded, it_0004: 14 of 14 go to the point
and open in the same block, 3 of 14 with a second move lower over the place before the open.  Value 1 (the point named, as above): 14 of 14 and 5 of 14 (it_0001: 14 of 14, 4 of 14 against 1).
Value 2 (the same clause WITHOUT the hand's point: the start facts' own line has it): 13 of 14 and 8 of 14.  The words alone do not end the habit; 2 moved it most, within what chance gives with one draw each."""
from __future__ import annotations

import os


def on() -> bool:
    return os.environ.get("HOST2_ABOVE_NOT_PLACE", "0") in ("1", "2")


def words(mm, hand: str, xyz: str, turn: str, no_way: str = "") -> str:
    """mm: the height over the place (as it is printed); xyz: the hand's point, printed; turn: "turned as now" or its three angles; no_way: the bracket of HOST2_SAY_ALL or ""."""
    if os.environ.get("HOST2_ABOVE_NOT_PLACE", "0") == "2":
        return f"; over its place that hand stands clear only where its base centre is still {mm} mm above its place{no_way}; it is not in its place there"
    if on():
        return f"; over its place that hand stands clear where its base centre is still {mm} mm above its place: the {hand} hand at {xyz}, {turn}{no_way}; it is not in its place there"
    return f"; it stands clear with the base centre {mm} mm higher: once the {hand} hand is at {xyz}, {turn}{no_way}"
