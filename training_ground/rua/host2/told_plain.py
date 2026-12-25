"""(11:22: the text of run5 read as a stranger).  Two switches, default 0, for host and driver.

HOST2_HAND_THERE=1: a held thing whose place the hand does not get to as it holds it: the lines said where the thing's base belongs and that "held as now the hand does not get there", and dropped
  where that hand would be.  So the one xyz in the line was the base's: 12 of 18 such tries of run5 (rounds 6, 7) sent the hand itself there first; steps begun with that line and the hand sent to the base
  centre were done 18 % (run4, 261 of 567) and 21 % (run5, 39 of 71), the others 39 %; with the hand's xyz told 85 and 90 %.  The hand's xyz is said, and that it does not get there, as before.

HOST2_TOLD_PLAIN=1: sentences that say a thing falsely or in the robot's own names (rounds 6 and 7 of run5, 511 tries):
  "the right arm's hand index 0 met"           -> "the root of the right index finger met"            (652 lines, 176 tries: the other lines say "end of the right index finger")
  "395 mm from where it stood"                 -> nothing, of a thing that hung in the hand when the step began      (219 lines, 122 tries, places only)
  "its ends at A and B"                        -> "A (base) and B (top)"                                             (187 lines, 38 tries)
  "where a hand stands clear only from N mm on, other parts of it than the pads meet .. first" -> with the word "open", and true also when a smaller opening is named beside it  (84 lines, 41 tries)
  a state without the hand's shape             -> "shape set joint by joint"                                         (81 lines, 26 tries)
  the walls of the desiccator, "a fixed part of the room" or "body" -> desiccator_a2, as its places are called                                                               (every step at it)
  "inside collision_45/geo"                    -> "the bench or another fixed part of the room", as the call's own line has it                                               (33 lines, 10 tries)"""
from __future__ import annotations

import os
import re


def there() -> bool:
    return os.environ.get("HOST2_HAND_THERE", "0") == "1"


def on() -> bool:
    return os.environ.get("HOST2_TOLD_PLAIN", "0") == "1"


def digit(by, link) -> str:
    """("right", "hand index 0") -> "root of the right index finger"; what is no digit of a hand: ''."""
    from rua.host2 import one_word as OW

    if w := OW.own_words(link):                                         # the H2 Plus' links, by its own names
        return w
    s = f"{by} {str(link or '').replace('_', ' ')}".removesuffix(" link")
    return OW.link_words(s) if on() and OW._DIGIT.fullmatch(s) else ""


def own_digit(name) -> str:
    """ "index 1" of a hand named just before -> "the end of its index finger", "palm" -> "its palm"; the switch off: as it is."""
    w = digit("right", f"hand {name}")
    return "the " + w.replace("the right ", "its ") if w else f"its {name}" if on() else str(name)


def room(text_) -> str:
    """A line with the names of nameless shapes said as the calls' own lines say them (step_session.thing)."""
    if not on() or not text_:
        return text_
    from rua.bodies._twohand import worldcontact as WC
    from rua.host2 import room_loose as RL

    t = WC._RAW.sub(lambda m: RL.said(m[0]) or WC.ROOM, str(text_))
    return re.sub(r"(?<![\w/])base_link(?![\w/])", WC.ROOM, t)              # "nmr_tube_4: lies on base_link"


_DESICCATOR = re.compile(r"\bL6/Storage/(?:StaticCarcass_)?(duran_desiccator_dn250_(\d+))\b")


def furniture(path) -> str:
    """The desiccators of the room by the name the reader has: the one the tasks work in is desiccator_a2 (rua/host2/lid_repairs.py), another goes by its unit's name; '' for all else.  Its walls were "a fixed
    part of the room" in all 26 first messages at it (run5, rounds 6 to 9), 3 to 6 times in each."""
    m = _DESICCATOR.search(str(path or "")) if on() else None
    return "" if not m else "desiccator_a2" if m[2] == "01" else m[1]


def install() -> None:
    """What a ray of the free-space lines meets (rua/isaac/clearance.py body_label: "L6Room_l6_room/L6" for all of the room) keeps the desiccator's name behind that, as rua/host2/room_loose.py does it
    for the loose bottles; rua/host2/manual.py says it.  Once a process; the switch off: the name as before."""
    from rua.isaac import clearance as CL

    was = CL.body_label
    if getattr(was, "told_plain", False):
        return

    def body_label(path, collider=""):
        s = re.sub(r"/(?:box_)?tube_bore_\d+$", "", was(path, collider))          # a wall piece of a tube's bore (host2/room/tube_bore.py) goes by its tube
        n = (furniture(path) or furniture(collider)) if s.startswith("L6Room") else ""
        return f"{s.split('/')[0]}/L6/{n}" if n else s

    body_label.told_plain, body_label.room_loose = True, getattr(was, "room_loose", False)
    CL.body_label = body_label


def room_part(name) -> str:
    """ "L6Room_l6_room/L6/desiccator_a2" -> "desiccator_a2"; all else ''."""
    m = re.search(r"/L6/(desiccator_a2|duran_desiccator_dn250_\d+)$", str(name or "")) if on() else None
    return m[1] if m else ""


def early(name, wide_m, from_mm) -> str:
    """The sentence of HOST2_EARLY_TOUCH (rua/skills/_early_touch.py)."""
    return (f"{name} is {1e3 * wide_m:.0f} mm wide: when a hand closes on it from a clear opening that begins at {from_mm} mm or more, other parts of the hand than its pads meet {name} or its cap first")


_CLEAR = re.compile(r"xyz is then \[|hand to xyz \[|hand is at \[|stands clear (?:at|as it is turned now)\b")


def fact(hand, at, turn, rest="") -> str:
    """For the facts' line of the place, before its "Held as now the .. hand does not get there: .." (rua/rl_lab/reward.py BLOCKED reads that sentence: it stays as it is).
    rest: that sentence and what follows.  Where it names a place at which the hand does stand clear (its base centre 10 mm higher, another turn), nothing is put before it: 12-24, run5's last policy asked with both
    wordings, 58 such starts: with the xyz of the hand that does not get there in front, first moves to the clear place fell from 81 to 64 of 100 (32 starts worse, none better)."""
    return f" With it there the {hand} hand is at xyz {at}, {turn}." if there() and at and not _CLEAR.search(rest or "") else ""


_FACT = re.compile(r" With it there the (left|right) hand is at xyz (\[[^\]]*\]), ([^.]*?(?:\.\d+[^.]*?)*)\. Held as now ")


def of_facts(line) -> str:
    """The same for the [target] line of turn 0, out of the facts' line."""
    m = _FACT.search(line or "")
    return target(m[1], m[2], m[3]) if m and there() else ""


def target(hand, at, turn) -> str:
    return f"; with it there the {hand} hand is at {at}, {turn}" if there() and at else ""
