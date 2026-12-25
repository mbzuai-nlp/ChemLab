""""it stands clear with .. pinch open 100 to 126 mm" at a bottle 60 mm wide: there is room for the hand, and yet nothing to close on.

HOST2_EARLY_TOUCH=1 (default 0): where such an opening begins 30 mm or more over the width of the pick's thing, the answer says what that means: other parts of the hand than its pads meet the thing (or its cap) first.
Counted in run3 and run4 (to 12-23 20:00), picks, 115 closings with the grip point at a place whose clear openings had been told (within 4 mm, same turn, same shape), beginning 30 mm or more over the width
against less: things up to 32 mm wide 2 of 21 gripped against 18 of 21, 33 to 59 mm 2 of 16 against 16 of 26, 60 mm and more 3 of 16 against 3 of 15 (split by an earlier check).  So nothing is said from 60 mm on:
there the early touch tells nothing apart (lab 2's cabinet bottles, for which this was begun, are 60 mm wide).
The sentence says the fact alone: the counts stood in it until 21:30 (they are of older policies and other things, and talk a hand out of the only shape that is clear).
The ways are named by the room they have (openings()); this adds the other half, nothing is dropped or put in another order."""
from __future__ import annotations

import os
import re

SWITCH, OVER_MM, TO_MM = "HOST2_EARLY_TOUCH", 30.0, 59.5          # TO_MM: the thing's width, see above
_OPEN = re.compile(r"\b(power|pinch|tripod|tip|nip) open (\d+)\b")
_ONLY = re.compile(r"\b(?:tip|nip) open \d+ mm \(value 1\.00\)")      # the one opening a tip or a nip is asked with: it says nothing of the room


def on() -> bool:
    return (os.environ.get(SWITCH) or "0") not in ("0", "")


def early(texts, wide_m) -> list:
    """[mm] the lowest clear openings named in these texts that lie OVER_MM or more over the thing's width."""
    if os.environ.get("HOST2_MOVE_OPEN", "0") == "1":                     # every way says its opening then, a tip's 50 mm at a 12 mm vial too
        texts = [_ONLY.sub("", str(t)) for t in texts]
    return sorted({int(m.group(2)) for t in texts for m in _OPEN.finditer(str(t)) if int(m.group(2)) - 1e3 * wide_m >= OVER_MM})


def sentence(texts, wide_m, name) -> str:
    """'' where every named opening begins near the thing's width, or the width is not known."""
    if not on() or not wide_m:
        return ""
    e = early(texts, wide_m)
    if not e or 1e3 * wide_m > TO_MM:
        return ""
    from rua.host2 import told_plain as TP                               # HOST2_TOLD_PLAIN: "clear only from 50 mm on" beside "nip open 46 mm", and no word of what N mm is
    if TP.on():
        return TP.early(name, wide_m, e[0])
    return (f"{name} is {1e3 * wide_m:.0f} mm wide: where a hand stands clear only from {e[0]} mm on, other parts of it than the pads meet {name} or its cap first as it closes")


def flat(words, ways) -> list:
    """The texts of a refusal: clear_words [text], clear_ways / clear_same [[way, [texts]]] or [texts]."""
    out = list(words or [])
    for w in ways or []:
        out += list(w[1]) if isinstance(w, (list, tuple)) and len(w) == 2 and isinstance(w[1], (list, tuple)) else [w]
    return out
