"""(HOST2_TAKE_FACTS=1, default 0 = the words as before): a swirl begins with taking up a thing that stands, as a pick does; what a pick's facts say of that hold is said there too.

PLGA k 65, "Swirl hs_vial_20ml_1" (a capped vial, 23 mm across): 2 of run6's 12 tries done, 5 lost in the hold.  All five held it with a level hand (pitch 0) or high up near the cap.  By hand in the lab (slots 56 and 89,
an earlier version): level, pinch at z 0.948: the vial came up leaning 16 deg and fell when it was set down; level at 0.940: the finger met the cap; with pitch 15 at 0.932, 0.935 and 0.948, either hand: it leaned 2 to 5 deg,
4 of 4 done.  A pick of this vial says so in numbers (which heights leave both digits on the wall: _band.py; how much higher the finger presses than the thumb: _apart_grip.py); a swirl's facts had only the lowest height
of each shape.  Facts, no advice; no judge, no motion."""
from __future__ import annotations

import os

ENV = "HOST2_TAKE_FACTS"
KINDS = ("swirl",)


def on() -> bool:
    return (os.environ.get(ENV) or "0") == "1"


def takes(sess) -> bool:
    """Does the open step begin with taking up a thing that stands: a pick, and with the switch on a swirl."""
    v = (getattr(sess, "step", None) or {}).get("verb_class")
    return v == "pick" or (v in KINDS and on())
