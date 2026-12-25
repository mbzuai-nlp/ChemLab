"""HOST2_SMALL_COLUMN=1 (default 0; host and DRIVER read it): the small columns under the X-ray plates and the combustion boat, and the bores and wells the lab adds to an instrument or a rack.

1. The names.  Their shapes were called by the program's own names: "right below it rua_rests", "still touches: rua_bores", "from x 0.82 z 0.925 (analysis_pad_P4)", "+x 0 mm (magritek_spinsolve80/bore_wall_d)",
   "autosorb_tube_2/rua_bulb": 170 times in the 3,258 messages of run6 read here.  Now "the small column on analysis_pad:P4", "the bore of magritek_spinsolve80", "the well of nmr_tube_rack:R1", "autosorb_tube_2".
2. The line.  A plate of 50 x 35 mm stands on a column of 20 x 20 mm, 20 mm over its pad (rua/host2/room/rests.py); no line said so: the pick's heights are reckoned with the pad beside it, and the place said
   "within 44 mm sideways" alone.  run6 to round 22: the place on it 13 of 18 (2 TOPPLED, 1 DROPPED, 2 MISPLACED), the picks from it 14 of 35.  Measured sizes and heights, and what follows from balance; no advice.
No judge, no pay, no motion."""
from __future__ import annotations

import math
import os
import re

ENV = "HOST2_SMALL_COLUMN"
_ROOT = re.compile(r"(?:/?World/)?\brua_(rests|bores)\b(?:/(\w+))?(?:/\w+)*")
_COLUMN = re.compile(r"\b(\w+_[A-Za-z]*\d+)/column_\d+\b")
_BORE = re.compile(r"\b(\w+)/bore_(?:wall_[a-d]|floor)\b")
_PART = re.compile(r"\b(\w+)/rua_(?!rests\b|bores\b)\w+")
_KEY = re.compile(r"_([A-Za-z]*\d+)$")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def place(key) -> str:
    """analysis_pad_P4 (a shape's name has no colon) -> analysis_pad:P4, as the lab names the place."""
    return _KEY.sub(r":\1", str(key))


def _bore(key) -> str:
    from rua.host2.room.bore_guides import WELLS

    at = place(key)
    return f"the well of {at}" if at.startswith(tuple(WELLS)) else f"the bore of {key}"


def named(text) -> str:
    """The text with these shapes under the names a reader has for them; all else as it is."""
    s = str(text)
    if not on():
        return s
    s = _ROOT.sub(lambda m: ("the small column" + (f" on {place(m[2])}" if m[2] else "")) if m[1] == "rests" else _bore(m[2]) if m[2] else "the bore or well there", s)
    s = _COLUMN.sub(lambda m: f"the small column on {place(m[1])}", s)
    s = _BORE.sub(lambda m: _bore(m[1]), s)
    return _PART.sub(r"\1", s)


def words(key, item, size, top, round_, middle, along, put, its=True) -> str:
    """The line.  size: (one side, the other, height) mm; top, round_: z of the column's top and of the pad beside it; middle: [x, y]; along: the direction of the first side; put: the step sets the item down there;
    its: the item is the one the column was made for (of any other, its size against the column's is not known here)."""
    a, b, h = (f"{v:.0f}" for v in size)
    return (f"{key} is the top of a small column fixed there: {a} x {b} mm, {h} mm tall, its middle at {middle}, its side of {a} mm along {along}; its top is at z {top:.3f}, what lies round it at z {round_:.3f}."
            + (f" {item} reaches past it on every side, with air under that part." if its else "") + (f" {item} stays up there only while its own middle is over the column's top." if put else ""))


def here(where) -> str | None:
    """The name of the place a thing stands at (scene.where(): (a record, the name, more)); None: beside one, or at none."""
    k = where[2] if where and len(where) > 2 and isinstance(where[2], dict) else {}
    if not where or len(where) < 2 or not where[1] or (k.get("nearest") and k.get("off_centre_mm") is not None):          # the same test as _facts.at_place
        return None
    return str(where[1])


def line(sess, key, item, put=False) -> str | None:
    from rua.host2.room import rests as RS
    from rua.skills import _facts as F

    r = (RS.STATE.get("rests") or {}).get(str(key)) if on() and key else None
    if not r or RS.STATE.get("inner") is not sess.inner:
        return None
    la, lb, h = (1e3 * float(v) for v in RS.KINDS[r["kind"]]["blocks"][0][2:5])
    x, y, z = (float(c) for c in r["base"])
    foot, top = F.at(sess, [x, y, z]), F.at(sess, [x, y, z + 1e-3 * h])
    return words(key, item, (la, lb, h), top[2], foot[2], [round(c, 3) for c in top[:2]], F.way(sess, [math.cos(r["yaw"]), math.sin(r["yaw"]), 0.0]), put, str(r.get("item")) == str(item))
