"""(after the reading): HOST2_PLACE_LOOSE=1 (default 0): a put-down that begins with its thing in no hand: the facts have a pick's own lines on the thing where it is now (which
shapes go round it and how low they get beside it, whether a hand gets there, what stands round it, the way in from the front), in a pick's words, before the lines on its place.

Why: run6 to 20:55: 81 of 1,964 places began so, 62 with the thing upright beside its place (19 done), 18 with it lying (10 done); of those held at the start most are done.  The facts told where it belongs and what
stands round that place, and nothing of the thing where it was but its size and position.  It has to be taken up first, and a pick of the same thing has these lines.

HOST2_LOOSE_TURN says one of them already, for a thing in an instrument that no hand gets to with the fingers forward (_facts.low_turned); low_line says that itself, so it is not said twice.
A thing in a hand: letter for letter as before.  Costs what the same lines cost a pick, at such a start only."""
from __future__ import annotations

import os

ENV = "HOST2_PLACE_LOOSE"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def of(sess, d) -> bool:
    """The setting is on and no hand has the thing."""
    from . import _facts as F

    return on() and not d.get("held") and F.hand_of(sess, d) is None


def lines(sess, cid, d) -> list:
    """A pick's lines (skills/_facts.pick) on the thing as it stands or lies now, in the pick's order."""
    from . import _facts as F

    L, own = [], (d["n"], f"{d['n']}_cap")
    c = d["base"] + 0.5 * (d["top"] - d["base"])
    top = d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"]
    F.safe(L, F.low_line, sess, cid, d)
    F.safe(L, F.reach_line, sess, c, "its middle")
    F.safe(L, F.front_line, sess, c, F.at(sess, top)[2], cid, own)
    F.safe(L, F.item_space, sess, cid, d)
    return L
