"""quiet.py (a proposal the project decides on; read by the DRIVER): RUA_PICTURE_TELLS="pick" (class names with commas; default "" = the text as it is).

For these classes the text leaves out what the lab knows of the thing and a robot does not: whether it is in a hand, whether it stands, leans or lies, where it is
now (the [target] line).  The hands' own places, openings and contacts, the start facts and locate() stay.  Works only with the cut-outs (zoom.py): without a
picture that shows the thing nothing may be missing from the text.
Why (123 recorded turns of 61 steps, text without these words, policy it_0001; a step counts when more than half of its turns are right), two cut-outs / three whole
pictures / grey: lying 19, 8, 14 of 23; standing 47, 38, 19 of 50; held 9, 2, 2 of 15; free 42, 38, 35 of 56.  So the picture tells how a thing stands; whether it is in
the hand it tells in 9 of 15 steps only.  With today's text the policy's acts are the same with grey pictures: the text says it all.  Not tried on a simulator.
Still said: a refused move that names "the held .."; "X was knocked over" in the line of a call."""
from __future__ import annotations

import os
import re

KEYS = ("holding", "gripped", "grip_share", "at_grip", "below")
WORDS = re.compile(r"[,;] (?:under [A-Za-z0-9_]+ in the (?:left|right) hand: [^;\n]+|holding (?:nothing, at its grip point: )?[^,;\n]+(?:, (?:below it \d+ mm of air, then|right below it) [^,;(\n]*[^,;(\n ](?: \([^)\n]*\))?|, below it the (?:open mouth|inside) of [^,;\n]*, (?:its floor inside \d+ mm lower|\d+ mm over the floor inside))?|its fingers grip [^;\n]+?(?:, which something else still carries| and carry (?:all|\d+ %) of its weight, something else (?:presses on it too|the rest)))")      # (HOST2_ONE_WORD's words too)
NOTE = " In this step the text does not say whether the thing is in a hand, stands, leans or lies, nor where it is after the start: the pictures show it."


def on(verb_class, eyes) -> bool:
    return bool(getattr(eyes, "step", None)) and verb_class in [x.strip() for x in (os.environ.get("RUA_PICTURE_TELLS") or "").split(",") if x.strip()]


def text(t: str) -> str:
    return WORDS.sub("", "\n".join(x for x in t.split("\n") if not x.startswith("[target")))


def data(d):
    """the same in what a call or state() gives back to the block"""
    if isinstance(d, dict):
        return {k: data(v) for k, v in d.items() if k not in KEYS}
    return [data(x) for x in d] if isinstance(d, list) else d
