"""The links of the H2 Plus' hands in words  (asked by rua/host2/one_word.py, told_plain.py and this body's session).

Their vendor names say little (right_index_DP, left_hand_C_MC) and stood as they are in the lines of a motion that met something: "the left arm's left index DP met fridge_4c".  Same form as
the first body's words (one_word.link_words): "end of the right index finger".  Only words: the outcome's own field keeps the link's name, which the door's facts look the contact up by."""
from __future__ import annotations

import re

_LINK = re.compile(r"(left|right)[ _](?:(thumb|index|middle|ring|pinky)[ _](MC|MCP[ _]VL|PP|MP|DP|elastomer)|hand[ _]C[ _]MC)")
PIECE = {"MC": "root", "MCP VL": "root", "PP": "root", "MP": "middle piece", "DP": "end", "elastomer": "end"}      # of a finger, from the palm out; the thumb's PP is its middle piece


def say(link) -> str:
    """'right_index_DP' -> 'end of the right index finger'; 'left_hand_C_MC' -> 'left palm'; what is no link of these hands: ''."""
    m = _LINK.fullmatch(str(link or ""))
    if not m:
        return ""
    side, digit, piece = m[1], m[2], (m[3] or "").replace("_", " ")
    if digit is None:
        return f"{side} palm"
    piece = "middle piece" if digit == "thumb" and piece == "PP" else PIECE[piece]
    return f"{piece} of the {side} {digit}" + ("" if digit in ("thumb", "pinky") else " finger")
