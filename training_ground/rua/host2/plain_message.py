"""HOST2_PLAIN_MESSAGE=1 (found by an earlier check; default 0): the outcome a call hands to the policy's own code names things as the call's line does.

The line of a call is worded by step_session.say(), which puts the names of the lab's collision shapes right; the dict kept the raw ones, and a policy that prints r['message'] (or r['contact_with'])
read "inside Colliders/cav_drawn_hoodstand_1" two lines above "inside the bench or another fixed part of the room".  Run4, 14,671 feedbacks read: 132 with such a name (collision_6/geo 57,
Colliders/.. 94, Geometry/base_link 29); the first 86 of next_g4's rehearsal: 7.
Only the words of the copy given to the policy's code change; the outcome the driver keeps, the line, every number and the judge do not.  Read by the DRIVER: it needs its line in the PLAN."""
from __future__ import annotations

import os
import re

from rua.host2 import one_word as OW

_NAME = r"[A-Za-z_][\w#.\-]*(?:/[\w#.\-]+)+"                                   # a path of the scene: two or more parts with "/" between them
_PATH = re.compile(rf"(?<![\w/.]){_NAME}")
_BARE = re.compile(r"(?<![\w/.])(?:pad_\w+_[A-Za-z0-9]+|(?:cav|sv)_\w+|collision_\w+|base_link)\b(?!/)")
_LIST = re.compile(r"(went around |in the way: )([^;(]+)")
_FIELDS = ("message", "contact_with", "contact_on")
_ASSET = re.compile(r"^(?:Articulations_Equipment|Equipment)_(\w+?)/")
_WORDS = re.compile(r"^(?:and|or|N|mm|m|deg|closed|open|left|right|upper|lower|in|on|off)(?:/|$)")          # "closed/away", "N/mm": words, no scene name


_LINK = re.compile(r"\b(left|right)[ _]hand[ _](?:thumb|index|middle)[ _]\d(?:_link)?\b|\b(?:left|right) (?:wrist|shoulder) (?:yaw|pitch|roll)\b")


def on() -> bool:
    return os.environ.get("HOST2_PLAIN_MESSAGE", "0") == "1"


def text(s, thing) -> str:
    """`s` with every raw name of a scene shape as thing() has it; a list that then names one thing twice names it once."""
    def one(m):
        w = m.group(0)
        if _WORDS.match(w):
            return w
        a = _ASSET.match(w)
        return a.group(1) if a else str(thing(w))

    s = _BARE.sub(one, _PATH.sub(one, str(s)))

    def once(m):
        v, tail = m.group(2).rstrip(), m.group(2)[len(m.group(2).rstrip()):]
        return m.group(1) + ", ".join(dict.fromkeys(v.split(", "))) + tail
    s = _LIST.sub(once, s)
    return _LINK.sub(lambda m: OW.link_words(m.group(0)), s) if OW.on() else s          # "the right hand thumb 2" -> "the end of the right thumb", as the line has it


def plain(out, thing):
    """The outcome as the policy's code gets it.  `out` itself is not touched."""
    if not on() or not isinstance(out, dict):
        return out
    new = {k: text(out[k], thing) for k in _FIELDS if isinstance(out.get(k), str)}
    new = {k: v for k, v in new.items() if v != out[k]}
    return type(out)(dict(out, **new)) if new else out
