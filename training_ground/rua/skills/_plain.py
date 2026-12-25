"""HOST2_PLAIN_FACTS=1, default 0: five wordings of the first message that said less, or other, than what was looked at (points 1, 3, 5, 6, 7).  Words only: no number is
reckoned anew, nothing is asked of the body.
  1  a cap's reach line counted "palm down" where only palm down with pitch_deg 15 to 25 presses on the cap, and the line above has level palm down under "At no height" (9 of 14 such messages)
  3  a port's place line: "within 40 mm sideways and 25 mm in height .. (within 15 deg ..)", and the next line "no more than 1.5 mm beside the port's axis": only the second one decides there
  5  a flask: "Not below its top: .. palm down with pitch_deg 15", and further on the hold on its neck with just that turn: the first is of the body's width
  6  one thing by two names and a wrong word: "stands in clamp_fume_hood .. the rack's own parts", elsewhere "stands upright at hood_clamp:C1"
     And "past L6Room_l6_room" and "8 mm above it,, upright" in the tools' lines.
  7  "within reach of both hands .. (the arm's joints alone, nothing in the way counted ..)": the condition now stands in front of what it limits."""
from __future__ import annotations

import os
import re


def on() -> bool:
    return os.environ.get("HOST2_PLAIN_FACTS", "0") == "1"


# ------------------------------------------------------------------ 1
class Kinds(tuple):
    """grip_kinds' ways, and at which pitches palm down is meant (pitch: "15 to 25"; "": level too)."""
    pitch = ""


def kinds(names, got, level_word):
    """names: the ways of the reach line; got: the ways named with a height, in the text's words; level_word: palm down, level."""
    k = Kinds(names)
    p = sorted({int(m[1]) for g in got if (m := re.search(r"palm down with pitch_deg (\d+)", g))})
    if on() and p and level_word not in got:
        k.pitch = f"{p[0]} to {p[-1]}" if len(p) > 1 else f"{p[0]}"
    return k


def pitched(words, ways) -> list:
    p = getattr(ways, "pitch", "")
    return [f"palm down (pitch_deg {p})" if p and w == "palm down" else w for w in words]


# ------------------------------------------------------------------ 2nd list
def leans(sess, d) -> str | None:
    """A pour's reach line names turns of the hand without what they do to the vessel it holds: "within reach .. of the right hand (.. fingers forward-right, palm left-forward ..)", taken by the policy, brought
    the tube from 1 to 89 deg (sensitiser k 117, run6 round 1: spilled).  How far the held thing leans at each of the three ways the line counts, as it sits in the hand now; a turn about the upright does not change it."""
    if not on():
        return None
    import numpy as np

    from rua.host2 import hand_words as HW

    from . import _facts as F
    h = F.hand_of(sess, d)
    if h is None:
        return None
    q = sess.ad.observe(sess.bs)["hands"][h]["quat_xyzw"]
    a = np.asarray(F.at(sess, np.asarray(d["base"], float) + np.asarray(d["axis"], float)), float) - np.asarray(F.at(sess, d["base"]), float)
    mine = np.asarray(HW.rot([float(c) for c in q]), float).T @ (a / np.linalg.norm(a))
    v = [(F.WAY_SAY[k][h], float(np.degrees(np.arccos(np.clip((np.asarray(HW.rot_ypr(0.0, *F.WAY_PR[k][h]), float) @ mine)[2], -1.0, 1.0))))) for k, _w in F.WAYS]
    return f"As {d['n']} sits in the {h} hand now, it would lean " + ", ".join(f"{t:.0f} deg with {'the ' if w.startswith('fingers') else 'the fingers forward and '}{w}" for w, t in v) + " (a turn about the vertical does not change that)."


# ------------------------------------------------------------------ 5
NECK = re.compile(r"closes with all its digits on its (\d+) mm part")
OWN = re.compile(r"while it closes on its (\d+) mm")


def body(s: str) -> str:
    """The low line with the neck's fact behind it: "not below its top" is of the widest part."""
    n, w = (NECK.search(s), OWN.search(s)) if on() and s else (None, None)
    if not n or not w or int(w[1]) <= int(n[1]):
        return s
    a, b = s[:n.start()], s[n.start():]
    a = re.sub(r"(?<=\. )Not below its top: ", f"On its {w[1]} mm wide body not below its top: ", a)
    return re.sub(r"(?<=: )not below its top: ", f"on its {w[1]} mm wide body not below its top: ", a) + b


# ------------------------------------------------------------------ 6
def stands_in(sess, name, rim_name) -> tuple:
    """(the holder's name with that of the place, whose parts are beside it)"""
    if not on():
        return rim_name, "the rack's own parts are"
    at = None
    try:
        at = sess.inner.where(name)[1]
    except Exception:  # noqa: BLE001 - a name for the line, never the end of it
        pass
    at = at if isinstance(at, str) and re.fullmatch(r"\w+:\w+", at) and rim_name not in at else None
    return rim_name + (f" (its place: {at})" if at else ""), f"{rim_name}'s own parts are"


def thing(name: str) -> str:
    """"past L6Room_l6_room (lower, it stands in the way)": the room's own shapes by the words the other lines have for them."""
    if not on() or not str(name).startswith("L6Room"):
        return name
    from rua.host2 import one_word as OW, room_loose as RL, told_plain as TP                      # as manual.agent_facts names it in every other line
    return RL.said(name) or TP.room_part(name) or OW.room_words()


# ------------------------------------------------------------------ 7
def first_the_bracket(s: str) -> str:
    """": within reach of X (the arm's joints alone, nothing in the way counted: REST)." -> ": by the arm's joints alone, nothing in the way counted, within reach of X (REST)." """
    return re.sub(r": within reach of ([^\n]*?) \(the arm's joints alone, nothing in the way counted: ([^()\n]*)\)", r": by the arm's joints alone, nothing in the way counted, within reach of \1 (\2)", s) if on() else s


def may_lie(sess, t) -> bool:
    """Does the lab's place rule count this thing lying at the place t as well (skills/place/facts.py lying_clause, as the step's own facts say it)?  12-24: run6 k 93, a 10 mL syringe lying at prep_pad:P3
    was paid, and the [target] line said "it leans more than the 15 deg its place allows"."""
    try:
        from matterix_tasks.chemlab_embodied import rest_pose as RP

        from rua.skills import _facts as F
        from rua.skills.place.facts import lying_clause
        n = F.item(sess, sess.ctx["container"])["n"]
        return getattr(t, "item_rot_w", None) is None and lying_clause(RP, t.kind, sess.inner.scene.assets.get(n))
    except Exception:  # noqa: BLE001 - the line as before
        return False
