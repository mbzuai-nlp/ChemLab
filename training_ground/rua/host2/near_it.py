"""HOST2_NEAR_SAID=1 (default 0; read by the host, which words it; the driver prints what it is given).

Of run6's 1016 lost tries 121 knocked over a NEIGHBOUR.  Nothing said beforehand that it stood there: "went around X" is said where the straight way is blocked, and what stands a few mm beside the hand, or beside the
thing in it, when a call has ended is named nowhere (217 answers with "was knocked over": 144 "reached").  Now the state line of a hand names the loose things within NEAR_MM of it: how many mm, and from
which part of the hand or from what it holds.  A fact of where the hand is now; not where to go, no judge."""
from __future__ import annotations

import importlib
import os

NEAR_MM, SAID = 30, 2


def on() -> bool:
    return os.environ.get("HOST2_NEAR_SAID", "0") == "1"


def of(sess, hand, v) -> str:
    """', within 30 mm of the hand or of what it holds: vial_2ml_4 (about 6 mm from tool_pipette10_storage), vial_2ml_3 (about 22 mm from its wrist)'; '' where nothing is, or the body does not say."""
    if not on():
        return ""
    from rua.skills import _terms as TM

    try:
        rows = importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.near_it").things(sess.bs, hand, 1e-3 * NEAR_MM)
    except ImportError:                                               # a body that does not say
        return ""
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a state
        print(f"[rua] near_it: not asked: {exc!r}"[:300], flush=True)
        return ""
    mine = {str(v.get(k) or "") for k in ("holding", "gripped", "at_grip")} - {""}       # what is in the hand or between its digits is no neighbour, nor its cap
    mine |= {f"{n}_cap" for n in mine} | {n.removesuffix("_cap") for n in mine}
    return words([r for r in rows or [] if r[2] not in mine], v.get("holding") or v.get("gripped"))


def part(link, held) -> str:
    from rua.host2 import told_plain as TP

    link = str(link)
    if link.startswith("held "):
        return link[5:]
    side, _, rest = link.partition("_")
    if "wrist" in link:
        return "its wrist"
    if rest.startswith("hand_palm"):
        return "its palm"
    w = TP.digit(side, rest)
    w = w.replace(f"the {side} ", "its ") if w else f"its {rest.replace('_', ' ').removesuffix(' link')}"
    return w if w.startswith(("its ", "the ")) else "the " + w


def words(rows, held=None) -> str:
    if not rows:
        return ""
    more = len(rows) - SAID
    of_ = "the hand or of what it holds" if held else "the hand"             # "holding tool_pipette10, within 30 mm of it" read as the pipette; and the balls bulge, so a number is the least it can be
    return (f", within {NEAR_MM} mm of {of_}: " + ", ".join(f"{n} ({'touching or nearly so:' if m < 0.002 else f'about {1e3 * m:.0f} mm from'} {part(l, held)})" for m, l, n in rows[:SAID])
            + (f" and {more} more" if more > 0 else ""))
