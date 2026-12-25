"""HOST2_HANGS_FACT=1 (default 0): behind a pick's lowest heights, how things of this size hung in the fingers after this hand had lifted them, by the shape that held them.

Why: tubes and vials are named with both tip and nip and the policy takes them in either (15 mL tubes: 81 picks in nip, 70 in tip in run6), and both picks are paid alike.  In the next step what hangs in nip is lost:
24 steps that had both, own holds only, things 80 mm tall and taller: nip 19 of 130 lost on the way and 90 of 130 placed, tip 3 of 150 and 140 of 150; run5 and run6 each show it.
What is told is how they hung, not what became of them: a fact of the hand (the counts stand with the body), no order, no advice, no judge."""
from __future__ import annotations

import importlib
import os


def on() -> bool:
    return os.environ.get("HOST2_HANGS_FACT", "0") == "1"


def line(sess, d, s) -> str:
    """The sentence, or "": not a pick, a thing in a hand, one that leans, a flat one, a size without a record, a body without records, a line that does not name both shapes."""
    if (getattr(sess, "step", None) or {}).get("verb_class") != "pick" or d.get("held") or not d.get("r") or float(d.get("tilt") or 0.0) >= 20.0 or (d.get("spec") or {}).get("footprint_m"):
        return ""
    from . import _terms as TM

    try:
        H = importlib.import_module(f"rua.bodies.{TM.body_of(sess)}.hangs")
    except ImportError:
        return ""
    got = H.of(2e3 * float(d["r"]), 1e3 * float(d.get("h") or 0.0))
    if got is None or any(f"{k} " not in s for k in got[1]):
        return ""
    return (f" {got[0][0].upper()}{got[0][1:]} hung {H.OFF_DEG} deg or more off upright in the fingers after earlier lifts of this hand: " + ", ".join(f"held in {k} {a} of {n}" for k, (a, n) in got[1].items()) + ".")


def behind(sess, cid, d, s) -> str | None:
    """_facts.low_line's line with the sentence behind it; as it was otherwise."""
    if not s:
        return s
    try:
        return s + line(sess, d, s)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] hangs: not asked: {exc!r}"[:300], flush=True)
        return s
