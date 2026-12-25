"""A closed vessel gives and takes nothing (HOST2_POUR_CLOSED=1).  The liquid of a pour is reckoned from the source's tilt and the place of its lip (judge.PourWatch, chemlab_embodied/pour_check.py) and no line of it
asked for a cap: a pour with both caps on was judged OK, 22.6 of 22.6 mL (by hand; the 256 pours of run2, run3 and the exams all began with both vessels open).
Closed = the cap is on its thread (the scene's ScrewCap); a closure without a thread (a lid, a stopper with its own body): it lies over the mouth.  Taken off while the vessel is tilted, what lies above the lip leaves then."""
from __future__ import annotations

import os

FAR_M = 10.0                           # a closed receiver's opening is put this far up for the reckoning: what leaves the source lands beside it


def on() -> bool:
    return os.environ.get("HOST2_POUR_CLOSED", "0") == "1"


def closed(inner, n) -> bool:
    """n: the vessel's name in the scene."""
    if not on():
        return False
    try:
        c = inner.cap_on(n)
        if c is not None:
            return bool(c)
        if f"{n}_cap" not in inner.env.scene.keys():
            return False
        from rua.skills.uncap.judge import cap_on_mouth

        return cap_on_mouth(inner, n) is True
    except Exception:  # noqa: BLE001 - a scene that cannot say: as before
        return False


def of(sess) -> dict:
    """{"src", "to"}: is the source, is the receiver of the open pour closed now."""
    w = (getattr(sess, "ctx", None) or {}).get("pour_watch")
    return {} if w is None or not on() else {"src": closed(sess.inner, w.src), "to": closed(sess.inner, w.tgt)}


def words(d, src, to) -> str:
    """'the cap of X is on: nothing leaves it at any tilt' for the [target] line, or ''."""
    s = [f"the cap of {src} is on: nothing leaves it at any tilt"] if d.get("src") else []
    return "; ".join(s + ([f"the cap of {to} is on: nothing gets into it"] if d.get("to") else []))
