"""HOST2_HOLD_WHY=1 (default 0; needs HOST2_HELD_STEADY=1): a thing the fingers grip that the step does not count as in the hand: the line says what was measured in that last 0.5 s.

"gripped by the left hand, not in it as this step counts it (last 0.5 s), 73 mm above where it stood" names nothing when nothing touches the thing at that very moment (HOST2_HELD_ALONE's "still touches"
speaks of now).  run3 and run4: 143 of 1,375 picks had such a line, 19 ended so, 15 of them by done(): "the tube is held 73 mm above its base, all that touches it. The step is complete."  (run4 slot 46
k 276: its foot was still in the rack's bore.)  The shares of the three readings (_in_hand.HoldWatch: gripped, carried, nothing else on it) are there all the time.  No advice, and the rule is the rule text's."""
from __future__ import annotations

import os

ENV = "HOST2_HOLD_WHY"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def of(sess, w, called=str) -> dict | None:
    """What kept the watch w from counting the thing as carried: {"grips"|"bears"|"free": share of the readings}, "low": it has not left its place, "end": no hand on it at the end, "by": names."""
    if not on() or w is None or not getattr(w, "rows", None) or w.carried():
        return None
    n, out = len(w.rows), {}
    for key, i in (("grips", 1), ("bears", 2)):
        if not w._mostly(i):
            out[key] = sum(bool(r[i]) for r in w.rows) / n
    if w.touched():
        out["free"] = sum(bool(r[3]) for r in w.rows) / n
        try:
            from rua.skills import _in_hand as IH

            out["by"] = list(dict.fromkeys(called(k) for k in IH.beside(sess, w.n, [0.0, 0.0, 1.0], less_m=-0.001, by_m=0.0)))[:2]      # nothing pushes on it now: what its outline, 1 mm larger, meets
        except Exception:  # noqa: BLE001 - said without the name
            out["by"] = []
    if not (w.had or w._clear()):
        out["low"] = True
    if w.at_end and not w._kept():
        out["end"] = True
    return out or None


def words(d) -> str:
    """'; in that 0.5 s holder_hood_nmr_clean touched it 70 % of the time'"""
    if not d:
        return ""
    p = lambda x: f"{100 * x:.0f} % of the time"  # noqa: E731
    s = []
    if "grips" in d:
        s.append(f"a hand gripped it {p(d['grips'])}")
    if "bears" in d:
        s.append(f"the hand that grips it carried more than half of its weight {p(d['bears'])}")
    if "free" in d:
        s.append(f"{' or '.join(d.get('by') or []) or 'something beside the hand'} touched it {p(1.0 - d['free'])}")
    t = ("; in that 0.5 s " + " and ".join(s)) if s else ""
    if d.get("low"):
        t += "; its lowest point is less than 5 mm off the place it stood at, or has less than 5 mm of air under it"
    if d.get("end"):
        t += "; at the end of it no hand gripped it"
    return t
