"""(HOST2_CAP_SHOULDER=1, default 0 = the words as before): on which part of a capped bottle the digits close, reckoned with the bottle's real outline.

What was false.  Acetanilide k 307 and 208, the litre bottle in the hood: "its thumb and a finger closing on waste_aq_recryst below its cap, a hand stands clear at: yaw_deg 0, pitch_deg 0, roll_deg 0: pinch at z 1.150".  Closed there the
thumb was on the bottle and both fingers on its cap, and the lift left it behind: 4 closings of 4.  _near_ways.on_thing reckoned the bottle as one cylinder of its greatest width up to its cap; it is 92 mm wide up to 168 mm, 37 at
its neck, its cap 42.
Checked on 255 recorded first closings of power and pinch on capped bottles (run5, the rehearsal).  Palm down, "both below the cap" said and true / said and false: one cylinder 7 / 6; the measured outline, and asked at that place
and round it (5 mm to either side, 3 mm up and down), 5 / 1.  Palm to the side 175 / 3, with the outline 175 / 2.  run5: both sides on the glass 174 of 180 picks done, one side on the cap 60 of 85.
What it does: that reckoning; a hold at which one side ends on the cap is named only where there is no other (as before) and then says so.  Facts; no judge, no motion."""
from __future__ import annotations

import os

ENV, SAME_MM = "HOST2_CAP_SHOULDER", 2.0


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def steps(prof, cap_mm, step_mm) -> tuple:
    """((radius, from, to) in mm over the foot, ..) up to the cap's lower edge: neighbours within SAME_MM of one width are one step, as wide as the widest of them.  Pure."""
    out, last = [], next((w for _s, w in prof if w > 0.0), 0.0)
    for s, w in prof:
        w = last = w if w > 0.0 else last                        # rays that miss at one height: the width below it, not "nothing there"
        a, b, w = 1e3 * s - 0.5 * step_mm, min(1e3 * s + 0.5 * step_mm, cap_mm), 1e3 * w
        if a >= cap_mm or w <= 0.0:
            continue
        if out and max(out[-1][3], w) - min(out[-1][4], w) <= SAME_MM:
            out[-1][2], out[-1][3], out[-1][4] = b, max(out[-1][3], w), min(out[-1][4], w)
        else:
            out.append([0.0, a if out else 0.0, b, w, w])
    return tuple((round(0.5 * hi, 1), round(a, 1), round(b, 1)) for _r, a, b, hi, _lo in out)


def outline(sess, d, cap_mm) -> tuple | None:
    """The bottle's outline, measured on it once (_widths.measure: rays); None: off, or it could not be measured (then it is one cylinder, as before)."""
    if not on():
        return None
    kept = sess.__dict__.setdefault("_shoulder", {})
    if d["n"] not in kept:
        from . import _widths as WD

        kept[d["n"]] = None
        try:
            prof = WD.measure(sess, d) or []
            if prof and abs(max(w for _s, w in prof) - 2.0 * float(d["r"])) < 0.006:
                kept[d["n"]] = steps(prof, float(cap_mm), 1e3 * WD.STEP_M) or None
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] shoulder: not measured: {exc!r}"[:300], flush=True)
    return kept[d["n"]]


def on_cap(cid, hands) -> str:
    """hands: {hand: [(way as calls have it, both sides on the glass: True, False, None, or "may": there yes, 5 mm beside it no)]} of the holds a line names."""
    v = [ok for ways in hands.values() for _w, ok in ways]
    if not on() or not any(ok is False or ok == "may" for ok in v):
        return ""
    say = lambda ok: f"one side of the closing hand {'may end' if ok == 'may' else 'ends'} on the cap of {cid}, not on {cid}"      # noqa: E731 -
    if all(ok is False for ok in v) or all(ok == "may" for ok in v):
        many = len({w for ways in hands.values() for w, _ok in ways}) > 1
        return f" {'In each of these' if many else 'There'} {say(v[0])}."
    L = [(ok, list(dict.fromkeys(w for ways in hands.values() for w, k in ways if k is ok or (ok == "may" and k == "may")))) for ok in (False, "may")]
    return "".join(f" With {' and with '.join(w)} {say(ok)}." for ok, w in L if w)
