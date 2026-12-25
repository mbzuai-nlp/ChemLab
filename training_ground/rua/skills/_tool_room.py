"""Has the hand that holds a tool upright room where the tool's end is over a vessel's mouth?  Said before the grip, while it can still be chosen how high on the tool it is taken
(HOST2_TIP_HAND_AT=1, default 0; facts only).

Under a fume hood's front a 10 mL pipette held at its held place, 323 mm over its tip, puts the hand higher than the front's lower edge as soon as the tip is over a bottle: the trained model
took it there and was refused for 24 turns (exam of 12-23, ester step 14); 53 of the 101 stopped or refused moves to a place over a mouth in run2 met that front.  The body answers with its own links
against the room as they stand (bodies.py openings); nothing moves."""
from __future__ import annotations

import os

import numpy as np

STEP_M, HALF_HAND_M = 0.02, 0.01                   # looked at every so much lower, as long as the grip point is this far above the handle's lower end
TURNS = (30, -30, 60, -60, 90, -90)
OPEN_MM = (40,)                                    # the pinch as narrow as it is tried elsewhere: a hand that holds is narrower still


def on() -> bool:
    return (os.environ.get("HOST2_TIP_HAND_AT") or "0") not in ("0", "")


def at_stand() -> bool:
    """HOST2_GRIP_AT_STAND=1 (default 0): a lower place on the handle is told as one to hold it by only when the hand has room there at the stand too, where the grip is made.
    Lab 1's fume hood was told "at most 303 mm above the tip's end (z 1.295 while it is in its stand)"; by hand the middle finger met the stand there with 14 and 19 N, 2 of 2."""
    return os.environ.get("HOST2_GRIP_AT_STAND", "0") == "1"


def handle_low(tool_) -> float | None:
    """How low on the tool a hand still holds it by its handle: the grip point's height over the tool's end (m).  On a real pipette the thumb works the plunger on top of the handle: a hand on
    the bare shaft cannot, so a lower place there is not named (the lab's own rule takes any grip)."""
    p = ((getattr(tool_, "spec", None) or {}).get("parts") or {}).get("handle")
    if p is None:
        return None
    kind, c, s = p
    return float(c[2]) - 0.5 * (float(s[1]) if kind == "cyl" else float(s[2])) + HALF_HAND_M


def over_line(sess, long_m, over, end, tip_z, low_m=None, tip=None) -> str | None:
    """over: [(vessel, the held place of the upright tool with its end over that mouth (world))]; long_m: from the tool's end to its held place; tip_z: the tool's end where it stands now (action frame);
    low_m: handle_low(); tip: the tool's end in its stand, all three numbers (read with HOST2_GRIP_AT_STAND alone).
    None: room everywhere, or a body that does not say."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    if C is None or not pts or not hasattr(sess.ad, "openings"):
        return None
    said = []
    for cid, p_w in over:
        r = F.reach_ways(sess, p_w)
        p = np.asarray(F.at(sess, p_w), float)
        for h in (r[0] if r else ()):
            palm = "left" if h == "right" else "right"
            if not any(f"palm {palm}" in w for w in r[0][h]):
                continue
            q0 = HW.orientation({"fingers": "forward", "palm": palm}, [0.0, 0.0, 0.0, 1.0])

            def room(z, turn=0.0, p=p):
                q = HW.quat(HW.mat(HW.rot_ypr(float(turn), 0.0, 0.0), HW.rot(q0)))
                o = sess.ad.openings(sess.bs, h, {"pinch": (HW.shift([float(p[0]), float(p[1]), float(z)], q, C.of_hand(pts["pinch"], h), -1.0), HW.rot(q))}, {"pinch": OPEN_MM})
                return None if o is None else bool(o.get("pinch"))
            a = room(p[2])
            if a is None:
                return None
            if a:
                continue
            lows, stand = [] if low_m is None else [s for s in np.arange(STEP_M, long_m - low_m + 1e-6, STEP_M)], tip if at_stand() else None
            low = next((s for s in lows if room(p[2] - s) and (stand is None or room(stand[2] + long_m - s, p=stand) is not False)), None)
            shut = stand is not None and low is None and next((s for s in lows if room(p[2] - s)), None)          # room over the opening, none where the grip is made
            t = next((t for t in TURNS if room(p[2], t)), None)
            s = f"over {cid} the {h} hand (fingers forward with palm {palm}) has no room at the held place, {1e3 * long_m:.0f} mm above {end}"
            w = ([f"when it holds the tool at most {1e3 * (long_m - low):.0f} mm above {end}" + (f" (z {tip_z + long_m - low:.3f} while it is in its stand)" if tip_z is not None else "")] if low is not None else [])
            w += [f"at the held place, turned {abs(t)} deg about the upright to the {'left' if t > 0 else 'right'}"] if t is not None else []
            if shut:
                w += [f"when it holds the tool at most {1e3 * (long_m - shut):.0f} mm above {end}, but so low the hand has no room at the tool's stand"]
            said.append(s + ("; there is room " + ", or ".join(w) if w else "; neither lower on its handle nor turned about the upright"))
    return f"Room for the hand with {end} over an opening, 10 mm above the rim, the tool upright: " + "; ".join(said) + "." if said else None
