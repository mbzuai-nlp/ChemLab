"""HOST2_HELD_UP=1 (default 0 = the asset's own point): the place on a pipette at which the text says it is held is one at which no finger comes to rest on the stand.

A pipette stands in its stand and the text names "its held place (the point of it that a hand is planned to hold)", one fixed point of the asset: 323 mm over the tip of a 10 mL pipette, 50 mm over the plate
that carries it.  The lower finger of a pinch hangs 46 mm under its grip point, so 4 mm are left, and a hand stands within about as much of where it was sent.  Seen in the room (12-24, lab 4's stand, 23:00
to 23:10): with the grip point 4 mm under the named place the middle finger rests on the plate and not on the handle (0 N, its pad 17 mm in front of it) in 3 of 3 takes; thumb and index finger alone hold the
handle, and the pipette swings between them, 12 to 23 deg, as soon as it leaves the stand.  run6's policy goes to the named place itself in 84 of its 90 grips of a 10 mL pipette; 21 of these 84 gave way by
10 mm and more in the first move.

Here the named point is raised along the tool, in steps, until a pinch there has room round the handle and still has it SLACK_M lower: the body's own look at its hand in the room as it is
(HandBody.openings).  Where a hand has that at the asset's point, or at no height asked, the asset's point stays.  Asked once a verb, before the first line; told while the tool stands where it stood then.
Only words: no judge reads it, a hand may take the tool anywhere, nothing moves."""
from __future__ import annotations

import os
import time

import numpy as np

SETTING = "HOST2_HELD_UP"
UP_M = (0.0, 0.004, 0.008, 0.012, 0.016, 0.020)      # (from 20 mm on the 1 mL, 32 on the 10 mL pipette it is past what counts as the part of the tool a hand can hold: skills/pipette/reward.py HOLD_TO)
SLACK_M = 0.020                  # how much lower the hand still has room (played: raised by 12 to 17 mm)
OPEN_MM = (40,)                  # the pinch just wider than the handle: the fingers nearly as they stand when it is closed
SAME_M = 0.015                   # the tool still stands where it stood when this was asked


def on() -> bool:
    return (os.environ.get(SETTING) or "0") not in ("0", "")


def rise(clear, sides) -> dict:
    """Pure.  clear(side, up) -> True / False / None (the arm does not get there) -> {side: the least rise at which the hand has room, there and SLACK_M lower}; a side with none is left out."""
    out = {}
    for side in sides:
        for up in UP_M:
            if clear(side, up) and clear(side, round(up - SLACK_M, 4)):
                out[side] = up
                break
    return out


def looks(sess, grip, tip):
    """clear() of rise(): the pinch with its grip point `up` over the held place, fingers forward and level, the palm to the robot's middle, against the room as it is."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    C, pts, u = F.closing(sess), F.shape_points(sess)["pinch"], np.asarray(grip, float) - np.asarray(tip, float)
    u, known = u / np.linalg.norm(u), {}

    def clear(side, up):
        if (side, up) not in known:
            q = HW.orientation({"fingers": "forward", "palm": "left" if side == "right" else "right"}, [0.0, 0.0, 0.0, 1.0])
            xyz = HW.shift([float(c) for c in F.at(sess, np.asarray(grip, float) + up * u)], q, C.of_hand(pts, side), -1.0)
            r = sess.ad.openings(sess.bs, side, {"pinch": (xyz, HW.rot(q))}, {"pinch": OPEN_MM})
            if r is None:
                raise LookupError("this body does not say where its hand has room")
            known[side, up] = bool(r["pinch"]) if "pinch" in r else None
        return known[side, up]
    return clear


def point(sess, tu, grip, tip, axis, h=None):
    """The held place the text names (env frame): grip, or higher on the handle.  h: the hand that holds the tool (then nothing is asked: the text has that hand's own place)."""
    if not on() or getattr(tu, "verb", None) != "pipette" or not isinstance(getattr(sess, "reward_mem", None), dict):
        return grip
    was, g, w = sess.reward_mem.get("held_up"), np.asarray([float(c) for c in grip], float), np.asarray([float(c) for c in tip], float)
    if was is None or was["tool"] != tu.name:
        if h is not None or not getattr(tu, "docked0", False) or float(axis[2]) < 0.98:
            return grip                                        # not before the tool stands there
        t0, was = time.perf_counter(), {"tool": tu.name, "at": g.tolist(), "up_m": 0.0}
        try:
            was["sides"] = rise(looks(sess, g, w), ("right", "left"))
            was["up_m"] = max(was["sides"].values(), default=0.0)
        except Exception as exc:  # noqa: BLE001 - a point for a line, never the end of a verb's opening
            was["error"] = f"{type(exc).__name__}: {exc}"[:200]
            print(f"[held_up] {was['error']}", flush=True)
        was["s"] = round(time.perf_counter() - t0, 2)
        sess.reward_mem["held_up"] = was
    if not was["up_m"] or float(np.linalg.norm(g - np.asarray(was["at"], float))) > SAME_M:
        return grip
    out = g + (g - w) / np.linalg.norm(g - w) * was["up_m"]
    return out if isinstance(grip, np.ndarray) else type(grip)(float(c) for c in out)
