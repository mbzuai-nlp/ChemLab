"""HOST2_UPRIGHT_FINE=1 (default 0): the turn of the hand that sets a held thing upright is reckoned from the thing's foot and top as they are, not from the two rounded to whole millimetres.

Why: over a height h one rounded millimetre is atan(1 mm / h): 27 deg for the X-ray holder (2 mm), 6 for a weighing boat (9 mm), 3 for a loose cap (17 mm), under 1 for a bottle.  Seen 12-24 23:01, copper
oxide k 106 by hand: the holder 6 deg off level, the line said "upright, once the left hand is at .., yaw_deg -78, pitch_deg 22, roll_deg 29"; turned so it was 20 deg off; -87, 25, 7 was level and went
into the clip.  Reckoned again: rounded points give [-78, 22, 29], the unrounded ones [-87.0, 24.8, 7.2].  Only the numbers change, in whole degrees as before; no word."""
from __future__ import annotations

import os

ENV = "HOST2_UPRIGHT_FINE"


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def ends(sess, base_w, top_w):
    """(foot, top) of the thing in the action frame, not rounded; None: switched off, or it cannot be measured (then the points as before)."""
    if not on():
        return None
    try:
        from . import _tenths as TE

        return TE.fine(sess, base_w), TE.fine(sess, top_w)
    except Exception as exc:  # noqa: BLE001 - the numbers as before
        print(f"[rua] upright_fine: not measured: {exc!r}"[:200], flush=True)
        return None
