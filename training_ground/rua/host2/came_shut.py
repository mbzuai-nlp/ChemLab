"""HOST2_CAME_SHUT=1 (default 0): a closing that ended on nothing also says how far the hand was open when the call began, if that was hardly at all.

What was missing.  A hand that was never opened again after its last closing is sent to a thing and "closed" once more: the fingers do not move, or the shut hand pushes the thing ahead of it.  The answer was
"reached: closed to its end, nothing between its fingers; opening 27 mm; holding nothing", word for word that of an open hand that closed beside the thing.  run4, rounds 1 to 11, all labs: 643 of 11,049
closings, in 292 of 3,318 tries; two or more in 148 of them, 27 of these done.  Slot 17 k 229: grip lost after 252 deg, then ten closings of a hand open 27 mm at a cap of 42 mm.
It is measured (the state before the call), and it says nothing about what to do."""
from __future__ import annotations

import os

ENV = "HOST2_CAME_SHUT"
SHUT_M = 0.045            # ours: the narrowest open shape (nip) opens to 46 mm; shut, a hand is open 6 (nip) to 32 mm (power)


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def words(action: dict, out: dict, before: dict | None) -> str:
    """The end of the answer's line, or ''."""
    if not on() or action.get("control") != "hand" or action.get("value") != -1 or out.get("status") != "reached" or out.get("holding") or out.get("between") or out.get("not_closed"):
        return ""
    if any((out.get("fingers_stopped") or {}).values()):
        return ""
    h = ((before or {}).get("hands") or {}).get(action.get("hand")) or {}
    o = h.get("opening_m")
    if o is None or float(o) > SHUT_M or h.get("holding") or h.get("gripped"):
        return ""
    return f"; the hand was shut already when this call began (open {1e3 * float(o):.0f} mm)"
