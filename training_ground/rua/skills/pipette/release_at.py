"""HOST2_RELEASE_AT (from the count of run6; default 0 = as before): in one block of calls a load is let out only where the lab would take it.

Of 52 loads let out in the same block as the move before them 19 were lost, of 156 let out in a block of their own 11: written in one block the release is on its way before anybody reads where the tip
ended.  HOST2_STOP_RELEASE holds it back when the hand ended more than 12 mm from its goal; the openings take the tip 3 to 7 mm beside their middle.  Here: after each call of a block the scene's own check of the
place, the one the [target] line tells behind every block ("not in the release place: 4.5 mm beside the middle of its opening (3 at most)"), goes with the call's outcome when it says no; the driver then
does not run a release behind it in that block and says why.  A block of its own runs it as asked, as before.  No motion, no judge, nothing told that the line does not tell."""
from __future__ import annotations

import os


def on() -> bool:
    return os.environ.get("HOST2_RELEASE_AT", "0") == "1"


def look(sess) -> dict | None:
    """{hand, why} of a loaded pipette in a hand whose tip's end is not in its release place as it stands now; None: it is, or there is nothing to let out."""
    tu = getattr(sess, "tooluse", None)
    if getattr(tu, "verb", None) != "pipette" or getattr(tu, "error", None) or not getattr(tu, "loaded", False):
        return None
    try:
        from rua.skills.pipette.plunger import with_it       # held, or gripped while the glass still carries it: the hands in which the lab counts it

        h = next(iter(with_it(sess, tu.name)), None)
        ph = tu.phase(int(tu.done_strokes), "release") if h else None
        if ph is None:
            return None
        from rua.skills import _tool_words as TW

        o = TW.off_now(tu, ph, "release", "the tip's end")
        return None if o["ok"] else {"hand": h, "why": o.get("fallen") or ", ".join(o.get("why") or ()) or "not there"}
    except Exception as exc:  # noqa: BLE001 - a scene that cannot say: as before, but it is written down
        print(f"[release_at] {type(exc).__name__}: {exc}"[:200], flush=True)
        return None
