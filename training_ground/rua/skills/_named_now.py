"""(15:28: do the told line and the judge read the same thing?): HOST2_NAMED_NOW=1; default 0 = as before.

An uncap or a recap asks that the container still stands at the place where it stood, as the lab names places: a shift that leaves it at the same name is no fault, another name or none is
(rua/skills/uncap/judge.py _container_kept).  The line named the millimetres, and up to the limit "(up to 32 mm is no fault)"; over it that remark went away and nothing came in its stead: "stands upright
beside hood_pad:P4 (63 mm from its centre), 50 mm from where it stood".  Of the 20 tries that ended so in run5 (16) and run6 (4, to round 4) 17 had no word of a limit in their last line, 10 of these 17 called
done(); the other 3 leaned 22 to 24 deg and read "14 mm from where it stood (up to 52 mm is no fault)".  A bottle on ws_weigh:P1 is bench_shelf:T1-02 after 30 mm; what leans 15 deg or more has no name of a
place in the lab at all.  Now the line says what the judge read: "; the lab names hood_pad:P4 for it now, it stood at hood_pad:P3".  Said only while that is so and nothing holds it; what follows from it is in the step's own rule, as before.  Read on the host only.

17:25, the other half: the name is the SAME and the line reads as if it were not: "stands upright beside hood_pad:P1 (54 mm from its centre), 40 mm from where it stood (up to 49 mm is no fault)", or the
millimetres are over that limit and nothing is said.  run5 and run6 (to round 5): 75 uncaps and recaps stood done like that; 4 of them were lost afterwards, all 4 because the model carried or pushed the
bottle back to its pad "to avoid CONTAINER_MOVED" (run5 slots 52, 53, 56, run6 slot 60), 10 of the other 831.  Now: "; the lab still names hood_pad:P1 for it"."""
from __future__ import annotations

import os

ENV = "HOST2_NAMED_NOW"
TOLD_MM = 2.0                   # _now.MOVED_MM: from here on the line says how far it stands from where it stood
LEAN_DEG = 15.0                 # matterix_tasks chemlab_embodied/executor.py where(): a thing that leans this much is at no place


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def name(loc) -> str:
    return ":".join(str(loc[k]) for k in ("place", "instrument", "rack", "position", "slot", "well") if loc.get(k) is not None) if isinstance(loc, dict) else ""


def of(sess, r, thing):
    """[the name now, the name at the start] of a container that the judge's own reading r finds at another place than at the step's start; [the name] when it is the same one and the
    line does not make that clear; None: at the same and clear, in a hand, or fallen over."""
    if not on() or not isinstance(r, dict) or r.get("container_moved") not in (True, False) or r.get("container_held") or thing.get("held") or thing.get("hand") or float(thing.get("tilt") or 0.0) > 30.0:
        return None
    was = name((sess.ctx or {}).get("where0"))
    if r["container_moved"] is False:
        return [was] if was and name(r.get("container_where")) == was and unclear(thing) else None
    return [name(r.get("container_where")), was, float(thing.get("tilt") or 0.0) >= LEAN_DEG] if was else None


def unclear(thing) -> bool:
    """moved so far that the line tells it, and told as beside its place, or farther than the line's own limit (or with none known)"""
    mm, ok = float(thing.get("side_mm") or 0.0), thing.get("shift_ok_mm")
    return mm >= TOLD_MM and (str(thing.get("on") or "").startswith("beside ") or ok is None or mm > ok)


def text(d) -> str:
    q = d.get("named")
    if not q:
        return ""
    if len(q) == 1:
        return f"; the lab still names {q[0]} for it"
    if q[0]:
        return f"; the lab names {q[0]} for it now, it stood at {q[1]}"
    return f"; the lab names no place for it now{f' (only for what leans less than {LEAN_DEG:.0f} deg)' if q[2] else ''}, it stood at {q[1]}"
