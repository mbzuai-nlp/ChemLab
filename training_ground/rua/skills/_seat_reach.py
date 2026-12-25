"""HOST2_SEAT_REACH=1 (default 0): the [target] line of a held thing near its place says from how near the instrument itself takes hold of it there.

Why.  The line gave the distance from the place beside what the lab's judge asks ("13 mm (asked: at most 25) above its place"); the GC's vial seat takes hold from 10 mm, its rim is 13 mm up.  run4,
2 mL vials measured in the hand before the opening: at most 10 mm over the seat 20 of 20 stood, at 10 to 15 mm 3 of 37.  Where HOST2_TRUE_SEATS=1 has made the judge's number the seat's own, the
line has it already and nothing is said twice; left are seats whose told number is wider than their reach (the gas sorption analyser's ports: 40 and 25 mm told, 5 mm beside the axis, by the top).
The numbers are read where the lab's seating reads them (place/facts.py seat_of: SlotAttach; host2/cell_fit.py seat_now: the holder of hanging things), none stands here.  A fact, no judge, no advice."""
from __future__ import annotations

import math
import os

ENV = "HOST2_SEAT_REACH"
OWN_POINT_M, UPRIGHT = 0.002, 0.98        # the seat's own point apart from the place's by more than this is named (as the first message's line does); a slot that slants has no "in height"
PORT_M = 0.06                             # the port that belongs to a place: as skills/_cell_port.py takes it


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def add(sess, d, n, t) -> None:
    """d["place"]["reach"] for the thing n in a hand, near target t: {"side", "up" (mm), "deg"[, "at": the seat's own point]} or, for a port that takes it by its top, {"top": True, "side",
    "down", "up", "deg", "at", "now": [mm beside the axis, mm over the point]}; no key: no such seat, or the line has these numbers already."""
    p = d.get("place")
    from rua.skills import _hang_reach as HR                                   # HOST2_HANG_REACH, default 0: the Ignite's two tube clips

    if HR.on() and p and (d.get("hand") or HR.after()) and (r := HR.reach(sess, d, t)):
        if not d.get("hand"):
            r["holds"] = HR.holds(sess.inner, n)
        p["reach"] = r
        return
    if not (on() and p and d.get("hand")) or p.get("clip") or getattr(getattr(sess, "tongs", None), "TX", None) is not None:
        return
    r = _port(sess, d, n, t) or _seat(sess, p, n, t)
    if r:
        p["reach"] = r


def _seat(sess, p, n, t):
    from rua.host2 import xrd_stage as XG
    from rua.skills import _facts as F
    from rua.skills.place.facts import rest_axis, seat_of

    ax = rest_axis(t)
    if (ax is not None and ax[2] < UPRIGHT) or (XG.on() and XG.is_stage(getattr(t, "world_loc", None) or {})):      # (the stage's clip has its own words)
        return None
    q = seat_of(sess.inner, n, t)
    if q is None:
        return None
    r, tol = {"side": 1e3 * q["across"], "up": 1e3 * q["along"], "deg": q["deg"]}, p.get("tol_mm")
    if q["off"] >= OWN_POINT_M:
        r["at"] = F.at(sess, q["at"])
    elif tol and tol[0] <= r["side"] + 0.5 and tol[1] <= r["up"] + 0.5:
        return None
    return r


def _port(sess, d, n, t):
    from rua.host2 import cell_fit as CF
    from rua.skills import _facts as F

    if (getattr(t, "world_loc", None) or {}).get("instrument") != CF.IID:
        return None
    info, it = CF.seat_now(n, sess.inner), F.item(sess, d["name"])
    if not info or not info["seats"] or not it:
        return None
    h, rest = float(it["h"]), [float(c) for c in t.rest_w]
    s = min(info["seats"], key=lambda s: math.dist([a - h * b for a, b in zip(s["point"], s["up"])], rest))
    if math.dist([a - h * b for a, b in zip(s["point"], s["up"])], rest) > PORT_M:
        return None
    v = [float(a) - float(b) for a, b in zip(it["top"], s["point"])]
    over = sum(a * b for a, b in zip(v, s["up"]))
    return {"top": True, "in_hand": CF.on(), "side": 1e3 * s["across_m"], "down": 1e3 * s["down_m"], "up": 1e3 * s["up_m"], "deg": float(s["tilt_deg"]), "at": F.at(sess, s["point"]),
            "now": [1e3 * math.sqrt(max(0.0, sum(c * c for c in v) - over * over)), 1e3 * over]}


def text(d) -> str:
    """The words behind the distance from the place; "" away from it (as " (asked: at most ..)": nearer than three times what the place allows)."""
    from rua.skills._now import num, xyz

    p = d["place"]
    r, tol = p["reach"], p.get("tol_mm") or [40.0, 25.0]
    if max(p["side_mm"] / max(tol[0], 1.0), abs(p["up_mm"]) / max(tol[1], 1.0)) > 3.0:
        return ""
    if r.get("holds"):                                                        # HOST2_CLIP_AFTER: in no hand, and the clip has it
        return f"; the {r.get('what', 'port')} holds it"
    if r.get("top"):
        a, b = r["now"]
        no = f"; the {r.get('what', 'port')} does not hold it now" if r.get("holds") is False else ""
        return (no + f"; the {r.get('what', 'port')} takes hold of it by its top alone{'' if r.get('in_hand') else ', once no hand holds it'}: at most {num(r['side'])} mm beside the {r.get('what', 'port')}'s axis, {num(r['down'])} mm under or {num(r['up'])} mm over "
                f"{xyz(r['at'])}, tilted less than {r['deg']:.0f} deg; its top is {num(a)} mm beside and {num(abs(b))} mm {'over' if b >= 0 else 'under'} that now")
    return f"; once the hand lets go the instrument takes hold of it from at most {num(r['side'])} mm sideways, {num(r['up'])} mm in height and {r['deg']:.0f} deg of {xyz(r['at']) if r.get('at') else 'that place'}"
