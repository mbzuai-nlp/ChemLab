"""HOST2_NO_ROOM_WHY=1 (default 0; needs HOST2_SHAPE_KEEPS_PLACE=1): a closing refused with "the hand has no room at [..] in the shape tip, however far open" says what stands in the way there
and, of a pick, from which height straight above that place the same hand, turned so, has room.

Why.  Run4, lab 5, to round 19: 89 closings were refused so while the hand stood below the lowest height the start names for that turn and shape; the next move went lower 18 times and to the same height
12 times, higher 21, turned otherwise 31.  "The hand can't fit round the cap here, I lower the grip point" (slot 60 k 243: 1.010, 0.995, 0.990 for a shape that has room from 1.018 on: the palm was in the
pad below).  The refused move says such things ("the right hand palm would be 6 mm inside hood_pad:P1"), the refused closing did not.
Measured by the looks that are there: HandBody.stands_so (the whole robot, as move() looks) and stand_look (one picture of the room, the hand alone at many places).  Nothing moves; about 1 s, only at a refusal.
Facts only: no way is recommended.  A body without these looks: as before."""
from __future__ import annotations

import os

ENV, STEP_M, UP_M, FREE_M = "HOST2_NO_ROOM_WHY", 0.002, 0.060, 0.004


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def opening(tried, wide_m) -> int:
    """The least of the openings tried (mm) that goes round the thing with a little air; none does: the widest."""
    fit = [mm for mm in tried if 1e-3 * mm >= wide_m + FREE_M]
    return min(fit) if fit else max(tried)


def of(sess, h, S, raw, R, p, tried, wide_m) -> dict | None:
    """What the refused closing of hand h in shape S found: {"open_mm", "part", "thing", "mm"} and "up_z", the height of the grip point (now asked: p) from which on straight above there is room; "ends": what a
    finger closes on at that height instead of the thing's own side."""
    if not on() or not tried:
        return None
    try:
        mm = opening(tried, wide_m)
        out = {"open_mm": int(mm)}
        if hasattr(sess.ad, "stands_so"):
            w = sess.ad.stands_so(sess.bs, h, raw, R, S, 1e-3 * mm)
            if not w["room"] and w.get("thing"):
                out.update(part=w["part"], thing=w["thing"], mm=w.get("mm"))
        look = sess.ad.stand_look(sess.bs, h, S, 1e-3 * mm) if (sess.step or {}).get("verb_class") == "pick" and hasattr(sess.ad, "stand_look") else None
        if look is not None:
            ups = [STEP_M * i for i in range(1, int(round(UP_M / STEP_M)) + 1)]
            ok = [bool(v) for v in look.hand([[raw[0], raw[1], raw[2] + u] for u in ups], [R] * len(ups))]
            i = next((i for i in range(len(ups)) if all(ok[i:])), None)                  # from there on, not a gap between two things
            if i is not None and look.whole([raw[0], raw[1], raw[2] + ups[i]], R):
                out["up_z"] = round(float(p[2]) + ups[i], 3)
                e = ends_on(sess, h, S, R, p, out["up_z"])
                if e:
                    out["ends"] = e
        return out if "thing" in out or "up_z" in out else None
    except Exception as exc:  # noqa: BLE001 - a fact for the reply, never the end of a call
        print(f"[rua] no_room_why: not asked: {exc!r}"[:300], flush=True)
        return None


def ends_on(sess, h, S, R, p, z) -> str | None:
    """"cap" / "top edge": with its grip point at height z this shape does not press on the side of the thing standing at p with both, a finger ends there (skills/_band.py, by which the start's heights are
    told, on the start's own measures); "over": that height is over its top; None: it does, or it is not known."""
    from rua.skills import _band as GB, _facts as F

    k = next((k for k in (sess.__dict__.get("_low_kept") or {}).values() if k.get("side") is not None and max(abs(k["at"][0] - p[0]), abs(k["at"][1] - p[1])) <= 0.02 and k["at"][2] - 0.02 <= p[2] <= k["top"] + 0.02), None)
    C = F.closing(sess)
    if k is not None and z > k["top"] - 0.002:                       # turned so, this shape has room nowhere at the thing
        return "over"
    if k is None or C is None or not hasattr(C, "meets") or S not in GB.SHAPES or not GB.THIN_MM <= k["wide"] <= GB.WIDE_MM:
        return None
    up = [float(c) for c in R[2]]
    u = GB.high(C, S, (up[0], -up[1] if h == "right" else up[1], up[2]), k["wide"], 1e3 * abs(k["side"] - k["at"][2]), k.get("over"))
    return ("cap" if k["capped"] else "top edge") if u is None or k["side"] - 1e-3 * u < z - 0.001 else None


def words(w, out) -> str:
    """Behind "however far open": " (open 30 mm the right hand palm would be 8 mm inside hood_pad:P1 there; straight above, turned as now, it has room from z 1.018 on)"; "" : nothing known."""
    if not w:
        return ""
    from rua.host2 import one_word as OW
    from rua.host2.step_session import thing
    said = []
    if w.get("thing"):
        by = f" would be {w['mm']:.0f} mm inside " if w.get("mm") is not None else " would be inside "
        said.append(f"open {w['open_mm']} mm the {OW.part_name(out, w['part'])}{by}{thing(w['thing'])} there")
    if w.get("up_z") is not None:
        said.append(f"straight above it, turned as now, this shape has room from z {w['up_z']:.3f} on" + (", over its top" if w.get("ends") == "over" else f", a finger ends on the {w['ends']} there" if w.get("ends") else ""))
    return " (" + "; ".join(said) + ")"
