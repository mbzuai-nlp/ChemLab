"""HOST2_GRIP_ORDER=1 (default 0), two places.
(a) A pick's opening, behind the lowest heights: of the holds that have room there, how far apart in height thumb and finger touch the thing once closed, in mm, the most level first.  A fact of the hand
(closing.meets of the body), true for the H2 Plus and for a thing nobody has played.  No count of earlier lifts, no order by success: what follows from it the model is to find.
(b) The line of a closing whose thing something else still carries: the count for this kind of thing and THIS hold in the place of the count for all things (host2/left_behind.py, grip_slant.py).

Why (a): two pushes far apart in height tip a thing out of the hand.  Upright tubes and vials 5 to 30 mm wide, first lifts (run5 and run6 to round 11, equal tries once): up to 12 mm apart 20 of 262 lost and 11 of
290 (a second sample), more than that 35 of 113 and 14 of 69.  Among the holds up to 12 mm apart the number says nothing more: it is worked out to some mm (_apart_grip.py), and what tells tip from nip at the same
turn (a 17 mm tube: 1 of 45 lost against 9 of 46) is not in it.  The hold it names first, in run5 rounds 1 to 14 (looked at after building): 2 of 103 lost, every other hold there 10 of 170 (grip1/g3.py).
Why (b): "11 of 94 lifts left it behind" (three digits near level, all things together) stood before 22 of the 32 litre bottles that were lost at the next answer, "80 of 449" before 19 of 54 vials of 23 mm."""
from __future__ import annotations

import os

ENV = "HOST2_GRIP_ORDER"
LEANS_DEG, UNDER_M, SLACK_M = 20.0, 0.002, 0.001        # said of things up to this tilt; a hold has room when the grip point gets this far under the top; as _low_now.span
TALLEST_MM, STRAIGHT_MM = 250.0, 35.0                    # taller than that no record goes (the gas cell, 308 mm, is held by its thin stem); up to this width the things of the labs are tubes and vials, wider ones flasks too
SIDE, DOWN, P15, P45 = "palm sideways", "palm down", "pitch 15", "pitch 45"
WORDS = {SIDE: "palm left or right", DOWN: "pitch_deg 0", P15: "pitch_deg 15", P45: "pitch_deg 45", "pointing down": "fingers down"}
# {(from mm, to mm wide, low: no taller than 1.2 times that): (what these lifts were of, {(shapes, way of closing.WAYS): (lost at the first lift, of)})}; only lifts from a closing after which something else still
# carried the thing; cells of ten and more; run5 rounds 1 to 21 and run6 1 to 11.  Not there: things 80 to 97 mm wide, of which the load decides, not the hold (the same jar nearly
# empty 3 of 65, full 9 of 17)
CARRIED = {
    (10, 14, False): ("2 mL vials", {("nip", DOWN): (4, 51), ("tip", P15): (0, 34), ("nip", P15): (0, 16), ("tip", DOWN): (3, 15)}),
    (15, 19, False): ("15 mL tubes", {("tip", P15): (1, 20), ("tip", SIDE): (1, 13), ("nip", P15): (9, 46), ("nip", SIDE): (7, 28), ("tip or nip", DOWN): (6, 13)}),
    (20, 25, False): ("vials 23 mm wide", {("tip", P15): (1, 37), ("nip", P15): (3, 22), ("tip", DOWN): (19, 36), ("pinch", SIDE): (13, 14)}),
    (26, 32, False): ("tubes and vials 28 to 30 mm wide", {("nip", P15): (0, 33), ("tip", P15): (0, 23)}),
    (50, 75, False): ("bottles, beakers and flasks 50 to 70 mm wide", {("power", SIDE): (2, 182), ("pinch", SIDE): (0, 40), ("pinch", P15): (0, 28)}),
    (98, 110, False): ("litre bottles, full and empty together,", {("power", SIDE): (37, 59)}),
    (36, 50, True): ("crucibles", {("tip", P15): (1, 109), ("tip", DOWN): (4, 62), ("tip", P45): (28, 81, "all of them out of a desiccator"), ("pinch", P15): (3, 26)}),
}


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def class_of(d) -> tuple | None:
    """The class of CARRIED a thing belongs to by its own size; None: a flat or square one, one that leans, one taller than the records go (the gas cell), a width of which there is no record."""
    wide, tall = 2e3 * float(d.get("r") or 0.0), 1e3 * float(d.get("h") or 0.0)
    if (d.get("spec") or {}).get("footprint_m") or float(d.get("tilt") or 0.0) >= LEANS_DEG or not 0.0 < tall <= TALLEST_MM:
        return None
    return next((k for k in CARRIED if k[0] - 0.5 <= wide < k[1] + 0.5 and k[2] == (tall < 1.2 * wide)), None)


def straight(sess, d) -> bool:
    """Is it as wide all the way up as d["r"] says?  A flask's bulb is not what a hand holds it by (_neck.py and _widths.py measure that, once a thing; with their switches off nothing is known: yes)."""
    from . import _neck as NK, _widths as WD

    return NK.of(sess, d) is None and WD.of(sess, d) is None


def cell(cls, shape, way) -> tuple | None:
    return next((n for (s, w), n in (CARRIED[cls][1] if cls in CARRIED else {}).items() if w == way and shape in s.split(" or ")), None)


def _with(w) -> str:
    return f"with {'the ' if w == SIDE else ''}{WORDS[w]}"


# ------------------------------------------------------------------------------------------------------------------------ (a) the opening
def rooms(sess, d, top) -> dict:
    """{(shape, way): the lowest height of the grip point (m)} of the holds in which a hand has room at the thing.  In an instrument or with something close beside it: those _facts.turned_in found clear (the hand,
    its wrist and what stands there; a crucible in the desiccator: tip with pitch_deg 45 alone, while the lowest heights, "walls and things beside it not counted", name pitch_deg 15 as well).  Elsewhere, where
    that was not asked: those whose grip point gets below its top by the line's own heights (_band.note)."""
    from . import _facts as F, _low_now as LN

    C, out = F.closing(sess), {}
    asked = [v[1] for (n, _h), v in (getattr(sess, "__dict__", {}).get("_turned_in") or {}).items() if n == d["n"] and v]
    if asked:
        for x in (x for r in asked for x in r or []):
            if w := LN.way_of(C, x[1], "left") or LN.way_of(C, x[1], "right"):
                out[(x[2], w)] = min(float(x[3]), out.get((x[2], w), 9.0))
        return out
    return {q: float(z) for q, z in (d.get("_lows") or {}).items() if z <= top - UNDER_M}


def apart(sess, C, d, have) -> list:
    """[(mm between the heights at which thumb and finger touch the upright wall, shape, way)] of the holds of rooms() in which both do press on its side (not on its cap or top edge, _band.high), the most level first;
    equal ones as closing.WAYS has them."""
    from . import _apart_grip as AG, _band as GB, _facts as F

    wide, cap = 2e3 * float(d["r"]), d.get("cap")
    if not hasattr(C, "meets") or not AG.of(d, wide):
        return []
    capped = bool(cap and cap["on"])
    lo, hi = F.at(sess, d["base"])[2], F.at(sess, cap["lo"] if capped else d["top"])[2]
    gap, out = 1e3 * float(getattr(C, "FINGER_GAP_M", 0.0)), []
    for i, (w, p, r) in enumerate(C.WAYS):
        for s in sorted(k for k, y in have if y == w):
            if s in ("pinch", "power") and wide < gap:                    # its two fingers stand further apart than the thing is wide: there is no finger over against the thumb
                continue
            up = C.up_in_hand(p, r)
            u = GB.high(C, s, up, wide, 1e3 * abs(hi - lo), GB.cap_of(cap, wide))
            if u is None or max(lo, hi) - 1e-3 * u < have[(s, w)] - SLACK_M:
                continue
            if (v := AG.apart(C, s, up, wide)) is not None:
                out.append((int(round(abs(v))), i, s, w))
    return [(v, s, w) for v, _i, s, w in sorted(out)]


def behind(sess, cid, d, s) -> str | None:
    """_facts.low_line's line with the sentence behind it; as it was otherwise."""
    if not on() or not s:
        return s
    try:
        from . import _facts as F

        return s + line(sess, d, F.at(sess, d["cap"]["hi"] if d.get("cap") and d["cap"]["on"] else d["top"])[2])
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] grip_order: not asked: {exc!r}"[:300], flush=True)
        return s


def line(sess, d, top) -> str:
    """The sentence behind a pick's lowest heights; "" where there is nothing to compare: the switch is off, not a pick, fewer than two such holds, no upright round wall, a body that does not say."""
    from . import _taking as TK                                              # HOST2_TAKE_FACTS: a pick, or a swirl, which begins with one

    if not on() or not TK.takes(sess) or d.get("held") or not d.get("r") or float(d.get("tilt") or 0.0) >= LEANS_DEG:
        return ""
    if 2e3 * float(d["r"]) > STRAIGHT_MM or 1e3 * float(d.get("h") or 0.0) > TALLEST_MM or (d.get("spec") or {}).get("footprint_m"):
        return ""
    from . import _facts as F

    C = F.closing(sess)
    have = rooms(sess, d, top) if C is not None else {}
    if len(have) < 2 or not straight(sess, d):
        return ""
    rows = apart(sess, C, d, have)
    if len(rows) < 2:
        return ""
    return " With the hand closed on its wall, thumb and finger touch it at heights this far apart (the holds with room here that bring both onto the wall): " + "; ".join(f"{s} {_with(w)}: {v} mm" for v, s, w in rows) + "."


# ------------------------------------------------------------------------------------------------------------------------ (b) the closing
def own(sess, a, thing) -> dict | None:
    """For left_behind.grip (a closing to the end, thumb on it, counted): {"lost", "of", "hold"}: of what and from which hold these lifts were; {} : no such record; None: the switch is off."""
    if not on():
        return None
    from rua.host2 import hand_words as HW

    from . import _facts as F, _low_now as LN

    d, C, h = F.item(sess, thing), F.closing(sess), a["hand"]
    H = (sess.ad.observe(sess.bs).get("hands") or {}).get(h) or {}
    cls, shape = None if d is None else class_of(d), a.get("shape") or H.get("shape")
    cls = cls if cls is None or cls[2] or straight(sess, d) else None
    way = LN.way_of(C, HW.angles(H["quat_xyzw"]), h) if C is not None and H.get("quat_xyzw") is not None else None
    n = cell(cls, shape, way) if cls and way else None
    return {} if n is None else {"lost": n, "hold": f"{shape} {_with(way)}", "of": CARRIED[cls][0]}


def words(g) -> str:
    n = g["lost"]
    return f"in earlier runs {n[0]} of {n[1]} first lifts of {g['of']} from this hold ({g['hold']}{'; ' + n[2] if len(n) > 2 else ''}) lost it"


def reply(g, slant, digits) -> str:
    """The end of a closing's line.  g: own(); slant: grip_slant.of() or None.  Without a record of its own only the count of steep grips stays (20 deg and more off level: how the digits press, whatever the
    thing); that of all level grips together said little of any one thing: litre bottles 22 of 32 behind "11 of 94"."""
    from rua.host2 import grip_slant as GS

    steep = bool(slant) and max(slant.values()) >= GS.SAY_DEG
    if not g:
        return GS.words(slant, digits, True) if steep else ""
    return (f"; they press on it {GS._each(slant)} off level" if slant else "") + "; " + words(g)
