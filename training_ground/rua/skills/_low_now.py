"""four switches, default 0, facts only, nothing measured anew:
HOST2_LOW_AS_NOW=1: the [target] line of a pick says of a hand AS IT IS TURNED NOW that its grip point gets below the thing's top in no shape (low_line's own numbers, kept from the start).
HOST2_LOW_OVER=1: low_line tells the heights of such a turn as mm over the thing's top, not as a z like those of the turns that do get into it.
HOST2_GAP_WHOLE=1: of a thing so thin that it goes in between the two fingers of power and pinch, where these two get below its top in no turn, low_line says the whole of it, not "power and pinch only with
the palm left or right": run4 rounds 1 to 3, 160 such picks: 30 took power or pinch all the same ("palm left, so the fingers fit between the two fingers, as the facts allow"), 12 done; 130 took tip or nip, 83 done.
HOST2_LOW_RANGE=1 (with the HOST2_GRIP_BAND=1 only): a pick's lowest and highest height of a shape stand together in the one list, "nip 0.959 to 0.979", instead of a second sentence that names every
turn again: 60 of run4's first 150 wrong poses stand too low for their shape (37) or too high (23), 34 of the 60 done.

Why: 165 first turns of picks in run4's round 1, 66 with a pose that cannot work by the text itself.  26 of the 66 kept the turn the hand has at the start (fingers forward, palm left: the [state] line, the
last thing read before the pictures) at a thing where FACTS, 3,300 characters earlier, say that this turn does not get below its top: 2 mL vials 17, crucibles 5, cuvettes 2; every one of the 26 that kept
such a turn is wrong.  8 more went with the fingers forward to a thing in an instrument where no hand stands clear so.  6 took the z of a turn "not down into it" (0.951 over a top at 0.937) as their height."""
from __future__ import annotations

import math
import os
import re

ENV, OVER, GAP, RANGE = "HOST2_LOW_AS_NOW", "HOST2_LOW_OVER", "HOST2_GAP_WHOLE", "HOST2_LOW_RANGE"
NEAR_M, SAME_DEG, MOVED_M, UNDER_M = 0.10, 10.0, 0.005, 0.002
SHAPES = ("power", "pinch", "tip", "nip")


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def over_on() -> bool:
    return os.environ.get(OVER, "0") == "1"


def gap_on() -> bool:
    return os.environ.get(GAP, "0") == "1"


def gap_words(gap_mm) -> str:
    return (f"power and pinch: their two fingers stand {gap_mm:.0f} mm apart, side by side; with the palm down or back it goes in between them, with the palm left or right their grip point does not get "
            "below its top")


def gap_tail(goes, met) -> str:
    """The same at the end of a rack's line. goes: power or pinch is in one of the ways told; met: levels at which something else was met."""
    if goes or not gap_on():
        return "; power and pinch only with the palm left or right: with the palm down it goes in between their two fingers"
    return ("; power and pinch: with the palm down it goes in between their two fingers, with the palm left or right they do not get "
            + ("below its top" if not met else "more than 6 mm below its top"))


def range_on() -> bool:
    from . import _band as GB

    return os.environ.get(RANGE, "0") == "1" and GB.on()


def span(sess, C, d, ok, w) -> str | None:
    """ok: [(lowest z, shape)] of the turn w that get below the thing's top -> "nip 0.959 to 0.979, tip 0.975 (a finger on its top edge)"; None: the list as it is (off, or a thing _band.py says nothing of)."""
    from . import _apart_grip as AG, _band as GB, _facts as F

    from . import _taking as TK                                              # HOST2_TAKE_FACTS: a pick, or a swirl, which begins with one

    if not range_on() or not TK.takes(sess) or not ok:
        return None
    wide, cap, way = 2e3 * float(d["r"]), d.get("cap"), {w_: (p, r) for w_, p, r in C.WAYS}.get(w)
    if way is None or not hasattr(C, "meets") or not GB.THIN_MM <= wide <= GB.WIDE_MM or float(d.get("h") or 0.0) > GB.TALL_M or float(d.get("tilt") or 0.0) >= GB.STANDS_DEG:
        return None
    capped = bool(cap and cap["on"])
    lo, hi, out = F.at(sess, d["base"])[2], F.at(sess, cap["lo"] if capped else d["top"])[2], []
    for z, k in ok:
        if k not in GB.SHAPES:                                                    # power: not worked out
            out.append(f"{k} from {z:.3f}")
            continue
        u = GB.high(C, k, C.up_in_hand(*way), wide, 1e3 * abs(hi - lo), GB.cap_of(cap, wide))
        h = None if u is None else max(lo, hi) - 1e-3 * u
        up = C.up_in_hand(*way)
        out.append(f"{k} {z:.3f} (a finger on its {'cap' if capped else 'top edge'})" if h is None or h < z - 0.001 else (f"{k} {z:.3f} only" if h < z + 0.0015 else f"{k} {z:.3f} to {h:.3f}") + AG.tag(C, k, up, wide))      # tag: 12-23 (HOST2_GRIP_APART)
    return ", ".join(out)


def span_head(d) -> str:
    cap = d.get("cap")
    return ("where two heights stand, up to the second thumb and finger both press on its side, 3 mm or more under its " + ("cap" if cap and cap["on"] else "top edge") + "; the first, or the only one: ")


def two_said(t) -> bool:
    """span() has put its words into this list."""
    return bool(re.search(r"\d\.\d{3} to \d|\d only| \(a finger on its ", t))


def spanned(s) -> bool:
    return "here two heights stand, up to the second" in (s or "")


def over_words(zz, top) -> str:
    """[(z, shape)] -> "pinch and power 14 mm, tip 41, nip 42" (over the top)."""
    by = {}
    for z, k in sorted(zz):
        by.setdefault(max(0, round(1e3 * (z - top))), []).append(k)
    return ", ".join(f"{' and '.join(v)} {mm}{' mm' if n == 0 else ''}" for n, (mm, v) in enumerate(by.items()))


def keep(sess, d, s) -> None:
    """After low_line: its lowest heights by shape and turn, and the thing as it stood."""
    if not (on() or os.environ.get("HOST2_GRIP_BAND", "0") == "1") or not isinstance(d, dict) or not s or not hasattr(sess, "__dict__"):
        return
    from . import _band as GB, _facts as F

    cap = d.get("cap")
    none = "no hand stands clear with the fingers forward (yaw_deg 0)" in s
    if none or d.get("_lows"):
        sess.__dict__.setdefault("_low_kept", {})[d["n"]] = dict(at=F.at(sess, d["base"]), top=F.at(sess, cap["hi"] if cap and cap["on"] else d["top"])[2], lows=dict(d.get("_lows") or {}), none=none, wide=2e3 * float(d.get("r") or 0.0), capped=bool(cap and cap["on"]), side=F.at(sess, cap["lo"] if cap and cap["on"] else d["top"])[2], over=GB.cap_of(cap, 2e3 * float(d.get("r") or 0.0)), held_in="Lowest height of a hand's grip point there" in s)


def way_of(C, ypr, hand) -> str | None:
    """The way of closing.WAYS a hand is turned (about the vertical it may be turned as it likes), None: another."""
    from ._band import _up_of

    up = _up_of(ypr, hand)
    a = {w: sum(p * q for p, q in zip(up, C.up_in_hand(p_, r_))) for w, p_, r_ in C.WAYS}
    w = max(a, key=a.get)
    return w if a[w] >= math.cos(math.radians(SAME_DEG)) else None


def lowest(sess, C, name, at, ypr, hand) -> dict | None:
    """{shape: z}: how low an open hand's grip point gets at the thing `name` (its base at `at`) in the turn ypr, by the start's own numbers; a shape that is not in it gets below the top nowhere near it.
    None: not known (the thing was moved, a turn the start's line does not speak of, an instrument).  For _band.py too: a highest height under the lowest is no height."""
    k, w = (sess.__dict__.get("_low_kept") or {}).get(name) if hasattr(sess, "__dict__") else None, way_of(C, ypr, hand)
    if k is None or k["none"] or w is None or math.dist(at, k["at"]) > MOVED_M:
        return None
    return {s: v for (s, y), v in k["lows"].items() if y == w}


def add(sess, now) -> None:
    """now["low_now"] = {hands, none | over}: the free hands (one within 10 cm of the thing: it alone) turned so that the grip point gets below the thing's top in no shape."""
    from . import _facts as F
    from . import _pose
    from rua.host2 import hand_words as HW

    k = (sess.__dict__.get("_low_kept") or {}).get(now.get("name"))
    if k is None or now.get("kind") != "pick" or now.get("hand") or now.get("held") or now.get("band") or math.dist(now["at"], k["at"]) > MOVED_M:
        return
    H, C, hands = sess.ad.observe(sess.bs).get("hands") or {}, F.closing(sess), []
    for h in _pose.free(sess):
        q = (H.get(h) or {}).get("quat_xyzw")
        if q is None or C is None:
            continue
        p, ypr = F.model_xyz(sess, h), HW.angles(q)
        w = way_of(C, ypr, h)
        if k["none"]:
            bad = abs(ypr[0]) <= SAME_DEG and w is not None and w != "pointing down"
        else:
            z = lowest(sess, C, now["name"], now["at"], ypr, h)
            bad = z is not None and not any(v <= k["top"] - UNDER_M for v in z.values())
        hands.append((math.hypot(p[0] - now["at"][0], p[1] - now["at"][1]), h, w, bad))
    near = [x for x in hands if x[0] <= NEAR_M]
    hands = [min(near)] if near else hands
    bad = [(h, w) for _s, h, w, b in sorted(hands, key=lambda x: x[1]) if b]
    if bad:
        w = bad[0][1]
        z = [] if k["none"] or len({x[1] for x in bad}) > 1 else sorted((v, s) for (s, y), v in k["lows"].items() if y == w)
        now["low_now"] = dict(hands=[h for h, _w in bad], turns=[_turn(h, w) for h, w in bad], none=k["none"], held_in=k["held_in"], over=over_words(z, k["top"]) if z else None)


def _turn(h, w) -> str:
    return {"palm sideways": f"palm {'right' if h == 'left' else 'left'}", "pointing down": "fingers down"}.get(w, "palm down")


def text(now) -> str:
    """The end of the [target] line of a pick.  Pure."""
    b = now.get("low_now")
    if not b:
        return ""
    who = f"the {b['hands'][0]} hand is" if len(b["hands"]) == 1 else "both hands are"
    turn = "fingers forward" if b["none"] else ", ".join(f"{h} {t}" for h, t in zip(b["hands"], b["turns"])) if len(b["hands"]) > 1 else b["turns"][0]
    if b["none"]:
        return f"; as {who} turned now ({turn}) no hand stands clear with its grip point on it"
    return f"; as {who} turned now ({turn}) an open hand's grip point gets {'more than 6 mm ' if b.get('held_in') else ''}below its top in no shape" + (f" (lowest over its top: {b['over']})" if b.get("over") else "")
