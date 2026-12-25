"""both found by an earlier check (records of run5 and run6; "lost": left behind or dropped in the first lift, first number rounds 15 on and run6 1 to 11, second a sample apart).

HOST2_WAYS_PRESS=1 (default 0): the holds named for a thing that stands in an instrument, the hand turned about the vertical (_facts.turned_in), began at the thing's middle, also where the line behind says that thumb
and finger both press only lower ("tip 1.043", named "at z 1.050"): a 23 mm vial on the balance's pan, level tip: lost 14 of 17, 4 of 8; the same at pitch 15: 2 of 10, 0 of 10.  Now a hold is named at a height where
both press; one whose line from thumb to finger is steeper than 45 deg (it lost 40 of 75 lifts against 66 of 415 under 30 deg) only when there is no other; and when there is none at all, as before.

HOST2_SIDE_PINCH=1 (default 0): a pinch from the side on a thing up to 30 mm wide ends beside it (closing.between_fingers): 12 of 12 and 2 of 5 lost, a gas cell's stem 9 of 10 and 5 of 5; from 56 mm on 1 of 21 and 0 of 5."""
from __future__ import annotations

import os

STEEP_DEG = 45.0
FREE = 9.0


def on() -> bool:
    return os.environ.get("HOST2_WAYS_PRESS", "0") == "1"


def side_on() -> bool:
    return os.environ.get("HOST2_SIDE_PINCH", "0") == "1"


def sideways(C, shapes, wide_m) -> list:
    """shapes of a hand with its palm to the side, without those that end beside a thing this wide"""
    f = getattr(C, "between_fingers", None)
    return [s for s in shapes if not (side_on() and wide_m and f and f(s, "palm sideways", wide_m))]


def said(s, C, wide_m) -> str:
    """a pick's line, once the pinch is out of its heights"""
    f = getattr(C, "between_fingers", None)
    if not s or not side_on() or f is None or not f("pinch", "palm sideways", wide_m):
        return s
    s = s.replace("power and pinch only with the palm left or right: their two fingers stand", "power only with the palm left or right (a pinch from the side ends beside a thing this thin): their two fingers stand")
    return s.replace("; power and pinch only with the palm left or right: with the palm down", "; power only with the palm left or right: with the palm down")


def limits(sess, d, C, hand):
    """f(shape, (yaw, pitch, roll)) -> (the highest height of the grip point at which thumb and finger both press on the standing thing's side, None: at no height; is the line from one to the other steep).
    None in place of f: nothing is known of this thing."""
    from . import _apart_grip as AG, _band as GB, _facts as F

    wide = 2e3 * float(d.get("r") or 0.0)
    if not on() or not hasattr(C, "meets") or not GB.THIN_MM <= wide <= GB.WIDE_MM or float(d.get("tilt") or 0.0) >= GB.STANDS_DEG or (getattr(sess, "step", None) or {}).get("verb_class") != "pick":
        return None
    cap = d.get("cap")
    capped = bool(cap and cap["on"])
    lo, hi = F.at(sess, d["base"]), F.at(sess, cap["lo"] if capped else d["top"])
    top, tall, over = max(lo[2], hi[2]), 1e3 * abs(hi[2] - lo[2]), GB.cap_of(cap, wide)

    def f(shape, ypr):
        if shape not in GB.SHAPES:
            return FREE, False
        up = GB._up_of(ypr, hand)
        u = GB.high(C, shape, up, wide, tall, over)
        s = AG.slope(C, shape, up, wide) if u is not None else None
        return None if u is None else float(top) - 1e-3 * u, bool(s is not None and abs(float(s)) > STEEP_DEG)
    return f


def ask(f, ways, sess=None, key=None, last=True) -> list | None:
    """ways(press): _clear_turn.ways_in with press(shape, ypr) -> the highest height a hold may be named at, None: not at all; press None: as it was.
    sess._press_said[key]: what holds of the ways it gives (where(), higher()).  last False: no way that presses: none."""
    said_ = {} if sess is None else sess.__dict__.setdefault("_press_said", {})
    said_[key] = 0
    if f is None:
        return ways(None)
    for steep in (False, True):
        r = ways(lambda k, y: None if f(k, y)[0] is None or f(k, y)[1] and not steep else f(k, y)[0])
        if r or r is None:
            said_[key] = 1 if steep else 2
            return r
    if not last:
        return []
    said_[key] = -1
    return ways(None)


def pressing(sess, d, C, h, r) -> list | None:
    """(HOST2_WAYS_ALONE=1; PLGA k 128): r: ways another search found after ask() had none (a hand open part of the way, _neck.part_open).  ask() has then noted "higher than thumb and finger both press",
    and that stood behind a hold 29 mm UNDER that height.  Those at which both press, if there are any, and the note set right."""
    from . import _ways_alone as WA

    f = limits(sess, d, C, h) if r and WA.on() else None
    if f is None:
        return r
    lim = [f(w[2], w[1]) for w in r]
    keep = [(w, l[1]) for w, l in zip(r, lim) if l[0] is not None and w[3] <= l[0] + 5e-4]
    sess.__dict__.setdefault("_press_said", {})[(d["n"], h)] = -1 if not keep else 1 if all(s for _w, s in keep) else 2
    return [w for w, s in keep if not s] or [w for w, _s in keep] or r


def where(sess, n) -> str:
    """" (from its middle to 4 mm under its top)" of _facts.low_turned's "With its grip point on X .. no hand stands clear with the fingers forward": a hold that does not press, or a steep one, was not counted."""
    k = max([v for (m, _h), v in (sess.__dict__.get("_press_said") or {}).items() if m == n] or [0])
    if not k:
        return "(from its middle to 4 mm under its top)"
    return "where thumb and finger both press on its side" + (f", the line between the two at most {STEEP_DEG:.0f} deg off level," if k == 2 else ",")


def higher(sess, n, h) -> str:
    """behind a hand's ways: none that presses stands clear, so ways higher up are named, as before."""
    return " (higher than thumb and finger both press on its side)" if (sess.__dict__.get("_press_said") or {}).get((n, h)) == -1 else ""


def wider(sess, key, ways, f, more) -> list:
    """_way_told.with_way's own second question (more(press): turned holds, when move() finds no way to those named): the same limit; what is said of the ways goes with the ones that are taken."""
    was = (sess.__dict__.get("_press_said") or {}).get(key, 0)
    r = more(lambda q: ask(f, q, sess, key, last=False) if f is not None else q(None))
    if r is ways:
        sess.__dict__.setdefault("_press_said", {})[key] = was
    return r


def higher_all(sess, n, out) -> str:
    """higher() of the list "With what stands beside ..": out: [(hand, its ways)]."""
    hh = [h for h, v in out if v and higher(sess, n, h)]
    return "" if not hh else f" Those of the {' and the '.join(hh)} hand are higher than thumb and finger both press on its side."
