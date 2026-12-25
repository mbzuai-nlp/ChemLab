"""HOST2_LOW_ROUND=1, default 0: at which height thumb and fingers meet the side of a round thing too low for any grip point to get into it (a watch glass: 60 mm across, 8 mm tall).

Its facts ended "All of these are above its top: what is beside it then is the finger ends", with one lowest height for every turn of the hand and no word at which of them the digits meet the thing; on the
balance's pan "no hand stands clear", asked with the grip point ON the thing, where it never is.  Exams up to run4: 0 of 22 picks of the watch glass done, all PICK_FAILED (closed over it, or its edge slipped out).
By hand on an earlier version: pitch_deg 19 and the grip point 27 mm over its base: 3 of 3 gripped and lifted off the pan; pitch_deg 15, 29 mm over the tray: gripped, left behind by the lift.  The body's own
measured model of a closing hand (closing.meets, the one behind the caps' heights) says the same: within 20 deg of level only from 25 to 29 mm over its base, pitch_deg 18 to 22; none at 0, 10 or 30.
13:20, on the bench: heights at which the model has a digit 12 to 17 deg off level were told too and lost it, 25 mm over its base held it (LEAN_DEG 20 -> 10).

Said: those heights, for the turns with the fingers forward and the palm down (pitch_deg 0, 15, 20, 25), as for a cap; in an instrument also how the hand stands clear there turned about the vertical, by the check
that refuses a move.  Only standing things with no cap, at most LOW_M tall, that are round (not the boats and plates of _boat.py and _flat.py), and only where no height gets below the top.  Free room, places,
judge: as before."""
from __future__ import annotations

import os

LOW_M, PITCHES, GIVE_M, SLACK_M = 0.015, (0.0, 15.0, 20.0, 25.0), 0.006, 0.006          # GIVE_M: the ends of the digits give way on what it lies on (_levels.GIVE_M); SLACK_M: _clear_turn.ways_in
LEAN_DEG = 10.0                                                                        # by hand 12-24, until 13:20: under it 5 of 7 grips held the lift, from 12 deg on 3 of 6
TURNS, OFF_M, PART_M = (0, 30, -30, 60, -60, 90, -90), (0.010, -0.010), (0.015, 0.010, 0.005)      # PART_M: how much wider than the thing a hand open part of the way is asked


def on() -> bool:
    return (os.environ.get("HOST2_LOW_ROUND") or "0") not in ("0", "")


def wanted(sess, d, s) -> bool:
    from . import _facts as F, _flat as FL

    if not (on() and s) or d.get("held") or d.get("cap") is not None or not 0.0 < float(d.get("h") or 0.0) <= LOW_M or not d.get("r") or float(d.get("tilt") or 0.0) >= F.STANDS_DEG:
        return False
    if getattr(sess, "boat", None) is not None or FL.sides(sess, d) is not None:
        return False
    return "All of these are above its top" in s or "no hand stands clear with the fingers forward (yaw_deg 0)" in s


def heights(C, wide, lo, hi, level, give) -> list:
    """[(pitch, shape, lowest, highest)]: heights of the grip point over the middle of the thing at which thumb and a finger both press on its side.  Pure but for level(d)."""
    from . import _levels as LV

    out = []
    for p in PITCHES:
        for s, r in C.low_table().items():
            if r["opens_mm"] < 1e3 * wide + 3.0 or C.between_fingers(s, "palm down", wide):
                continue
            m = C.meets(s, round(1e3 * wide, 1), round(1e3 * (hi - lo), 1), tuple(C.up_in_hand(p, 0.0)))
            m = m and dict(m, rows={o: {f: q if q and abs(q[1]) <= LEAN_DEG else None for f, q in row.items()} for o, row in m["rows"].items()})
            v = LV.window(m, lo, hi, level, None, give)[0] if m else None
            if v:
                out.append((p, s, v[0], v[1]))
    return [q for q in out if q[1] == "pinch"] or out                                       # by hand 12-24: pinch held 10 of 21 grips, power 0 of 3 (its thumb goes under the rim)


def turned(sess, d, got) -> list | None:
    """[(hand, yaw, pitch, shape, mm to the hand's left, opening in mm or 0: all the way)] at which this hand, open and while it closes to the thing's width, touches nothing beside it at the lowest of those heights (HandBody.low_clear): over
    its middle; where that is not so with the fingers forward also 10 mm to either side of it; where a hand open all the way is clear nowhere, the widest of PART_M that is.  None: nothing is in the way of either hand with the fingers forward, or the body does not say."""
    from rua.host2 import hand_words as HW

    from . import _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    if not pts or getattr(sess.ad, "low_clear", None) is None:
        return None
    a, b, wide, out, free = F.at(sess, d["base"]), F.at(sess, d["top"]), 2.0 * float(d["r"]), [], True
    x, y = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])

    def ask(h, turns, off, opens=None):
        rows = [(t, p, s, lo) for t in turns for p, s, lo, _hi in got]
        v = []
        for z in sorted({r[3] for r in rows}):
            rr = [r for r in rows if r[3] == z]
            at = [x, y + off]                                                    # off only with the fingers forward
            r = sess.ad.low_clear(sess.bs, h, at, [z + 0.03, z + SLACK_M], [(s, C.of_hand(pts[s], h), HW.rot_ypr(float(t), p, 0.0)) for t, p, s, _z in rr], wide, (d["n"],), *([opens] if opens else ()))
            if r is None:
                return None
            v += [(h, t, p, s, round(1e3 * off), round(1e3 * (opens or {}).get(s, 0.0))) for (t, p, s, _z), low in zip(rr, r) if low is not None and low <= z + SLACK_M + 1e-6
                  and gets_there(h, (*at, z), HW.rot_ypr(float(t), p, 0.0))]
        return v

    def gets_there(h, xyz, R):                                                      # 12-24 13:47, by hand at the tray: a turn named for the left hand stopped 43 mm short of it
        return getattr(sess.ad, "reaches", None) is None or bool(sess.ad.reaches(sess.bs, h, xyz, R))

    def both(h, opens=None):
        v = ask(h, TURNS, 0.0, opens)
        return v if v is None or any(w[1] == 0 for w in v) else v + [w for off in OFF_M for w in ask(h, (0,), off, opens) or []]

    hands = [q for q in ("left", "right") if q in tuple(sess.ad.hands(sess.bs))]
    for h in hands:
        v = both(h)
        if v is None:
            return None
        free, out = free and any(w[1] == 0 and not w[4] for w in v), out + v
    for more in PART_M if not free and not out else ():                                # 12-24 13:27, by hand in the fume hood, a hotplate 22 mm behind the glass: open 126 mm nowhere, open 65 mm it was gripped and lifted
        out = [w for h in hands for w in both(h, {s: wide + more for _p, s, _a, _b in got}) or []]
        if out:
            break
    return None if free else out


def words(cid, wide, lo, hi, got, ways=None, most=None) -> str:
    one = lambda s, a, b: f"{s} z {a:.3f}" + (f" to {b:.3f}" if b - a >= 0.0015 else "")                      # noqa: E731
    by, none = {}, [p for p in PITCHES if p not in {g[0] for g in got}]
    for p, s, a, b in got:
        by.setdefault(p, []).append(one(s, a, b))
    s = (f" Where the digits meet it: its side goes from z {lo:.3f} to {hi:.3f}; the thumb and a finger of a hand that closes over its middle both press on that side, each within {LEAN_DEG:.0f} deg of level, when the grip point is "
         "at: " + "; ".join(f"fingers forward, palm down, pitch_deg {p:.0f}: {', '.join(v)}" for p, v in by.items()))      # 4 of 7 picks took the pitch with the palm to the side: the palm stands beside every pitch
    s += (f"; at no height with pitch_deg {' or '.join(f'{p:.0f}' for p in none)}." if none else ".")
    if ways is not None:
        for h in ("left", "right"):
            v = {}
            for w, t, p, k, off, o in ways:
                if w == h:
                    v.setdefault((p, k if not most else f"{k} open {o or most[k]:.0f} mm (value {2.0 * (o or most[k]) / most[k] - 1.0:.2f})"), []).append(f"{t}" + (f" with the grip point {abs(off)} mm to the {'left' if off > 0 else 'right'} of its middle" if off else ""))
            s += (f" {h.capitalize()} hand, open and closing at that height clear of what is beside it, where the arm gets to (its way there not looked at; yaw_deg 0, 30, 60, 90 to either side): "
                  + ("; ".join(f"fingers forward, palm down, pitch_deg {p:.0f}, {k}: yaw_deg {', '.join(tt)}" for (p, k), tt in v.items()) or "in none") + ".")
    return s


def behind(sess, cid, d, s):
    """low_line's sentence with the heights behind it; in an instrument in place of "no hand stands clear"."""
    try:
        if not wanted(sess, d, s):
            return s
        from . import _facts as F, _levels as LV

        C = F.closing(sess)
        if C is None or not hasattr(C, "meets"):
            return s
        lo, hi, wide = F.at(sess, d["base"])[2], F.at(sess, d["top"])[2], 2.0 * float(d["r"])
        lo, hi = min(lo, hi), max(lo, hi)
        mid = [0.5 * (p + q) for p, q in zip(d["base"], d["top"])]
        c = dict(p=mid, r=float(d["r"]), lo=[float(x) for x in d["base"]], hi=[float(x) for x in d["top"]])
        mem = getattr(sess, "reward_mem", None)
        kept = mem.setdefault("low_round", {}) if isinstance(mem, dict) else {}
        key = (d["n"], *(round(float(x), 3) for x in F.at(sess, d["base"])))                                 # the rays and the room of both hands: about 5 s, once while it stands there
        if key in kept:
            return (s[:i] if (i := s.find(" With its grip point on ")) >= 0 else s) + kept[key]
        got = heights(C, wide, lo, hi, LV.levels(sess, c, (d["n"],)), GIVE_M)
        if not got:
            return s
        i = s.find(" With its grip point on ")
        if i >= 0:                                                                  # in an instrument: that question is not this thing's
            s = s[:i]
        most, ways = {s: r["opens_mm"] for s, r in C.low_table().items()}, turned(sess, d, got)
        from . import _false_no as FN                                               # HOST2_FALSE_NO: "in none" said of a glass that was gripped by hand: the check that refuses a move is asked too
        more = FN.low_open(sess, d, got, TURNS, wide, PART_M) if ways == [] and FN.on() else []
        kept[key] = words(cid, wide, lo, hi, got, None if more else ways, most) + (FN.low_words(more, most) if more else "")
        return s + kept[key]
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] low_round: not asked: {exc!r}"[:300], flush=True)
        return s
