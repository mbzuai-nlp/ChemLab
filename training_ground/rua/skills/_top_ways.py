"""HOST2_TOP_WAYS=1 (default 0): a thing whose facts end "in no shape below its top": how a hand does stand clear with its grip point just under that top.

The heights of that line are asked straight down, open all the way and closing, 6 mm under the top at least.  Of run3's 37 picks that began with it 14 were done, all 14 closed 2 to 14 mm under the top, and
the way that was clear (scint vial in the photoredox box: fingers down at 45 deg, tip) came only in the refusal of a first wrong move.  This is that refusal's own check (session._clear_ways: the hand on
the robot model, its waist and arm as they get there from where the robot stands, against the room as it is), asked at 3 mm under the top, then for the hands that are clear there at 10, 7 and 5 mm (a grip 3 mm under the top
left the scint vial behind, 12-23, 1 of 1).  1 s a hand and height.

=2 (agreed with an earlier check): only heights at which the hand is clear while it closes on the thing too (HandBody.low_clear at that very height: open, on the way, closed to the thing's width).
=1 asks the open hand alone.  Run4, round 1, 2 mL vials in the GC's place (rim 19 mm under their top): told "10 mm under that top", 5 of 66 closings there gripped, in 55 a digit stopped on the rim;
10 of 13 closings above it gripped.  If none is left where the open hand would be, nothing is said of heights.

=3: as 2, and where that is no more than 5 mm under the top, or nowhere: the turns about the vertical (30, 60, 90 deg to either side), those that are clear lower, open and while closing,
and to which the arm gets.  The GC sampler's turret (hub and tower behind the vial): fingers forward 3 mm under the top at best, left hand turned 60 to 90 deg 7 to 8 mm under it, and that way took the vial by
hand 4 of 4; no text named it.  1 s a hand.

HOST2_TOP_ANY_HOLD=1 (default 0): where HOST2_GRIP_BAND's window (both digits on the side under the cap) leaves no height near the top, no hand at all was asked, and the line ended
"no hand whose digits press on its side stands clear either": said in 105 picks of run5 and run6, 86 of them done.  A 2 mL vial in the GC's hole shows 7 mm of glass under its cap: taken by hand 3 of 3 (nip 3
and 7 mm, tip 4 mm under the top) with nothing touched.  Now the same look is asked without the window, and the line says so too: which hand stands clear, and that its digits are then not both on that side."""
from __future__ import annotations

import os

ENV, UNDER_M, LEAST_M = "HOST2_TOP_WAYS", (0.010, 0.007, 0.005), 0.003      # the lowest of these at which a hand stands clear; first the highest one is asked


def on() -> bool:
    return os.environ.get(ENV, "0") in ("1", "2", "3")


def closes() -> bool:
    return os.environ.get(ENV, "0") in ("2", "3")


def turns() -> bool:
    return os.environ.get(ENV, "0") == "3"


def wanted(text) -> bool:
    """A line that names no height at which the hand has the thing between its fingers."""
    return bool(text) and "Open only part of the way" not in text and ("in no shape" in text or "All of these are above its top" in text)


def any_hold() -> bool:
    return os.environ.get("HOST2_TOP_ANY_HOLD", "0") == "1"


def ways(sess, d, h, z, closing=False, free=False) -> list | None:
    """[[turn in the words of the calls, [shape and openings]]] with the grip point of hand h on the thing's axis at height z (closing: and while they close on the thing;
    free: also where the digits do not both press on its side);
    None: the body does not say."""
    from rua.host2 import hand_words as HW
    from rua.host2.session import TwoHandSession as TH
    from . import _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    if C is None or not pts or not hasattr(sess.ad, "openings") or not hasattr(sess.ad, "open_words"):
        return None
    capped = d["cap"] and d["cap"]["on"]
    wide = 2.0 * max(d["r"], d["cap"]["r"] if capped else 0.0)
    a, b = F.at(sess, d["base"]), F.at(sess, d["cap"]["hi"] if capped else d["top"])
    s = (z - a[2]) / (b[2] - a[2])                                                          # it may lean a little: on its axis at that height
    p, thin, out = [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), z], F.thin_for(C, C.low_table(), wide), []
    from . import _cold as CR
    win = None if free else CR.windows(sess, d)                                             # HOST2_COLD_READ: at a cap only where the digits meet its side
    for way, pitch, roll in C.ways_of(h):
        q = HW.quat(HW.rot_ypr(0.0, pitch, roll))
        ss = [k for k in TH._shapes_for(C, wide, HW.rot(q)) if k not in thin and CR.meets(win, way, k, z)]
        r = sess.ad.openings(sess.bs, h, {k: (HW.shift(p, q, C.of_hand(pts[k], h), -1.0), HW.rot(q)) for k in ss}) if ss else {}
        if r is None:
            return None
        v = {k: [o for o in r.get(k) or [] if o >= wide + 0.004] for k in ss}
        if closing and any(v.values()):
            ks = [k for k in ss if v[k]]
            low = sess.ad.low_clear(sess.bs, h, p[:2], [z], [(k, C.of_hand(pts[k], h), HW.rot(q)) for k in ks], wide, (d["n"], f"{d['n']}_cap"), {k: max(v[k]) for k in ks})
            if low is None:
                return None
            v = {k: v[k] for k, o in zip(ks, low) if o is not None}
        if any(v.values()):
            out.append([HW.facing(q) if way != "pitch 15" else "fingers forward, palm down with pitch_deg 15", [sess.ad.open_words(k, o) for k, o in v.items() if o]])
    return out


TURNS, NEAR_TOP_M, LOWER_M, FAR_UNDER_M, SAID = (30, 60, 90, -30, -60, -90), 0.005, 0.002, 0.012, 2      # only asked when the hand comes no lower than NEAR_TOP_M under the top; named when it is LOWER_M lower; so many a hand


def turned(sess, d, h, z_from) -> list | None:
    """[((yaw, pitch, roll), shape, height of the grip point, openings (m))] of hand h turned about the vertical, the lowest first: clear open and while it closes on the thing (low_clear, 2 mm of air)
    at that height, at or under z_from, and by the check that refuses a move.  None: the body does not say."""
    from rua.host2 import hand_words as HW
    from rua.host2.session import TwoHandSession as TH
    from . import _facts as F, _near_ways as NW

    C, pts = F.closing(sess), F.shape_points(sess)
    if C is None or not pts or not hasattr(sess.ad, "low_clear") or not hasattr(sess.ad, "openings"):
        return None
    capped = d["cap"] and d["cap"]["on"]
    wide, thin = 2.0 * max(d["r"], d["cap"]["r"] if capped else 0.0), None
    a, b, thin = F.at(sess, d["base"]), F.at(sess, d["cap"]["hi"] if capped else d["top"]), F.thin_for(C, C.low_table(), wide)
    zs = [round(b[2] - 0.001 * i, 4) for i in range(int(round(1e3 * FAR_UNDER_M)) + 1) if b[2] - 0.001 * i > 0.5 * (a[2] + b[2])]
    rows = []
    for way, pitch, roll in C.ways_of(h):
        if way != "pointing down":                                       # (a yaw there is a turn of the palm)
            rows += [((float(t), pitch, roll), k, HW.rot_ypr(float(t), pitch, roll)) for k in TH._shapes_for(C, wide, HW.rot_ypr(0.0, pitch, roll)) if k not in thin for t in TURNS]
    p = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]
    low = sess.ad.low_clear(sess.bs, h, p, zs, [(k, C.of_hand(pts[k], h), R) for _w, k, R in rows], wide, (d["n"], f"{d['n']}_cap")) if rows and zs else []
    if low is None:
        return None
    from . import _cold as CR
    out, got = [], CR.raised(CR.windows(sess, d), C, h, [(q, z) for q, z in zip(rows, low) if z is not None])
    for (ypr, k, R), z in sorted(((q, z) for q, z in got if z <= z_from + 1e-6), key=lambda v: (v[1], abs(v[0][0][0]))):
        q = HW.quat(R)
        at = {k: (HW.shift([*p, z], q, C.of_hand(pts[k], h), -1.0), HW.rot(q))}
        r = sess.ad.openings(sess.bs, h, at)
        if r is None:
            return None
        v = (NW.roomy(sess.ad, sess.bs, h, at, {k: [o for o in r.get(k) or [] if o >= wide + 0.004]}) or {}).get(k)
        if v:
            out.append((ypr, k, z, v))
            if len(out) >= SAID:
                break
    return out


def turned_words(sess, d, hands, top, under) -> str:
    """" Turned about the vertical one is clear lower ..": what turned() found LOWER_M lower than the hand that is not turned (under: how far under the top that one is clear; None: nowhere); "" : nothing."""
    from . import _clear_turn as CT, _cold as CR

    said = []
    for h in hands:
        w = turned(sess, d, h, top - (LOWER_M if under is None else under + LOWER_M))
        if w:
            said.append(f"{h.capitalize()} hand: {CT.say_ways([(y[0], y, k, z, v) for y, k, z, v in w], None, sess.ad)}")
    wide = 2e3 * max(d["r"], d["cap"]["r"] if d["cap"] and d["cap"]["on"] else 0.0)
    return "" if not said else (f" Turned about the vertical a hand{CR.who(CR.windows(sess, d))} stands clear lower, open and while it closes on {CR.across(d, wide)} (grip point on its axis; hand, wrist and reach looked at, not the way there): " + ". ".join(said) + ".")


def over_band(sess, d, hands, top) -> str:
    """HOST2_TOP_ANY_HOLD: no hand was asked because at no height near the top both digits press on the thing's side: the same look without that; "" : there is no such window, or no hand is clear so either."""
    from . import _cold as CR

    win = CR.windows(sess, d)
    if win is None:
        return ""
    wide = 2e3 * max(d["r"], d["cap"]["r"] if d["cap"] and d["cap"]["on"] else 0.0)
    for u in UNDER_M:                                      # lower down some shapes do press on both sides: such a hand is named first, and as one
        low = {h: w for h, w in ((h, ways(sess, d, h, top - u, closes())) for h in hands) if w}
        if low:
            return (f" With its grip point {1e3 * u:.0f} mm under that top (z {top - u:.3f}) a hand{CR.who(win)} does stand clear from where the robot stands{f', open and while it closes on {CR.across(d, wide)}' if closes() else ''} "
                    "(hand, wrist and reach looked at, not the way there): " + ". ".join(f"{h.capitalize()} hand: " + "; ".join(f"{t}: {' or '.join(ss)}" for t, ss in w) for h, w in low.items())
                    + f". {1e3 * LEAST_M:.0f} mm under that top none does.")
    under, at = LEAST_M, {h: w for h, w in ((h, ways(sess, d, h, top - LEAST_M, closes(), True)) for h in hands) if w}
    if not at:
        return ""
    for u in UNDER_M:
        low = {h: w for h, w in ((h, ways(sess, d, h, top - u, closes(), True)) for h in at) if w}
        if low:
            under, at = u, low
            break
    return (f" With its grip point {1e3 * under:.0f} mm under that top (z {top - under:.3f}) a hand does stand clear from where the robot stands{f', open and while it closes on {CR.across(d, wide)}' if closes() else ''} (hand, wrist and "
            "reach looked at, not the way there): " + ". ".join(f"{h.capitalize()} hand: " + "; ".join(f"{t}: {' or '.join(ss)}" for t, ss in w) for h, w in at.items())
            + f". Up there thumb and finger do not both press on {'the side under its cap' if d['cap'] and d['cap']['on'] else 'its side'}: no hand{CR.who(win)} stands clear near that top.")


def line(sess, cid, d) -> str:
    """The sentence behind the heights; "" when the body does not say."""
    from . import _cold as CR, _facts as F
    if d["held"] or d["tilt"] >= 15.0:
        return ""
    top = F.at(sess, d["cap"]["hi"] if d["cap"] and d["cap"]["on"] else d["top"])
    hands = sorted((h for h in ("left", "right") if h in tuple(sess.ad.hands(sess.bs))), key=lambda h: (h == "left") != (top[1] >= 0.0))
    at = {}
    for h in hands:
        at[h] = ways(sess, d, h, top[2] - LEAST_M, closes())
        if at[h] is None:
            return ""
    under, at = LEAST_M, {h: w for h, w in at.items() if w}
    if not at and closes():                                                                 # level with the top the ends of the fingers still reach over it (tip: 7 of 7 closings there had the vial)
        under, at = 0.0, {h: w for h, w in ((h, ways(sess, d, h, top[2], True)) for h in hands) if w}
        if not at and any(ways(sess, d, h, top[2] - LEAST_M) for h in hands):
            return turned_words(sess, d, hands, top[2], None) if turns() else ""
    if not at and any_hold() and (loose := over_band(sess, d, hands, top[2])):
        return loose + (turned_words(sess, d, hands, top[2], None) if turns() else "")
    if not at:
        more = turned_words(sess, d, hands, top[2], None) if turns() else ""
        from . import _ways_alone as WA                                                     # HOST2_WAYS_ALONE: a hold deeper in was named just before: "no hand .. stands clear either" read as if there were none
        if WA.holds(sess, d["n"]):
            return more
        return f" With its grip point {1e3 * LEAST_M:.0f} mm under that top no hand{CR.who(CR.windows(sess, d))} stands clear either, fingers forward or down{', not turned about the vertical' if more else ', at none of the turns looked at'}." + more
    for u in UNDER_M if under else ():
        low = {h: w for h, w in ((h, ways(sess, d, h, top[2] - u, closes())) for h in at) if w}
        if low:
            under, at = u, low
            break
    said = [f"{h} hand: " + "; ".join(f"{t}: {' or '.join(ss)}" for t, ss in w) for h, w in at.items()]
    where, wide = f"{1e3 * under:.0f} mm under" if under else "level with", 2e3 * max(d["r"], d["cap"]["r"] if d["cap"] and d["cap"]["on"] else 0.0)
    return (f" With its grip point {where} that top (z {top[2] - under:.3f}) a hand{CR.who(CR.windows(sess, d))} does stand clear from where the robot stands{f', open and while it closes on {CR.across(d, wide)}' if closes() else ''} (hand, wrist and reach looked at, not the way there): "
            + ". ".join(s[0].upper() + s[1:] for s in said) + "." + (turned_words(sess, d, hands, top[2], under) if turns() and under <= NEAR_TOP_M + 1e-9 else ""))
