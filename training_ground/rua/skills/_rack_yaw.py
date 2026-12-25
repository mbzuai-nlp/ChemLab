"""HOST2_RACK_YAW=1 (default 0; with HOST2_RACK_FACT=1): a thing in a rack between its neighbours: how low does a hand get that is turned about the vertical?

Why.  low_by_hand asks five ways of the hand, all with the fingers straight forward.  For an NMR tube between two neighbours 35 mm to its left and right it names one: palm down, tip, part open; there thumb and
finger press 24 mm apart in height, and 3 of 29 such first closings (run3, run4) brought the tube out.  Turned 30 to 45 deg to the side with pitch_deg 15 the two press level.  In the
hood's room as it is the arm does not get there: then nothing is said.  With the rack turned a quarter it does, at all of tubes 1 to 5, and the
straight hand goes below the top at tube 1 only: the way in must be named there.

Said: the turned ways whose two presses are no farther apart in height than the thing is wide where every way named already has them farther apart, else those GAIN_M lower than every way named.  Asked of the
body's quick look at the hand's links (low_clear, as the heights before it), then of move()'s own look (would), nothing moves.  No advice."""
from __future__ import annotations

import os

ENV, TURNS, PITCHES, GAIN_M, MOST, ASKED, APART_DEG = "HOST2_RACK_YAW", (25.0, 30.0, 35.0, 40.0, 45.0, 60.0), (0.0, 15.0), 0.015, 2, 3, 10.0      # MOST: said a hand; ASKED: of would() a hand; and those turned at least so far from each other


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def apart_mm(C, shape, pitch, roll, wide) -> float | None:
    from . import _apart_grip as A
    return A.apart(C, shape, C.up_in_hand(pitch, roll), 1e3 * wide) if hasattr(C, "meets") else None


def level(C, shape, pitch, roll, wide) -> bool:
    v = apart_mm(C, shape, pitch, roll, wide)
    return v is not None and abs(v) <= 1e3 * wide


def ways(sess, C, f, h, pts, xy, zz, skip, wide, rt, z1, fit, opens, named, out=None) -> list:
    """[(z, shape, yaw, pitch, part open?)] of hand h, one a turn, each of them within the arm's reach.  named: {(shape, way): height} the line has already for this hand; out(shape, R): not to be said."""
    from rua.host2 import hand_words as HW

    gap, under, turn = getattr(C, "between_fingers", None), getattr(C, "under_top", None), {w: (p, r) for w, p, r in C.ways_of(h)}
    uneven = not any(level(C, k, *turn[w], wide) for k, w in named)
    rows = [(k, "pitch 15" if p else "palm down", s * y, p) for y in TURNS for s in (1.0, -1.0) for p in PITCHES for k in fit]
    rows = [r for r in rows if not (gap and gap(r[0], r[1], wide)) and not (out and out(r[0], HW.rot_ypr(r[2], r[3], 0.0)))]
    if not rows:
        return []
    ok = {(k, p): uneven and level(C, k, p, 0.0, wide) for k in fit for p in PITCHES}
    found = {}
    for part in (False, True):
        some = [r for r in rows if not part or wide + 0.008 <= opens[r[0]] <= wide + 0.03]
        low = f(sess.bs, h, xy, zz, [(k, C.of_hand(pts[k], h), HW.rot_ypr(y, p, 0.0)) for k, _w, y, p in some], wide, skip, opens if part else None, True) if some else []
        for (k, w, y, p), z in zip(some, low or []):
            o = under(k, w, rt) if under else None
            z = z if z is None or o is None else max(z, z1 - o + 0.002)
            if z is not None and z <= z1 - 0.006 and (ok[(k, p)] or z <= min(named.values(), default=9.0) - GAIN_M) and z < found.get((k, y, p), (9.0,))[0] - (0.004 if part else 0.0):
                found[(k, y, p)] = (z, part)
    got, seen, ask = [], [], getattr(sess.ad, "would", None)
    for (k, y, p), (z, part) in sorted(found.items(), key=lambda t: (not ok[(t[0][0], t[0][2])], round(t[1][0], 3), t[1][1], abs(t[0][1]), t[0])):
        if any(abs(y - y1) < APART_DEG and p == p1 for y1, p1 in seen) or len(got) >= MOST or len(seen) >= ASKED:
            continue
        seen.append((y, p))
        if ask is not None:
            q = HW.quat(HW.rot_ypr(y, p, 0.0))
            r = ask(sess.bs, h, HW.shift([float(xy[0]), float(xy[1]), z], q, C.of_hand(pts[k], h), -1.0), HW.rot(q))
            if not r["free"] and r["why"] != "goal_inside":                                              # (inside: the hand as open as it is now; the heights are for the opening said)
                continue
        got.append((z, k, y, p, part))
    return got


def words(got, opens, value, C, wide) -> str:
    """got: {hand: ways()} -> the sentence behind the heights."""
    def one(z, k, y, p, part):
        v = apart_mm(C, k, p, 0.0, wide)
        more = [f"value {value:g}: {1e3 * opens[k]:.0f} mm open"] if part else []
        more += [f"finger {abs(v):.0f} mm {'higher' if v > 0 else 'lower'} than thumb" if abs(v) >= 1.5 else "thumb and finger at one height"] if v is not None else []
        return f"yaw_deg {y:.0f}, pitch_deg {p:.0f}, roll_deg 0: {k} {z:.3f}" + (f" ({'; '.join(more)})" if more else "")
    say = [f"{h} hand " + ", or ".join(one(*w) for w in v) for h, v in got.items() if v]
    return "" if not say else ". Turned about the vertical too a hand goes below its top there (the way there looked at as a move does): " + "; ".join(say)


def line(sess, d, C, f, hands, pts, xy, zz, skip, wide, rt, z1, fit, opens, got, value, tall) -> str:
    if not on():
        return ""
    from . import _closes_along as CA
    try:
        return words({h: ways(sess, C, f, h, pts, xy, zz, skip, wide, rt, z1, fit, opens, {**got[h][0], **got[h][1]},
                              (lambda k, R: CA.out(C, k, R[2], 2.0 * float(d["r"]), tall)) if CA.on() else None) for h in hands}, opens, value, C, wide)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] rack_yaw: not asked: {exc!r}"[:300], flush=True)
        return ""
