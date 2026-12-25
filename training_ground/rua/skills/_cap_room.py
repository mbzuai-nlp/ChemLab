"""HOST2_CAP_ROOM=1 (default 0): a recap: in which turns a hand has room round the loose cap where it lies.

The start names the heights of the grip point at which the digits meet the loose cap (rua/skills/_levels.py), "fingers forward, palm down with pitch_deg 15: pinch z 0.929 to 0.945", for every place alike: what
stands round the cap is asked as the middle of a ring (levels: "most of what is under it"), so the edge of a pad ahead of it is in no line.  Lab 5, methanol, run4 from round 36 and run5 1 to 9: caps on a pad
(z 0.959) never got between two digits in 0 of 25 recaps, caps on the bench in front of or behind the pads (their plates 13 mm over the cap's top) in 8 of 23; from the same words the same first closing took the
cap at x 0.468 or less and ended on "index stopped on hood_pad:P4" from x 0.472 on.  "Free space around the loose cap" looks level with the cap: true, and it passes under the plate.
Now: the heights' own ways (pitch, shape) turned about the vertical in steps of STEP_DEG, each asked of the body as the vials' and the tubes' lines are (stand_look: the hand alone at every opening from just over
the cap to all the way, then arms and trunk).  Up to SAID turns a hand; what stands in the way of a hand with the fingers forward is named.  Facts only: which to take is not said."""
from __future__ import annotations

import os

import numpy as np

ENV, STEP_DEG, SAID, AIR_M = "HOST2_CAP_ROOM", 30, 2, 0.008          # AIR_M: the narrowest opening looked at by the picture of the hand is this much wider than the cap
ENDS = "HOST2_CAP_ROOM_ENDS"
SHUT_M = 0.012                                                        # closed on a 58 mm cap the hand stands at 46 to 48 mm


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def ends_on() -> bool:
    """HOST2_CAP_ROOM_ENDS=1 (default 0): where the hand stands in another shape now, what its fingers go into when it is closed straight from there is said; and a turn is named only for a shape whose
    closing brings thumb and a finger onto the cap.  run6, Parr's three bottles, 94 first closings on the loose cap, shape pinch: 28 of 37 gripped where the hand had been given that shape before, 1 ended on a
    pad; closed straight from "open", as the step begins, 21 of 34 gripped and 12 ended with the far fingers on a pad's plate, most of them in turns named here (true for the hand looked at, 126 mm open)."""
    return os.environ.get(ENDS, "0") == "1"


FROM_SHAPE = " The turns are looked at from the named shape all the way open."


def closing_from(sess, h, x, y, p, r, s, cap, now=False) -> dict | None:
    """ad.shut_way of the turn (y, p, r), the grip point at x; None: the switch is off, or this body does not say."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F

    if not ends_on() or cap is None or not hasattr(sess.ad, "shut_way"):
        return None
    C, pts = F.closing(sess), F.shape_points(sess)
    return sess.ad.shut_way(sess.bs, h, s, HW.rot_ypr(float(y), p, r), x, C.of_hand(pts[s], h), cap, now)


def from_now(sess, h, turns, at, cap) -> str | None:
    """The sentence of a hand that stands in another shape now: what its fingers go into, closed straight from there, in the turns named for it.  at: {shape, turn: the grip point}."""
    from rua.host2.step_session import thing

    shape = str((getattr(sess.bs, "shape", None) or {}).get(h) or "")
    if not ends_on() or not shape or not turns:
        return None
    met = {}
    for t, ss in sorted(turns.items(), key=lambda v: (abs(v[0][0]), v[0])):
        for s in ss:
            w = closing_from(sess, h, at[(t, s)], *t, s, cap, now=True) if s != shape else None
            if w and w.get("thing"):
                met.setdefault((s, w["digit"], thing(w["thing"])), []).append((w["mm"], t))
    if not met:
        return None
    say = [f"closed to {s} straight from there its {d if d == 'thumb' else d + ' finger'} would go {max(m for m, _t in v):.0f} mm into {n} on the way to the cap at "
           + ", ".join(f"ypr [{y}, {p}, {r}]" for _m, (y, p, r) in v) for (s, d, n), v in met.items()]
    return f"{FROM_SHAPE} The {h} hand now has the shape {shape}: " + "; ".join(say) + "."


def once(said) -> str:
    """Both hands' sentences without the second FROM_SHAPE (PLGA k 131 had it twice, word for word)."""
    a, b, c = said.partition(FROM_SHAPE)
    return a + b + c.replace(FROM_SHAPE, "")


def openings_of(C, shape, wide) -> list:
    """[m] just wider than the cap, half way, all the way open: what a closing hand goes through."""
    lo, hi = wide + AIR_M, 1e-3 * float(C.low_table()[shape]["opens_mm"])
    return [lo, hi] if hi - lo < 0.03 else [lo, 0.5 * (lo + hi), hi] if hi > lo else [hi]


def turned() -> list:
    return sorted(range(-90, 91, STEP_DEG), key=lambda y: (abs(y), y))


def ways(sess, h, k, rows, p, cap=None, at=None, there=True, one=False) -> dict | None:
    """{(yaw, pitch, roll): [shapes]} in which hand h has room round the cap whose middle is at p (frame of the calls) at every opening down to the cap, its arm and the trunk too at the middle one; the turns nearest to
    fingers forward first.  None: the body does not say.  there=False: the cap does not lie at p yet (a free spot): whether the closing comes onto it (ends_on) cannot be looked at.
    one=True: only whether there is any: the first turn found is the answer."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as F, _levels as LV

    C, pts = F.closing(sess), F.shape_points(sess)
    if C is None or not pts or not hasattr(sess.ad, "stand_look"):
        return None
    way, out = {LV._words_of(w): (pi, ro) for w, pi, ro in getattr(C, "CAP_WAYS", C.WAYS)}, {}
    for words, got in rows:
        if words not in way or "palm down" not in words:
            continue
        pi, ro = way[words]
        for s, a, b in got:
            if s not in pts:
                continue
            Q = [HW.quat(HW.rot_ypr(float(y), pi, ro)) for y in turned()]
            X = [HW.shift([p[0], p[1], 0.5 * (a + b)], q, C.of_hand(pts[s], h), -1.0) for q in Q]
            R, ok, mids = [HW.rot(q) for q in Q], None, openings_of(C, s, k["wide"])
            looks = [sess.ad.stand_look(sess.bs, h, s, o) for o in mids]
            if any(v is None for v in looks):
                return None
            for v in looks:
                c = np.asarray(v.hand(X, R), bool)
                ok = c if ok is None else ok & c
            for y, x, r, good in zip(turned(), X, R, ok):
                key = (y, int(round(pi)), int(round(ro)))
                if good and (key in out or sum(q[1:] == key[1:] for q in out) < SAID) and looks[len(looks) // 2].whole(x, r) and shuts(sess, h, x, r, s, k["wide"], cap):
                    g = [p[0], p[1], 0.5 * (a + b)]
                    w = closing_from(sess, h, g, *key, s, cap) if there else None
                    if w is not None and not w["on"]:
                        continue
                    if at is not None:
                        at[(key, s)] = g
                    out.setdefault(key, []).append(s)
                    if one:
                        return out
    return out


def shuts(sess, h, x, R, s, wide, cap) -> bool:
    """Whether the hand closed on the cap meets nothing but the cap (by hand: left hand yaw 90, room down to 66 mm, its index ended on hood_pad:P4 at 48 mm and the cap stayed where it lay)."""
    if cap is None or not hasattr(sess.ad, "stands_so"):
        return True
    r = sess.ad.stands_so(sess.bs, h, x, R, s, max(0.0, wide - SHUT_M))
    return bool(r.get("room")) or cap in str(r.get("thing") or "")


def ahead(sess, h, k, rows, p) -> str | None:
    """what a hand with the fingers forward has in the way at the cap: 'its index finger would be 9 mm inside hood_pad:P4'; None: nothing, or the body does not name it."""
    from rua.host2 import hand_words as HW
    from rua.host2 import one_word as OW
    from rua.host2.step_session import thing
    from rua.skills import _facts as F, _levels as LV

    C, pts = F.closing(sess), F.shape_points(sess)
    if not hasattr(sess.ad, "stands_so"):
        return None
    way = {LV._words_of(w): (pi, ro) for w, pi, ro in getattr(C, "CAP_WAYS", C.WAYS)}
    for words, got in rows:
        if words not in way or "palm down" not in words:
            continue
        for s, a, b in got:
            if s not in pts:
                continue
            q = HW.quat(HW.rot_ypr(0.0, *way[words]))
            x = HW.shift([p[0], p[1], 0.5 * (a + b)], q, C.of_hand(pts[s], h), -1.0)
            for o in openings_of(C, s, k["wide"]):
                r = sess.ad.stands_so(sess.bs, h, x, HW.rot(q), s, o)
                if not r.get("room") and r.get("thing"):
                    return f"open {1e3 * o:.0f} mm the {OW.part_name({'one_word': 1}, r.get('part'))} would be {float(r.get('mm') or 0.0):.0f} mm inside {thing(r['thing'])}"
    return None


def line(sess, d) -> str | None:
    """The start fact of a recap whose cap lies loose on a flat thing, on its top or its rim."""
    from rua.skills import _facts as F, _levels as LV

    if not on():
        return None
    C = F.closing(sess)
    k = LV._scene(sess, d) if C is not None and hasattr(C, "meets") else None
    if k is None or k["on"]:
        return None
    rows = LV.ways(C, k)[0]
    if not rows:
        return None
    p, W, at, cap = F.at(sess, d["cap"]["c"]), {}, {"left": {}, "right": {}}, f"{d['n']}_cap"
    for h in ("left", "right"):
        W[h] = ways(sess, h, k, rows, p, cap, at[h])
        if W[h] is None:
            return None
    if not any(W.values()):
        return None                                    # no turn found for either hand is not said: an earlier check (rooms rebuilt from the records), 15 of 27 such caps of run5 were gripped at the first closing all the same
    return text(W, {h: ahead(sess, h, k, rows, p) for h in W if not any(y == 0 for y, _p, _r in W[h])}) + once("".join(from_now(sess, h, W[h], at[h], cap) or "" for h in W))


def text(W, front) -> str:
    """W: {hand: {(yaw, pitch, roll): [shapes]}}; front: {hand: what is in the way of fingers forward (None: nothing named)} of the hands that have no room so.  Pure."""
    say = lambda t: ", ".join(f"ypr [{y}, {p}, {r}] ({' and '.join(ss)})" for (y, p, r), ss in sorted(t.items(), key=lambda v: (abs(v[0][0]), v[0]))) or "in none of the turns looked at"      # noqa: E731
    s = (f"Room round the loose cap as it lies now: with the grip point over its middle, half way up those heights, a hand has room at every opening looked at, from all the way open to closed on the cap, its arm too, when it is "
         f"turned so: " + "; ".join(f"{h} hand {say(W[h])}" for h in W) + f" (looked at every {STEP_DEG} deg about the vertical; not looked at: the way there, and how far a hand held so can turn over the mouth).")
    for h, v in front.items():
        if v:
            from . import _narrow_no as NN                # (HOST2_NARROW_NO)
            s += NN.forward(h, v)
    return s
