"""HOST2_NECK_FACT=1 (default 0): a thing that is narrower above than its widest part: its width by height, and how a hand closes on the narrower part.

Why.  Every width of the text is the thing's widest one: an Erlenmeyer flask is "77 mm across", its neck is 39.  The holds the text names are worked out for a cylinder of 77 mm: the digits then close on the
flask's leaning wall (17 deg).  Exam of 12-24, untrained rooms, acetanilide: 6 of the 13 lost picks of things never trained on; over all closings there with two digits or more on the flask 26 of 50 came along with
the lift.  By hand the told "pitch 90 power" left it behind, the holds on the neck that this file names had it 25 of 25.

Said with the switch, measured in the running lab by rays (_widths.measure) and with the body's own model of its closing digits (closing._skin, _ends):
  the size line: "77 mm across at its widest, 3 mm above its base, narrowing to 39 mm across from 74 mm above its base to its top, 98 mm tall" (_widths.size's own words, for things less tall than those of
  HOST2_WIDTHS_FACT);
  behind the heights: for which width they are, and at which heights of the grip point, turns and openings all digits meet the narrower part where its wall is upright, the hand clear of what stands round it.
The palm and the fingers' first links have to be clear of the thing itself too (HandBody.low_clear, over): a 10 mL syringe's 34 mm flange stands over its 16 mm barrel; by hand 12-24 the nip with the palm level closed on that
flange, 0 of 2, the ones at pitch 15 and 45, which this check lets pass, held 5 of 5.
Only at a pick, only a thing that has no cap of its own (a bottle's neck without its cap: not tried by hand) and stands, with a stretch of LONG_M or more that is _widths.THINNER_M or more under the told width.  Room, places, judge, the thing: as before.  No advice."""
from __future__ import annotations

import functools
import math
import os

import numpy as np

from . import _widths as WD

ENV = "HOST2_NECK_FACT"
LONG_M, SPREAD_M = 0.015, 0.0016                                                                     # a stretch of one width: so long, its widths so near together (a glass flask's neck is no cylinder: 38.3 to 39.8 mm)
WIDEST_M, LEAN_DEG, SAME_M, EDGE_MM, STEP_MM, PUSH_DEG = 0.100, 8.0, 0.004, 3.0, 3, 20.0       # wider than WIDEST_M: not measured (the rays start 60 mm from its axis)
UNDER_M = 0.010                                                                                     # a digit's end reaches so far under the grip point, about
REACH_M = 1.0                                                                                       # further than this from the robot no hand can be asked from where it stands
TURNS, SAID = ((0,), (30, -30), (60, -60), (90, -90)), 3                                            # the first of these with a way ends the search of a hand; at most SAID turns are said


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def stretches(prof, h) -> list:
    """As _widths.stretches: [(from m, to m, width mm)], the longest first come first served, in their order; to None = up to its top, from 0.0 = from its base."""
    w, step, free, got = np.asarray([q[1] for q in prof], float), float(WD.STEP_M), np.ones(len(prof), bool), []
    while True:
        best = (0, 0)
        for i in range(len(w)):
            j, lo, hi = i, w[i], w[i]
            while j < len(w) and free[j] and w[j] > 0.0 and max(hi, w[j]) - min(lo, w[j]) <= SPREAD_M:
                lo, hi, j = min(lo, w[j]), max(hi, w[j]), j + 1
            best = max(best, (j - i, -i))
        n, i = best[0], -best[1]
        if n * step < LONG_M:
            return sorted(got, key=lambda q: q[0])
        a, b = prof[i][0] - 0.5 * step, prof[i + n - 1][0] + 0.5 * step
        got.append((0.0 if a <= WD.FOOT_M else a, None if b >= h - WD.TOP_M else b, int(round(1e3 * float(np.median(w[i:i + n]))))))
        free[i:i + n] = False


def of(sess, d, ask=False) -> dict | None:
    """_widths.of for a thing that is not TALL: {"prof", "runs", "widest"} or None.  ask: whatever the step is (HOST2_SYRINGE_NOW: the syringe of a two-hand draw)."""
    if not on() or not ask and (getattr(sess, "step", None) or {}).get("verb_class") not in ("pick", "swirl") or d.get("cap") or not d.get("r") or not d.get("h") or 2.0 * float(d["r"]) > WIDEST_M:
        return None
    kept = sess.__dict__.setdefault("_neck", {})
    if d["n"] not in kept and WD.of(sess, d) is not None:                    # _widths.py speaks of it, its heights are for the free part already
        kept[d["n"]] = None
    if d["n"] not in kept:
        try:
            prof = WD.measure(sess, d)
            runs = stretches(prof, float(d["h"])) if prof else []
            told, top = 2e3 * float(d["r"]), max(prof, key=lambda q: q[1]) if prof else None
            w = 1e3 * top[1] if top else 0.0
            w = told if told - 1e3 * WD.THINNER_M < w < told else w                                     # a thin flange between two rays: the width told everywhere else (a syringe's: 32 by rays, 34)
            widest = (top[0], int(round(w))) if top and all(abs(int(round(1e3 * top[1])) - w) > WD.SAME_MM for _a, _b, w in runs) else None
            kept[d["n"]] = {"prof": prof, "runs": runs, "widest": widest} if any(told - w >= 1e3 * WD.THINNER_M for _a, _b, w in runs) and not (len(runs) == 1 and runs[0][:2] == (0.0, None)) else None      # one width all the way: a square cuvette, told by its diagonal
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] neck: not measured: {exc!r}"[:300], flush=True)
            return None
    return kept[d["n"]]


def size(sess, d) -> str | None:
    """The size line's words with its widths by height, or None (as it was)."""
    p = of(sess, d)
    if p is None:
        return None
    tall, W = f", {1e3 * d['h']:.0f} mm tall", p["widest"]
    if not W:
        return ", ".join(WD._say(*r) for r in p["runs"]) + tall
    below, above = [r for r in p["runs"] if r[0] < W[0]], [r for r in p["runs"] if r[0] >= W[0]]
    falls = bool(above) and all(w1 <= w0 + 0.0008 for (s0, w0), (_s1, w1) in zip(p["prof"], p["prof"][1:]) if W[0] <= s0 < above[0][0])
    head = f"{W[1]} mm across at its widest, {1e3 * W[0]:.0f} mm above its base"
    return ", ".join([WD._say(*r) for r in below] + [head + (", narrowing to " + WD._say(*above[0]) if falls else "")] + [WD._say(*r) for r in above[1 if falls else 0:]]) + tall


# ------------------------------------------------------------------------------------------------ where the digits meet it
@functools.lru_cache(maxsize=256)
def _paths(C, shape, digit, up) -> tuple:
    """(Z, RHO, DOWN) of a closing digit's skin about the upright through the grip point: mm over the grip point, mm beside the axis [steps, points]; how far each point's normal looks down (sine)."""
    P, N = C._skin(digit)
    u, g, Z, Q, D = np.asarray(up, float), np.asarray(C._open_points(shape)[1], float), [], [], []
    for i in range(C.STEPS):
        o, M = C._ends(shape, i)[digit]
        v = o + P @ M - g
        z = v @ u
        Z.append(1e3 * z)
        Q.append(1e3 * np.sqrt(np.maximum(0.0, (v * v).sum(1) - z * z)))
        D.append(-(N @ M) @ u)
    return tuple(np.asarray(x, np.float32) for x in (Z, Q, D))


class Shape:
    """A round thing by its widths: r_at(mm above the base) -> its radius there (mm), lean(mm) -> how much its wall leans (deg, + = narrower above)."""

    def __init__(self, prof, h_m):
        a = np.asarray([q for q in prof if q[1] > 0.0], float) * 1e3
        self.h, self.s = 1e3 * float(h_m), np.arange(0, int(1e3 * float(h_m)) + 1, dtype=float)
        self.r = np.interp(self.s, a[:, 0], 0.5 * a[:, 1])
        self.over, i = self.r, np.arange(len(self.s))
        lo, hi = np.maximum(0, i - 4), np.minimum(len(i) - 1, i + 4)
        self.lean = np.degrees(np.arctan2(self.r[lo] - self.r[hi], self.s[hi] - self.s[lo]))

    def touch(self, C, shape, up, z, start=0) -> dict | None:
        """{digit: (step, mm above the base, width there mm, lean there deg, deg the digit pushes it down)} for the grip point z mm above the base, the closing from step start on; None: a digit is in the thing
        at the start already, or one never meets it."""
        out = {}
        for f in ("thumb",) + tuple(C.S.OPPOSING.get(shape, ("index", "middle"))):
            Z, Q, D = _paths(C, shape, f, up)
            s = Z[start:] + z
            k = np.clip(np.rint(s), 0, len(self.r) - 1).astype(int)
            hit = (s >= 0.0) & (s <= self.h) & (Q[start:] <= self.r[k])
            m = np.nonzero(hit.any(1))[0]
            if not len(m) or m[0] == 0:
                return None
            j = int(m[0])
            b = np.nonzero(hit[j])[0]
            b = int(b[np.argmin(Q[start + j][b] - self.r[k[j][b]])])
            c = int(k[j][b])
            out[f] = (start + j, float(s[j][b]), 2.0 * float(self.r[c]), float(self.lean[c]), math.degrees(math.asin(max(-1.0, min(1.0, float(D[start + j][b]))))))
        return out

    def upright(self, t) -> bool:
        """All digits on one width, its wall upright there, away from the edges."""
        w = [v[2] for v in t.values()]
        return max(w) - min(w) <= 1e3 * SAME_M and all(abs(v[3]) <= LEAN_DEG and abs(v[4]) <= PUSH_DEG and EDGE_MM <= v[1] <= self.h - EDGE_MM for v in t.values())


def _step(C, shape, open_m) -> int:
    return int(math.ceil((C.STEPS - 1) * C.S.aperture_to_t(shape, open_m)))


def bands(C, T, shape, told_mm) -> list:
    """[(way, pitch, roll, shape, [heights of the grip point above the base (mm)], width there (mm))] of the right or left hand not mirrored (closing.WAYS): where the hand, open 15 mm more than the narrower part, closes on it."""
    out = []
    for way, p, r in C.WAYS:
        up = tuple(C.up_in_hand(p, r))
        for k in shape:
            got = {}
            for z in range(int(0.3 * T.h), int(T.h) + 45, STEP_MM):                # (a long thing: every height is asked, 1 to 4 s in all, once a thing)
                w0 = 2.0 * float(np.interp(z, T.s, T.r))
                t = T.touch(C, k, up, float(z), _step(C, k, 1e-3 * (w0 + 15.0)))
                if t and T.upright(t):
                    w = max(v[2] for v in t.values())
                    if w <= told_mm - 1e3 * WD.THINNER_M:
                        got.setdefault(int(round(w)), []).append(float(z))
            w = max(got, key=lambda q: len(got[q])) if got else None
            zz = sorted(z for q, v in got.items() if abs(q - w) <= 2 for z in v)
            if len(zz) > 1:                                                     # one height alone: no room for the hand to be a few mm off
                out.append((way, p, r, k, zz, w))
    return out


def far(sess, d) -> bool:
    from . import _facts as F

    p = F.at(sess, d["base"])
    return math.hypot(float(p[0]), float(p[1])) > REACH_M


def clear(sess, d, h, T, B, part=False, tried=None) -> list | None:
    """[(turn, (yaw, pitch, roll), shape, height of the grip point (action frame), openings (m))] of hand h: clear of what stands there, open and while it closes on the narrower part, by the check that refuses a move.
    Asked in the middle of its heights, then at both ends (part: a hand open part of the way, from the highest one down: deeper in, its inner links meet the thing's lip and no way is found)."""
    from rua.host2 import hand_words as HW
    from . import _facts as F, _near_ways as NW

    C, pts = F.closing(sess), F.shape_points(sess)
    a, b = F.at(sess, d["base"]), F.at(sess, d["top"])
    way = {w: (p, r) for w, p, r in C.ways_of(h)}
    for turns in TURNS:
        out = []
        from . import _part_quick as PQ                                      # HOST2_PART_QUICK: the hand alone first, all places at one go
        room = PQ.alive(sess, d, h, T, B, turns, tried) if part else None
        for t in turns:
            for w in dict.fromkeys(q[0] for q in B):
                if w == "pointing down" and t:
                    continue
                p, r = way[w]
                R = HW.rot_ypr(float(t), p, r)
                q, left = HW.quat(R), {k: (zz[::-1] if part else sorted(zz, key=lambda z: abs(z - 0.5 * (zz[0] + zz[-1]))), wide) for w1, _p, _r, k, zz, wide in B if w1 == w}
                up = tuple(C.up_in_hand(*{x: (y, v) for x, y, v in C.WAYS}[w]))
                n = max((len(zz) for zz, _w in left.values()), default=0)
                for i in (range(0, n, 2) if part else (0, -1, -2)):
                    ask = {k: zz[i] for k, (zz, _w) in left.items() if (len(zz) > i if part else len(zz) >= 1 - i)}
                    if not ask:
                        break
                    if room is not None and not (ask := {k: z for k, z in ask.items() if (t, w, k, z) in room}):
                        continue
                    s = {k: z / T.h for k, z in ask.items()}
                    at = {k: (HW.shift([a[j] + s[k] * (b[j] - a[j]) for j in range(3)], q, C.of_hand(pts[k], h), -1.0), HW.rot(q)) for k in ask}
                    got = sess.ad.openings(sess.bs, h, at, **({"tried": tried} if tried else {}))
                    if got is None:
                        return None
                    v = {}
                    for k in ask:                                                    # open wider than all it goes past from above (a beaker's lip and spout), and closing on the wall from there
                        for o in got.get(k) or []:
                            x = T.touch(C, k, up, ask[k], _step(C, k, o))
                            if x and T.upright(x) and 1e3 * o >= 4.0 + 2.0 * float(T.over[int(min(q[1] for q in x.values())):].max()):
                                v.setdefault(k, []).append(o)
                    v = {k: x for k, x in NW.roomy(sess.ad, sess.bs, h, at, v).items() if x}
                    if v:
                        z = {k: a[2] + s[k] * (b[2] - a[2]) for k in v}
                        for k in v:                                                  # and while it closes: by the hand's own look (2 mm of air), or, where only a hand open part of the way fits, by the refusing check
                            if part:
                                air = [z[k] if all(round(1e3 * o) in {round(1e3 * q) for q in got[k]} for o in (1e-3 * tried[k][0], min(v[k]))) else None]
                            else:
                                air = sess.ad.low_clear(sess.bs, h, [a[j] + s[k] * (b[j] - a[j]) for j in (0, 1)], [z[k]], [(k, C.of_hand(pts[k], h), HW.rot(q))], 1e-3 * left[k][1], (d["n"], f"{d['n']}_cap"), {k: min(v[k])}, True)      # True: palm and first finger links clear of the thing itself too
                            if air is None:
                                return None
                            if air[0] is not None:
                                out.append((t, (t, p, r), k, z[k], v[k]))
                                left.pop(k)
                    if not left:
                        break
        if out:
            return out
    return []


PART_ENV = "HOST2_PART_OPEN_WAYS"


def in_call_words() -> bool:
    return (os.environ.get("HOST2_MOVE_OPEN") or "0") == "1"         # without it move cannot take shape and value: the words of before (HandBody.open_words)


class Part(list):
    """The openings (m) of a hand open part of the way, with HOST2_MOVE_OPEN=1 (move takes shape and value) said in the call's own words: "shape pinch, value 0.07 (65 to 70 mm open)".  12-24: as
    "pinch open 65 to 70 mm (value 0.03 to 0.11)" the opening came in 0 of 560 first answers of run5's policy while move could not take it, in 62 of 100 when it could, in 81 of 100 said this way."""

    def say(self, k, tried_mm) -> str:
        mm, runs = sorted({round(1e3 * float(o), 1) for o in self}), []
        for x in mm:                                     # runs of openings tried one after the other (every 5 mm): the middle of a list with a hole in it could be one that touches
            if runs and x - runs[-1][-1] <= 5.5:
                runs[-1].append(x)
            else:
                runs.append([x])
        run, most = max(runs, key=lambda r: (r[-1] - r[0], r[-1])), float(tried_mm[-1])      # single ones far apart (55, 75 mm): the wider, it leaves the thing more room; never a value between two that nobody checked
        val = lambda x: f"{max(-1.0, min(1.0, 2.0 * x / most - 1.0)):.2f}"  # noqa: E731
        wide = f"{run[0]:.0f}" + (f" to {run[-1]:.0f}" if len(run) > 1 else "") + " mm"
        return f"shape {k}, value {val(0.5 * (run[0] + run[-1]))} ({wide} open)"


def part_on() -> bool:
    return (os.environ.get(PART_ENV) or "0") not in ("0", "")


def part_open(sess, d, h, wide_m) -> list | None:
    """12-24 (HOST2_PART_OPEN_WAYS=1, default 0): _clear_turn.ways_in found no way: it asks the hand open all the way only (low_clear).  The same question for a hand that is open part of the way, over the heights at
    which its digits then meet the thing: the 50 mm beaker between the ice bath's rim (32 mm over the beaker's top): "no hand stands clear", yet a pinch open 67 mm, palm down, pitch 15, has it (6 of 6).
    (Asked every 5 mm of opening: 75 mm touches the bath's rim, 55 mm the beaker's lip of 57 to 64 mm, 60 to 70 mm goes.)  In ways_in's own form.  None: the body does not say."""
    from . import _facts as F

    C, pts = F.closing(sess), F.shape_points(sess)
    if not pts or not all(hasattr(C, x) for x in ("_skin", "_ends", "S", "WAYS")):
        return []
    d = dict(d, top=d["cap"]["hi"]) if d.get("cap") and d["cap"].get("on") else d
    if far(sess, d):
        return []
    high, mm = float(np.linalg.norm(np.asarray(d["top"], float) - np.asarray(d["base"], float))), 1e3 * float(wide_m)
    kept, key = sess.__dict__.setdefault("_part_open", {}), (d["n"], round(high, 3))
    if key not in kept:
        T, thin = Shape([(0.0, wide_m), (high, wide_m)], high), F.thin_for(C, C.low_table(), wide_m)
        try:                                                                                          # what the hand goes past from above: a lip, a spout
            prof = WD.measure(sess, d) if mm <= 1e3 * WIDEST_M and not (d.get("cap") and d["cap"].get("on")) else None
            T.over = Shape(prof, high).r if prof and any(q[1] > 0.0 for q in prof) else T.r
        except Exception as exc:  # noqa: BLE001 - as a thing of one width
            print(f"[rua] neck: not measured: {exc!r}"[:300], flush=True)
        kept[key] = (T, bands(C, T, [k for k in C.low_table() if k not in thin], 1e6))
    r = clear(sess, d, h, *kept[key], part=True, tried={k: (int(mm), *range(5 * math.ceil((mm + 4.0) / 5.0), int(mm) + 45, 5)) for k in C.low_table()})
    return r if not r or not in_call_words() else [(*w[:4], Part(w[4])) for w in r]


def robot(sess) -> list:
    """HOST2_NECK_HAND=1, default 0: how the scene paths of the robot's own body begin.  A training start puts the open hand round the neck: 37 mm open its fingers stand within the 12 mm that covered()
    looks at, and were taken for a thing that sits there: no hold was named (run6, 50 mL flask in the ice bath: 5 of 18 first messages of the swirl, all 5 took a hold that does not carry it)."""
    if os.environ.get("HOST2_NECK_HAND", "0") != "1":
        return []
    from . import _facts as F
    return F.robot_root(sess)


def covered(sess, d, lo, hi, w_mm) -> bool:
    """Something else sits round the part from lo to hi m above its base (a reflux tube screwed on the flask's neck by its cap): the digits would meet that."""
    from rua.isaac import clearance as CL, observe as OB

    own = WD._own(sess.inner, d["n"])
    o, a, b = np.asarray(OB.env_origin(sess.inner), float), np.asarray(d["axis"], float), np.asarray(d["base"], float)
    a = a / np.linalg.norm(a)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u, out = u / np.linalg.norm(u), 0.5e-3 * w_mm + 0.012
    me = tuple(robot(sess))
    return any(not (WD._is(x[1], own) or WD._is(x[2], own) or bool(me) and (str(x[1]).startswith(me) or str(x[2]).startswith(me))) for s in np.linspace(lo + 0.002, hi - 0.002, 5) for w in (u, -u, np.cross(a, u), -np.cross(a, u)) for x in CL._rays(b + a * s + o + w * out, -w, 0.012))


def slopes(sess, d, T) -> list:
    """["yaw_deg 0, pitch_deg 90, roll_deg 0: power at z 1.054"] of the ways named by _near_ways (kept in sess._turned_in) at which a digit meets a wall that leans more than LEAN_DEG or the digits meet other widths."""
    from . import _facts as F
    C, a, b, out = F.closing(sess), F.at(sess, d["base"]), F.at(sess, d["top"]), []
    for (n, h), got in (sess.__dict__.get("_turned_in") or {}).items():
        for w in (got or (0, ()))[1] if n == d["n"] else ():
            up = {(p, r): tuple(C.up_in_hand(*next((p1, r1) for w1, p1, r1 in C.WAYS if w1 == wn))) for wn, p, r in C.ways_of(h)}.get((w[1][1], w[1][2]))
            t = None if up is None else T.touch(C, w[2], up, 1e3 * float(d["h"]) * (w[3] - a[2]) / max(1e-6, b[2] - a[2]), _step(C, w[2], max(w[4])))
            if t and not T.upright(t):
                out.append((w, t))
    return out


def line(sess, cid, d, alone=False) -> str:
    """The sentence behind the heights; "" when there is nothing to say.  alone: there are no heights before it, and the step is no pick."""
    from . import _clear_turn as CT, _facts as F
    p = of(sess, d, alone) if not d["held"] and d["tilt"] < 5.0 else None
    C, pts = F.closing(sess), F.shape_points(sess)
    if p is None or not pts or not all(hasattr(C, x) for x in ("_skin", "_ends", "S", "WAYS")) or not hasattr(sess.ad, "openings") or not hasattr(sess.ad, "low_clear"):
        return ""
    kept = sess.__dict__.setdefault("_neck_ways", {})
    told, T = 2e3 * float(d["r"]), Shape(p["prof"], d["h"])
    wide_top = any(hi is None and told - w < 1e3 * WD.THINNER_M for _lo, hi, w in p["runs"])            # a funnel: its widest part is the one on top, the holds named before are on it
    if d["n"] not in kept and wide_top:
        kept[d["n"]] = []
    if d["n"] not in kept:
        thin = F.thin_for(C, C.low_table(), 1e-3 * min(w for _a, _b, w in p["runs"]))
        kept[d["n"]] = bands(C, T, [k for k in C.low_table() if k not in thin], told)
    B = kept[d["n"]]
    head = "" if alone else f" These heights are for a wall that is {told:.0f} mm across from its base to its top."
    s = [] if alone else slopes(sess, d, T)
    if s:
        lean = max(abs(v[3]) for _w, t in s for v in t.values())
        lo, hi = min(v[2] for _w, t in s for v in t.values()), max(v[2] for _w, t in s for v in t.values())
        head += f" At the ways named here the digits meet it where it is {lo:.0f} to {hi:.0f} mm across" + (f", its wall leaning up to {lean:.0f} deg" if lean > LEAN_DEG else "") + (" (" + "; ".join(sorted({f"pitch_deg {w[1][1]:.0f}, {w[2]}" for w, _t in s})) + ")" if len(s) < sum(len((g or (0, ()))[1]) for (n, _h), g in sess._turned_in.items() if n == d["n"]) else "") + "."
    if not B:
        return head if s or not wide_top else ""
    width, said = max({b[5] for b in B}, key=lambda w: sum(len(b[4]) for b in B if abs(b[5] - w) <= 2)), []
    B = [b for b in B if abs(b[5] - width) <= 2]
    lo, hi, _w = min((q for q in p["runs"] if q[2] <= told - 1e3 * WD.THINNER_M), key=lambda q: abs(q[2] - width))
    if covered(sess, d, max(lo, 1e-3 * min(b[4][0] for b in B) - UNDER_M), float(d["h"]) if hi is None else hi, width):      # only where digits meet it: a syringe's foot stands 2 mm in the bench's top
        return head
    part = f"its {min((w for _a, _b, w in p['runs']), key=lambda w: abs(w - width))} mm part, where its wall is upright,"
    if far(sess, d):                                                                                # before the robot has walked there: the heights alone
        z0, by = F.at(sess, d["base"])[2], {}
        for way, _p, _r, k, zz, _w in B:
            by.setdefault(way, []).append((k, zz))
        ways = sorted(by, key=lambda w: -sum(q[-1] - q[0] for _k, q in by[w]))[:SAID]
        return head + f" With its grip point on the axis of {cid} a hand closes with all its digits on {part} at (no look at what stands round it): " + "; ".join(
            f"{w}: " + ", ".join(f"{k} z {z0 + 1e-3 * q[0]:.3f} to {z0 + 1e-3 * q[-1]:.3f}" for k, q in by[w]) for w in ways) + "."
    top = F.at(sess, d["top"])
    hands = sorted((h for h in ("left", "right") if h in tuple(sess.ad.hands(sess.bs))), key=lambda h: (h == "left") != (top[1] >= 0.0))
    for h in hands:
        w = clear(sess, d, h, T, B)
        if w is None:
            return head
        if w:
            keys = list(dict.fromkeys(x[1] for x in w))[:SAID]
            most = getattr(sess.ad, "TRIED_MM", None) or {}
            said.append((h, [(*x[:4], Part(x[4])) if in_call_words() and most.get(x[2]) else x for x in w if x[1] in keys]))      # in the call's words, open all the way too: as "nip at z" the syringe was gone at with the hand as it was, the nip
            #   named only at the closing, in 27 of 48 first answers (it_0001); as "shape nip, value 1.00 (46 mm open) at z" in 11 of 48; the flask as told 92 and 97 of 108
    if not said:
        return head + f" No hand was found that closes with all its digits on {part} and stands clear with the rest of it, of {cid} itself too (fingers forward or turned about the vertical by 30, 60 or 90 deg)."
    from . import _cold as CR
    from . import _open_now as ON                                                 # (HOST2_OPEN_NOW)
    ways = CR.by_hand({h: CT.by_ways(v, None, sess.ad) for h, v in said}) if CR.on() else ". ".join(f"{h.capitalize()} hand: {CT.say_ways(v, None, sess.ad)}" for h, v in said)
    return head + f" With its grip point on the axis of {cid} a hand stands clear (the way there not looked at) and closes with all its digits on {part} at: {ways}." + ON.said(sess, d, said, f" on that {part.split(' mm part')[0].removeprefix('its ')} mm part")
