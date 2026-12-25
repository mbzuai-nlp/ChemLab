"""HOST2_GRIP_BAND=1 (default 0): how HIGH a hand's grip point may be on a thing for thumb and finger both to press on its SIDE, beside the lowest height the facts tell;
for a thing that lies on its side the angle between its length and the line on which the hand closes, and the heights at which both digits press on its sides.

Why: 2,767 recorded lifts of 30 mm or more with thumb and a finger on the pick's thing (run2, run3, the pair test, the exams): 651 left it where it was.  With a level hand the index finger's end comes 7 mm
(nip, 17 mm wide) to 18 mm (tip, 30 mm) higher than the grip point, the thumb's lower; higher than high() below the finger sits on the top edge and pushes the thing down: of the standing tubes
and vials 12 to 30 mm wide 131 of 397 stayed there, 41 of 414 below it (same thing, digits, shape, place: odds 9.4, z 8.6).  Things that lay:
fingers across the length and both pushes within 10 deg of one line 48 of 64 came up, 20 deg or more off it 8 of 71; fingers along the length 14 of 168.  The facts told the lowest height only ("tip 0.987" for a tube with its rim at 1.007, where tip meets the side at no height at all).

Everything is worked out from the hand's own shape (closing.meets, closing._skin / _ends of the body), nothing from a try.  No advice.  Not said: things thinner than 10 mm (an NMR tube came up in 40 of 40 closings
over the band) or wider than 32 mm (crucibles: their wall slants), a capped thing that lies, power.  With its cap on the side is the glass under the cap (an earlier check: 2 mL vials with both digits
on the glass 71 of 93 came along, on glass and cap 50 of 116, the index on the cap only 3 of 20)."""
from __future__ import annotations

import functools
import math
import os

ENV = "HOST2_GRIP_BAND"
MAX_DEG, UNDER_MM, UPPER_MM = 16.0, 3.0, 60.0          # a digit that pushes further down than this, or touches nearer to the top edge, is on the edge; only the upper 60 mm of a thing are looked at
THIN_MM, WIDE_MM, TALL_M = 10.0, 32.0, 0.2             # straight round walls: tubes and vials of 12 to 30 mm; a crucible (45 mm, slanted wall) came up in 18 of 21 grips of tip where this would say "at no height"; the AutoSorb cell (308 mm) is thinner above its bulb
LEAN_DEG, INTO_MM = 12.0, 1.0                          # lying: how far off the line between the two touches each push may be; how far a finger's skin may be in what the thing lies on
LIES_DEG, STANDS_DEG = 60.0, 20.0
KINDS = ("pick", "place", "pour", "uncap", "recap")
NEAR_M, OVER_M = 0.060, 0.050                          # the line of every turn: a hand this near to the thing's middle line, no higher over its top than that
SHAPES = ("nip", "tip", "pinch", "tripod")
WAY_WORDS = {"palm sideways": "palm left or right", "pitch 15": "palm down with pitch_deg 15", "pitch 45": "palm down with pitch_deg 45"}


NOWHERE = ("in no shape below its top", "in no shape more than 6 mm below its top", "All of these are above its top")      # low_line's own words


def on() -> bool:
    return os.environ.get(ENV, "0") == "1"


def note(d, shape, way, z) -> None:
    """low_line's own number for a shape and a way, kept for the line below (nothing with the switch at 0)."""
    if (on() or os.environ.get("HOST2_LOW_AS_NOW", "0") == "1") and isinstance(d, dict) and z is not None:       # the second: an earlier check, _low_now.py reads the same numbers
        t = d.setdefault("_lows", {})
        t[(shape, way)] = min(float(z), t.get((shape, way), 9.0))


# ------------------------------------------------------------------------------------------------------------------------ the hand's geometry
def _key(up) -> tuple:
    return tuple(round(float(x) / 0.02) * 0.02 for x in up)


def cap_of(cap, wide_mm) -> tuple | None:
    """(width, height) in mm of a cap that is on and WIDER than the body under it, for high(); None: no such cap, a finger that comes down beside the wall does not meet it."""
    if not (cap and cap.get("on") and cap.get("r")) or 2e3 * float(cap["r"]) <= float(wide_mm) + 1.0:
        return None
    return float(round(2e3 * float(cap["r"]))), float(round(1e3 * float(cap.get("h") or 0.0))) or 20.0


@functools.lru_cache(maxsize=512)
def _past_cap(C, shape, up, wide_mm, cap) -> tuple:
    """For each mm (0 .. UPPER_MM) of the grip point under the lower edge of a cap wider than the body: do the closing thumb and a finger facing it both meet the body's wall before the cap?
    high() knows the body only.  A finger comes down beside it from above and meets the wider cap's edge first: a 50 mL tube (30 mm, cap 34) was told "nip 0.978 to 0.984, both on its side under its cap"
    and closed at 0.978 to 0.985 the index was on the cap in 4 of 4 (run4, the rehearsal of next_g4), and the lift left the tube behind."""
    import numpy as np

    C = C._shared() if hasattr(C, "_shared") else C
    S = C.S
    r, R, tall = 0.5e-3 * wide_mm, 0.5e-3 * cap[0], 1e-3 * cap[1]
    u, g, o = np.asarray(up, float), np.asarray(C._open_points(shape)[1], float), 1e-3 * np.arange(int(UPPER_MM) + 1)
    near = int((C.STEPS - 1) * S.aperture_to_t(shape, min(S.SHAPES[shape]["aperture"][0][1], 2.0 * R + 0.030)))
    first = {}
    for f in ("thumb",) + tuple(S.OPPOSING.get(shape, ("index", "middle"))):
        P, _n = C._skin(f)
        left, at = np.ones(len(o), bool), np.zeros(len(o), int)               # 0 meets neither, 1 the wall first, 2 the cap first
        for i in range(C.STEPS):
            if i < near and i % 3:
                continue
            o0, M = C._ends(shape, i)[f]
            d = o0 + P @ M - g
            z = d @ u
            rho = np.sqrt(np.maximum(0.0, (d * d).sum(1) - z * z))
            near_it = rho <= R
            if not near_it.any():
                continue
            h, q = z[near_it][None, :] - o[:, None], rho[near_it][None, :]    # over the cap's lower edge
            on_cap, on_wall = left & ((h >= 0.0) & (h <= tall)).any(1), left & ((h < 0.0) & (q <= r)).any(1)
            at[on_cap], at[on_wall & ~on_cap] = 2, 1
            left &= ~(on_cap | on_wall)
            if not left.any():
                break
        first[f] = at
    fs = [v for f, v in first.items() if f != "thumb"]
    return tuple(bool(first["thumb"][k] == 1 and any(v[k] == 1 for v in fs)) for k in range(len(o)))


@functools.lru_cache(maxsize=4096)
def _high(C, shape, up, wide_mm, high_mm, cap=None):
    if cap is not None and (hasattr(C, "_skin") or hasattr(C, "_shared")):
        u = _high(C, shape, up, wide_mm, high_mm)
        ok = () if u is None else _past_cap(C, shape, up, wide_mm, cap)
        return next((float(max(u, k)) for k in range(len(ok)) if k >= u and k <= high_mm and ok[k]), None)
    m = C.meets(shape, wide_mm, high_mm, up)
    if not m:
        return None
    ok = []
    for o, row in m["rows"].items():
        t, f = row.get("thumb"), [v for k, v in row.items() if k != "thumb" and v]
        if t and f:
            f = min(f, key=lambda v: abs(v[1]))
            if max(abs(t[1]), abs(f[1])) <= MAX_DEG and max(t[2], f[2]) <= 0.5 * high_mm - UNDER_MM:
                ok.append(o)
    return 0.5 * high_mm - max(ok) if ok else None


def high(C, shape, up, wide_mm, high_mm, cap=None) -> float | None:
    """How far under the top (mm) the grip point has to be at least for thumb and finger both to press on the side of an upright round thing on the grip point's axis; None: at no height.
    up: the vertical in the left hand's frame (closing.up_in_hand; a right hand: its y negated).  cap: cap_of() of a thing whose cap is on (the top is then the cap's lower edge)."""
    if shape not in SHAPES or not hasattr(C, "meets"):
        return None
    return _high(C, shape, _key(up), float(round(wide_mm)), float(round(min(high_mm, UPPER_MM))), *(() if cap is None else (cap,)))


@functools.lru_cache(maxsize=4096)
def _across(C, shape, up, wide_mm):
    import numpy as np

    C = C._shared() if hasattr(C, "_shared") else C                 # the second body's module: the same code with its own fingers in it
    S = C.S
    if shape not in S.SHAPES or 1e3 * S.SHAPES[shape]["aperture"][0][1] < wide_mm + 3.0:
        return None
    u, g, r = np.asarray(up, float), np.asarray(C._open_points(shape)[1], float), 0.5e-3 * wide_mm
    u = u / np.linalg.norm(u)
    x = np.cross([0.0, 1.0, 0.0], u)                                # level, the way the fingers point
    if np.linalg.norm(x) < 0.5:                                      # palm sideways: it does not close along the bench
        return None
    x /= np.linalg.norm(x)
    overs = range(-8, 25)
    o = 1e-3 * np.asarray(list(overs), float)
    near = int((C.STEPS - 1) * S.aperture_to_t(shape, min(S.SHAPES[shape]["aperture"][0][1], 2.0 * r + 0.030)))
    low, at = np.full(len(o), 9.0), {}
    for f in ("thumb",) + tuple(S.OPPOSING.get(shape, ("index", "middle"))):
        P, _n = C._skin(f)
        left, t = np.ones(len(o), bool), [None] * len(o)
        for i in range(near, C.STEPS):
            o0, M = C._ends(shape, i)[f]
            q = o0 + P @ M - g
            z, a = q @ u, q @ x
            low[left] = np.minimum(low[left], float(z.min()) + o[left])       # the lowest point of this digit on its way to the touch
            near_it = np.abs(a) <= r                                     # only these points can touch it: 20 times quicker than all of them
            if near_it.any():
                a, z, K = a[near_it], z[near_it], np.nonzero(left)[0]
                rho = np.hypot(a[None, :], z[None, :] + o[K][:, None])
                for k, b, d in zip(K, rho.argmin(1), rho.min(1)):
                    if d <= r:
                        t[k], left[k] = (math.degrees(math.atan2(float(z[b] + o[k]), abs(float(a[b])))), a[b] > 0), False
            if not left.any():
                break
        at[f] = t
    ok = []
    for k, over in enumerate(overs):
        t, fs = at["thumb"][k], [v[k] for f, v in at.items() if f != "thumb" and v[k]]
        if t and any(v[1] != t[1] and abs(v[0] + t[0]) <= 2.0 * LEAN_DEG for v in fs) and 1e3 * low[k] >= -0.5 * wide_mm - INTO_MM:
            ok.append(over)
    return (min(ok), max(ok)) if ok else None


def across(C, shape, up, wide_mm) -> tuple | None:
    """(lowest, highest) height of the grip point over the axis (mm) of a round thing that LIES across the closing line at which thumb and finger press against each other on its sides and
    no finger reaches into what it lies on; None: at no height."""
    if shape not in SHAPES or not (hasattr(C, "_skin") or hasattr(C, "_shared")):
        return None
    return _across(C, shape, _key(up), float(round(wide_mm, 0)))


def angle(ends, x) -> float | None:
    """deg between a lying thing's length and the direction the hand's fingers point (along which it closes), 0 .. 90, seen from above."""
    dx, dy = ends[1][0] - ends[0][0], ends[1][1] - ends[0][1]
    n, m = math.hypot(dx, dy), math.hypot(x[0], x[1])
    return None if n < 1e-3 or m < 0.3 else math.degrees(math.acos(min(1.0, abs(dx * x[0] + dy * x[1]) / (n * m))))


def _up_of(ypr, hand) -> tuple:
    p, q = math.radians(float(ypr[1])), math.radians(float(ypr[2]))
    up = (-math.sin(p), math.cos(p) * math.sin(q), math.cos(p) * math.cos(q))      # the last row of Rz(yaw) Ry(pitch) Rx(roll): the vertical in the hand's own frame
    return (up[0], -up[1] if hand == "right" else up[1], up[2])


def within(C, poses, lo, hi, wide_m, lies) -> list:
    """_pose.py's list of poses at a thing (lo, hi: its two ends) with the heights of this file: a pose higher than both digits press on the side is lowered to that height, one with no such height is
    left out.  0: the list as it is."""
    wide = 1e3 * float(wide_m)
    if not on() or not THIN_MM <= wide <= WIDE_MM or not hasattr(C, "meets"):
        return poses
    out, seen = [], set()
    for q in poses:
        if q["shape"] in SHAPES:
            up, z = _up_of(q["ypr"], q["hand"]), q["p"][2]
            if lies:
                v, m = across(C, q["shape"], up, wide), 0.5 * (lo[2] + hi[2])
                if v is None:
                    continue
                q = dict(q, p=[q["p"][0], q["p"][1], min(max(z, m + 1e-3 * v[0]), m + 1e-3 * v[1])])
            else:
                v, top, foot = high(C, q["shape"], up, wide, 1e3 * abs(hi[2] - lo[2])), *((hi, lo) if hi[2] >= lo[2] else (lo, hi))
                if v is None:
                    continue
                if z > top[2] - 1e-3 * v:
                    z = max(foot[2], top[2] - 1e-3 * v)
                    k = (z - foot[2]) / max(1e-6, top[2] - foot[2])
                    q = dict(q, p=[foot[0] + k * (top[0] - foot[0]), foot[1] + k * (top[1] - foot[1]), z])
        key = (q["hand"], q["shape"], *(round(float(x), 3) for x in (*q["p"], *q["ypr"])))
        if key not in seen:
            seen.add(key)
            out.append(q)
    return out


# ------------------------------------------------------------------------------------------------------------------------ the facts at the start
def _ways(C):
    return [(w, C.up_in_hand(p, r)) for w, p, r in C.WAYS]


def behind(sess, cid, d, s) -> str | None:
    """low_line's sentence with this one behind it, at a pick; as it was otherwise."""
    from . import _taking as TK                                              # HOST2_TAKE_FACTS: a pick, or a swirl, which begins with one

    if not on() or not TK.takes(sess):
        return s
    if s and float(d.get("tilt") or 0.0) < STANDS_DEG and any(w in s for w in NOWHERE) and not d.get("_lows"):      # "in no shape below its top" and heights behind it: 34 of run4's 445 picks
        if hasattr(sess, "__dict__"):
            sess.__dict__.setdefault("_band_none", {})[cid] = _at(sess, d)
        return s
    try:
        t = line(sess, cid, d)
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] band: not asked: {exc!r}"[:300], flush=True)
        t = ""
    return (s + " " + t if s else t) if t else s


def _at(sess, d) -> list:
    from . import _facts as F

    return F.at(sess, d["base"])


def line(sess, cid, d) -> str:
    """The sentence behind low_line's, or "" (nothing to say of this thing)."""
    from . import _facts as F

    C = F.closing(sess)
    cap = d.get("cap")
    if C is None or d.get("held") or not d.get("r") or not hasattr(C, "meets") or float(d.get("h") or 0.0) > TALL_M:
        return ""
    wide = 2e3 * float(d["r"])
    if not THIN_MM <= wide <= WIDE_MM:
        return ""
    lo, hi, capped = F.at(sess, d["base"]), F.at(sess, d["top"]), bool(cap and cap["on"])
    if float(d.get("tilt") or 0.0) >= LIES_DEG:
        return "" if capped else lying_words(C, cid, lo, hi, wide)
    if capped:
        hi = F.at(sess, cap["lo"])
    return standing_words(C, cid, max(lo[2], hi[2]), 1e3 * abs(hi[2] - lo[2]), wide, d.get("_lows"), getattr(C, "between_fingers", None), capped, cap_of(cap, wide), d.get("_lows_ring")) if float(d.get("tilt") or 0.0) < STANDS_DEG else ""


def standing_words(C, cid, top_z, tall_mm, wide, lows=None, gap=None, capped=False, over=None, ring=None) -> str:
    from . import _apart_grip as _AG

    T, out, none = C.low_table(), [], []
    alone = False                                                    # HOST2_BAND_ALONE: lows: heights over what stands round it, taken as a wall all round; a hand that comes from a free side gets lower
    if lows and ring and os.environ.get("HOST2_BAND_ALONE", "0") == "1":      # ring: only heights reckoned from what stands round it; those asked with the hand in a rack are true (PLGA k 128, a tube in the Ignite's clip: "none. At no height: .. nip"; run6 took it with nip, 2 of 2)
        lows, had = None, {k: v for k, v in lows.items()}
        alone = any(cut_(C, s, up, wide, tall_mm, over, top_z, had.get((s, w))) for w, up in _ways(C) for s in SHAPES if s in T)
    for w, up in _ways(C):
        ok, no = [], []
        for s in SHAPES:
            if s not in T or T[s]["opens_mm"] < wide + 3.0 or gap and gap(s, w, 1e-3 * wide) or lows and (s, w) not in lows:
                continue
            u = high(C, s, up, wide, tall_mm, over)
            z = None if u is None else top_z - 1e-3 * u
            if z is None or lows and z < lows[(s, w)] - 0.001:
                no.append(s)
            else:
                ok.append(f"{s} {z:.3f}" + _AG.tag(C, s, up, wide))                       # HOST2_GRIP_APART: how far apart the two press there
        if ok:
            out.append(f"{WAY_WORDS.get(w, w)}: {', '.join(ok)}" + (f" ({' and '.join(no)} at no height)" if no else ""))
        elif no:
            none.append(f"{WAY_WORDS.get(w, w)}: {' and '.join(no)}")
    if not out and not none:
        return ""
    return (f"HIGHEST height of the grip point at which thumb and finger both press on the side of {cid}, {UNDER_MM:.0f} mm or more under its {'cap' if capped else 'top edge'} (with a level hand the index finger's end closes "
            "higher than the grip point): " + ("; ".join(out) if out else "none") + (f". At no height: {'; '.join(none)}" if none else "")
            + (". Some mm higher a finger is on the cap." if capped else f". Some mm higher a finger's end is on the edge and pushes {cid} down instead of holding it.")
            + (f" These are heights at {cid} alone; {ring_words(ring)}." if alone else ""))


def ring_words(ring) -> str:
    """What stands round it: how many of the lines looked along meet it, and how high it reaches (_facts.holder_top; without its count: the height alone)."""
    return f"{ring['name']} stands round it on {ring['sides']} of {ring['of']} sides, up to z {ring['z']:.3f}" if ring.get("sides") else f"what stands round it reaches up to z {ring['z']:.3f}"


def cut_(C, shape, up, wide, tall_mm, over, top_z, low) -> bool:
    """Was this height left out for what stands round the thing?"""
    u = None if low is None else high(C, shape, up, wide, tall_mm, over)
    return u is not None and top_z - 1e-3 * u < low - 0.001


def lying_words(C, cid, lo, hi, wide) -> str:
    yaw, z, T = math.degrees(math.atan2(hi[1] - lo[1], hi[0] - lo[0])), 0.5 * (lo[2] + hi[2]), C.low_table()
    yaw = (yaw + 90.0) % 180.0 - 90.0                               # a line, not an arrow: -90 .. 90
    turn = yaw - 90.0 if yaw > 0.0 else yaw + 90.0
    rows = []
    for w, up in _ways(C):
        v = [(s, across(C, s, up, wide)) for s in SHAPES[:2] if s in T and T[s]["opens_mm"] >= wide + 3.0]
        v = [f"{s} {z + 1e-3 * q[0]:.3f} to {z + 1e-3 * q[1]:.3f}" for s, q in v if q]
        if v:
            rows.append(f"{WAY_WORDS.get(w, w)}: {', '.join(v)}")
    return (f"{cid} lies: {wide:.0f} mm thick, its axis at z {z:.3f}, its length along yaw_deg {yaw:.0f}. Nip and tip close along the line the fingers point: with yaw_deg {yaw:.0f} toward its two ends, "
            f"with yaw_deg {turn:.0f} (or {turn - 180.0 if turn > 0 else turn + 180.0:.0f}) across it. "
            + ("Heights of the grip point at which thumb and index finger, across it, press on its two sides and no finger is in what it lies on: " + "; ".join(rows) + "." if rows else "Across it, at no height do both press on its two sides."))


# ------------------------------------------------------------------------------------------------------------------------ every turn: the hand as it is turned now
def add(sess, d) -> None:
    """d["band"] = {hand, shape(s), z now, ..} for the free hand next to the thing of a pick; nothing when no hand is near, or the thing is in a hand.  Of the thing of a place, pour, uncap or recap too
    while it lies on its side in no hand (run3: of 74 lifts in those verbs with the two pushes 45 deg or more off one line 39 left it where it was, in line 8 of 55; of the 47 left 25 lay)."""
    from . import _facts as F
    from . import _pose

    if d.get("kind") not in KINDS or d.get("hand") or d.get("held") or not d.get("name"):
        return
    it = F.item(sess, d["name"]) or {}
    cap, tilt = it.get("cap"), float(it.get("tilt") or 0.0)
    capped = bool(cap and cap["on"])
    if not it.get("r") or it.get("held") or float(it.get("h") or 0.0) > TALL_M or capped and tilt >= STANDS_DEG or d["kind"] != "pick" and tilt < LIES_DEG:
        return
    lo, hi = F.at(sess, it["base"]), F.at(sess, cap["lo"] if capped else it["top"])
    C, wide = F.closing(sess), 2e3 * float(it["r"])
    if C is None or not THIN_MM <= wide <= WIDE_MM or not hasattr(C, "meets"):
        return
    H = sess.ad.observe(sess.bs).get("hands") or {}
    best = None
    for h in _pose.free(sess):
        p = [float(x) for x in F.model_xyz(sess, h)]
        side = _beside(lo, hi, p)
        if side <= NEAR_M and p[2] <= max(lo[2], hi[2]) + OVER_M and (best is None or side < best[0]):
            best = (side, h, p)
    if best is None:
        return
    _s, h, p = best
    quat = (H.get(h) or {}).get("quat_xyzw")
    R = _rot(quat)
    if R is None:
        return
    up = [R[2][0], -R[2][1] if h == "right" else R[2][1], R[2][2]]
    now = (H.get(h) or {}).get("shape")
    d["band"] = measured(C, lo, hi, wide, tilt, h, p, [R[0][0], R[1][0]], up, [now] if now in SHAPES else list(SHAPES[:2]), cap_of(cap, wide))
    if d["band"] and not d["band"]["lies"]:
        _with_lowest(sess, C, d, lo, quat, h)
    if d["band"]:
        d["band"].update(capped=capped, whose="its" if d["kind"] == "pick" else f"{d['name']}'s")


def _with_lowest(sess, C, d, at, quat, hand) -> None:
    """a highest height under the lowest of the start's line is no height, and a turn that gets below the top in no shape is _low_now.py's to tell: never both, never one
    against the other.  vial_2ml on its pad, left hand palm right: "nip at z 0.926 or lower" where the facts say that nip and tip end over its top there."""
    from rua.host2 import hand_words as HW
    from . import _low_now as LN

    keep = getattr(sess, "__dict__", {})
    none = keep.get("_band_none", {}).get(d["name"])
    if none is not None and math.dist(none, at) <= LN.MOVED_M:                     # its facts say "in no shape below its top"
        d["band"] = None
        return
    low = LN.lowest(sess, C, d["name"], at, HW.angles(quat), hand)
    if low is None:                                                               # moved, or a turn the start's line does not speak of
        return
    top, rows = keep["_low_kept"][d["name"]]["top"], {}
    for s, z in d["band"]["rows"].items():
        if s in low and low[s] <= top - LN.UNDER_M:
            rows[s] = z if z is not None and z >= low[s] - 0.001 else None
    if rows:
        d["band"]["rows"] = rows
    else:
        d["band"] = None


def measured(C, lo, hi, wide, tilt, hand, p, x, up, shapes, over=None) -> dict | None:
    T = C.low_table()
    shapes = [s for s in shapes if s in T and T[s]["opens_mm"] >= wide + 3.0]
    if not shapes:
        return None
    if tilt >= LIES_DEG:
        z = 0.5 * (lo[2] + hi[2])
        q = {s: across(C, s, up, wide) for s in shapes}
        return dict(hand=hand, lies=True, angle=angle((lo, hi), x), z=round(p[2], 3), rows={s: None if v is None else (round(z + 1e-3 * v[0], 3), round(z + 1e-3 * v[1], 3)) for s, v in q.items()})
    if tilt >= STANDS_DEG:
        return None
    top = max(lo[2], hi[2])
    q = {s: high(C, s, up, wide, 1e3 * abs(hi[2] - lo[2]), over) for s in shapes}
    from . import _apart_grip as _AG

    ap = {s: _AG.slope(C, s, up, wide) for s, v in q.items() if v is not None} if _AG.on() else {}              # (HOST2_GRIP_APART)
    return dict(hand=hand, lies=False, z=round(p[2], 3), rows={s: None if v is None else round(top - 1e-3 * v, 3) for s, v in q.items()}, **({"slope": {s: v for s, v in ap.items() if v is not None}} if ap else {}))


def text(d) -> str:
    """The end of the [target] line of a pick.  Pure."""
    b = d.get("band")
    if not b:
        return ""
    if b["lies"]:
        a = b.get("angle")
        s = "" if a is None else f"; the {b['hand']} hand as it is turned now closes {a:.0f} deg from {b['whose']} length (90: across it, 0: toward its ends)"
        v = [f"{k} z {q[0]:.3f} to {q[1]:.3f}" if q else f"{k} at no height" for k, q in b["rows"].items()]
        return s + f"{'; ' if not s else ', '}turned across it with this pitch both digits press on {b['whose']} sides with the grip point at {', '.join(v)} (now {b['z']:.3f})"
    ap = b.get("slope") or {}                                                               # {shape: deg off level of the line from thumb to finger}
    v = [f"{k} at z {q:.3f} or lower" if q is not None else f"{k} at no height" for k, q in b["rows"].items()]
    return f"; as the {b['hand']} hand is turned now thumb and finger both press on {b['whose']} side, {'under its cap' if b.get('capped') else 'not on its top edge'}, with the grip point of {', '.join(v)} (now {b['z']:.3f}{'; slope there: ' + ', '.join(f'{k} {n}' for k, n in ap.items()) if ap else ''})"


def _beside(a, b, p) -> float:
    """How far p is beside the line a - b, seen from above (m)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    t = 0.0 if n < 1e-9 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _rot(q):
    if q is None:
        return None
    x, y, z, w = (float(v) for v in q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
