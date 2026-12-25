"""HOST2_KNOB_HOLDS=1, default 0: in which ways a hand that closes at the adjusting knob ends on the knob alone, thumb and finger both, and in which it does not.

The facts named the ways in which an open hand stands clear with its grip point at the knob's MIDDLE.  In none of them does the closed hand end on the knob alone: the regulator's body stands 15 mm behind
that point.  run4, rounds 1 to 4: 156 replies with the first way named (fingers forward, palm up), 1.6 deg each on average, never 40.  The same is asked here of the closed hand as well, and with the grip
point out in front of the middle: a table of what was looked at, as the lines of the clear ways are.  Measured on the body's own hand (HandBody.closes_on); a body without it keeps the line it had."""
from __future__ import annotations

import os

import numpy as np

PART = "regulator_knob"
FRONTS = tuple(round(0.005 * i, 3) for i in range(8))          # 0 to 35 mm in front of the knob's middle
LEAST = 2                                                      # so many of them in a row (5 mm) make a place: one alone is no place for a hand that stops 2 to 3 mm off
LEAN_DEG = 20.0
ROUND = (("up", 90.0), ("up and left", 135.0), ("up and right", 45.0), ("left", 180.0), ("right", 0.0), ("down", -90.0))      # where the fingers point, seen by who faces the knob
ROUND_DEG = 90.0                                               # so far round the arm is followed; the step asks for 72
LEAST_DEG = 45.0                                               # a way from which the arm goes round less than this is not told while there are others: live, a hold with 0 deg closed on the knob and its turn was refused
ENOUGH_DEG = 72.0                                              # what the step asks of the knob; with a hold that goes so far at this knob, the shorter ones are left out (an earlier check by hand, 22:27: the right hand at the hydrogen knob, 53 deg once, refused at 4 deg twice, as the arm came in)
MOST = 2                                                       # ways told of each hand, in words and with angles
FLAT = (("forward", "up"), ("forward", "down"), ("forward", "left"), ("forward", "right"))


def on() -> bool:
    return os.environ.get("HOST2_KNOB_HOLDS", "0") == "1"


def turned(ax, deg, lean):
    """The hand's turn (action frame, columns: fingers, .., back of the hand) with its palm to the thing the axis ax stands out of, its fingers pointing deg round it (0: right, 90: up, for who faces the
    thing), leaned by lean deg toward it."""
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    right = np.cross(-ax, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, -ax)
    a, b = np.radians(deg), np.radians(lean)
    f0 = np.cos(a) * right + np.sin(a) * up
    f, back = np.cos(b) * f0 - np.sin(b) * ax, np.cos(b) * ax + np.sin(b) * f0
    return np.column_stack([f, np.cross(back, f), back])


def places(rows) -> tuple | None:
    """(first, last) of FRONTS of the longest run in which thumb and a finger end on the knob and no digit on anything else."""
    best = run = None
    for i, on_ in enumerate(rows or ()):
        ok = on_["thumb"] == "it" and "it" in (on_["index"], on_["middle"]) and all(v in ("it", None) for v in on_.values())
        run = (run[0] if run else i, i) if ok else None
        if run and (best is None or run[1] - run[0] > best[1] - best[0]):
            best = run
    return None if best is None or best[1] - best[0] + 1 < LEAST else (FRONTS[best[0]], FRONTS[best[1]])


def _ways(ax):
    """[(words, R)]: first those the words fingers / palm give alone, then the leaned ones with their angles."""
    from rua.host2 import hand_words as HW

    L = []
    for f in ("up", "left", "right", "down"):
        q = HW.orientation({"fingers": f, "palm": "forward"}, [0.0, 0.0, 0.0, 1.0])
        L.append((f"fingers {f}, palm forward", np.array(HW.rot(q), float)))
    for w, a in ROUND:
        R = turned(ax, a, LEAN_DEG)
        y, p, r = HW.angles(HW.quat([list(map(float, v)) for v in R]))
        L.append((f"yaw_deg {y:.0f}, pitch_deg {p:.0f}, roll_deg {r:.0f} (fingers {w} and {LEAN_DEG:.0f} deg toward the regulator, palm to it)", R))
    return L


def _hands(hs, told) -> str:
    """the step asks for more than the least that is told, so the degrees are said: one stroke is enough or it is not."""
    if not told or len({round(d) for _, d in hs}) == 1:
        return " or ".join(h for h, _ in hs) + " hand" + (f": {hs[0][1]:.0f} deg" if told else "")
    return "; ".join(f"{h} hand: {d:.0f} deg" for h, d in hs)


def lines(sess, p_w, ax_w, up=True) -> list | None:
    """p_w: the knob's middle, ax_w: its line out of the regulator (env frame); up: clockwise seen from its front is asked.  None: this body cannot say (the caller keeps its line)."""
    from rua.host2 import hand_words as HW
    from rua.skills import _facts as AF

    ad, bs = sess.ad, sess.bs
    C, pts = AF.closing(sess), AF.shape_points(sess)
    if not on() or C is None or not pts or not hasattr(ad, "closes_on") or not hasattr(ad, "openings"):
        return None
    p, ax = np.array(AF.at(sess, p_w), float), np.array(AF.way(sess, ax_w, 6), float)
    off = lambda s, h: np.asarray(C.of_hand(pts.get(s) or C.grip_from_point(s), h), float)      # noqa: E731
    grasp = lambda s, h, R, y: p + y * ax - R @ off(s, h)                                       # noqa: E731
    got, found, tried, short, turn, told = [], {}, 0, 0, -ROUND_DEG if up else ROUND_DEG, hasattr(ad, "follows")
    for h in ad.hands(bs):
        rows = []
        for i, (words, R) in enumerate(_ways(ax)):
            r = ad.closes_on(bs, h, "pinch", R, p, ax, off("pinch", h), FRONTS, PART)
            if r is None:
                return None
            tried += 1
            w = places(r)
            if w is not None:
                rows.append((round(w[0] - w[1], 3), i, words, R, w))
        n = {True: 0, False: 0}                                      # plain words, angles: MOST of each, the widest range first
        for _g, i, words, R, w in sorted(rows, key=lambda r_: r_[:2]):
            plain = words.startswith("fingers")
            if n[plain] >= MOST:
                continue
            y = 0.005 * round(0.5 * (w[0] + w[1]) / 0.005 + 0.01)
            o = (ad.openings(bs, h, {"pinch": (grasp("pinch", h, R, y).tolist(), R)}) or {}).get("pinch")
            if not o:                                                # the arm does not get there, or the open hand touches something
                continue
            far = ad.follows(bs, h, grasp("pinch", h, R, y), R, p, ax, turn) if told else ROUND_DEG
            if far is None or far < LEAST_DEG:                       # a measure for the wheels: how far the arm with column and waist goes round with it
                short += 1
                continue
            wide = ad.open_words("pinch", o) if hasattr(ad, "open_words") else f"pinch open {1e3 * min(o):.0f} to {1e3 * max(o):.0f} mm"
            at = f"{1e3 * w[0]:.0f} to {1e3 * w[1]:.0f} mm out in front of the knob's middle ({1e3 * y:.0f} mm: {[round(float(c), 3) + 0.0 for c in p + y * ax]})"
            got.append((at, wide, words, h, far))
            n[plain] += 1
    whole = [g for g in got if g[4] >= ENOUGH_DEG]
    for at, wide, words, h, far in whole or got:
        found.setdefault((at, wide), {}).setdefault(words, []).append((h, far))
    said = [f"grip point {at}, {wide}, turned " + "; or ".join(f"{t} ({_hands(hs, told)})" for t, hs in who.items()) for (at, wide), who in found.items()]
    flat = []
    h = list(ad.hands(bs))[0]
    for f, m in FLAT:
        R = np.array(HW.rot(HW.orientation({"fingers": f, "palm": m}, [0.0, 0.0, 0.0, 1.0])), float)
        for s in ("pinch", "power"):
            r = ad.closes_on(bs, h, s, R, p, ax, off(s, h), (0.0, 0.005, 0.01, 0.015), PART)
            if r and all(o["thumb"] == "it" and any(o[d] not in ("it", None) for d in ("index", "middle")) for o in r):
                flat.append((m, s))
    L = [(f"When the hand closes there, thumb and fingers both end on the knob alone, the open hand touches nothing before" + (f", and the arm goes round with it the asked way so far as said with each hand (looked at to {ROUND_DEG:.0f} deg)" if told else "") + ": " + "; ".join(said) if said else
          "No way was found in which thumb and fingers both end on the knob alone from where the robot stands" + (f" and the arm goes {LEAST_DEG:.0f} deg round" if short else "")) + f" (looked at: pinch, {tried} ways with the palm toward the regulator, "
         f"{1e3 * FRONTS[0]:.0f} to {1e3 * FRONTS[-1]:.0f} mm in front of the knob's middle)."]
    if flat:
        ms = {s: [m for m, x in flat if x == s] for s in ("pinch", "power")}
        same = ms["pinch"] == ms["power"]
        L.append("Closed with the fingers pointing forward (" + (f"palm {', '.join(ms['pinch'])}; pinch or power" if same else "; ".join(f"{s}: palm {', '.join(v)}" for s, v in ms.items() if v))
                 + ", its grip point 0 to 15 mm in front of the knob's middle) the hand has its thumb on the knob and its fingers on the regulator's body behind it, which stands still.")
    return L
