"""HOST2_WIDTHS_FACT=1 (default 0): how wide a tall thing is at each height, measured on the thing itself, and how wide the opening is it stands in.

Why.  Every size of the text is one radius, the thing's widest.  The Autosorb sample cell (308 mm tall) is a 20 mm bulb for its lowest 60 to 72 mm and a 12 mm stem above.  It was told as "20 mm across", the
heights of a hand's grip point as those "while it closes on the 20 mm"; in its rack (80 mm high) all a hand can reach is the stem, and what must come up through the rack's opening of 21.5 mm is the bulb.
run3 + run4: 4 of 16 taken out of the rack; in 11 of the 12 lost ones thumb and a finger were on the stem, the tube leaned 10 to 14 deg and the lift stopped on the rack.

Said with the switch, all measured in the running lab by rays (the lab's own collision shapes as they are now):
  the size line: the stretches of one width, "20 mm across up to 59 mm above its base, 12 mm across from 71 mm above its base to its top, 308 mm tall"; a thing that tapers (the cell as it collides in the training,
  HOST2_AUTOSORB_SHOULDER=1: a cone from 20 mm at 10 mm above its base to 12 mm at 72 mm, read in the running lab 21:50): "20 mm across at its widest, 10 mm above its base, narrowing to 12 mm across from 71 mm ...";
  in a rack or holder: the hand's heights for the width of the part that is free above the holder ("while it closes on the 12 mm"), and one sentence on the holder's opening at its top and the room it leaves
  beside each stretch of the thing.
Only things without a cap on that are at least TALL times as tall as wide and have a stretch of LONG_M or more that is THINNER_M or more under the told width.  Free room, places, judge, the thing: as before.
No advice."""
from __future__ import annotations

import math
import os

import numpy as np

ENV = "HOST2_WIDTHS_FACT"
STEP_M, OUT_M, LONG_M, THINNER_M, TALL, SAME_MM = 0.002, 0.06, 0.020, 0.004, 4.0, 1      # a ray every STEP_M of height from OUT_M beside the axis; a stretch: LONG_M or more within SAME_MM of one width
ENDS_MM = 0.5
FOOT_M, TOP_M, SIDES, OPEN_OUT_M, UNDER_RIM_M = 0.012, 0.004, 16, 0.06, 0.0015          # a stretch that begins within FOOT_M of the base is said from the base; the opening: SIDES level rays just under the holder's top


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def _own(inner, n) -> str | None:
    from rua.isaac import clearance as CL

    return CL._prim_path(inner, n)


def _is(path, own) -> bool:
    return bool(path) and (path == own or path.startswith(own + "/"))


def measure(sess, d) -> list | None:
    """[(height above the base along its axis in m, width in m)], one every STEP_M: rays towards the thing's axis from four sides, the hit on the thing itself.  None: no body of its own in the scene."""
    from rua.isaac import clearance as CL
    from rua.isaac import observe as OB

    own = _own(sess.inner, d["n"])
    if not own:
        return None
    o, a, b = np.asarray(OB.env_origin(sess.inner), float), np.asarray(d["axis"], float), np.asarray(d["base"], float)
    a = a / np.linalg.norm(a)
    u = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    u = u / np.linalg.norm(u)
    v = np.cross(a, u)

    def half(c, w):
        hit = next((x[0] for x in CL._rays(c + o + w * OUT_M, -w, OUT_M) if _is(x[1], own) or _is(x[2], own)), None)
        return None if hit is None else OUT_M - float(hit)
    out = []
    for s in np.arange(STEP_M, float(d["h"]) - 0.5 * STEP_M, STEP_M):
        c, ws = b + a * s, []
        for w in (u, v):
            p, q = half(c, w), half(c, -w)
            if p is not None and q is not None:
                ws.append(p + q)
        out.append((float(s), max(ws) if ws else 0.0))
    return out


def stretches(prof, h) -> list:
    """[(from m, to m, width mm)] above the base: runs of LONG_M or more whose widths stay within SAME_MM of the first one's (whole mm); to: None = up to its top; from: 0.0 = from its base."""
    out, i = [], 0
    q = [int(round(1e3 * w)) for _s, w in prof]
    while i < len(prof):
        j = i
        while j + 1 < len(prof) and abs(q[j + 1] - q[i]) <= SAME_MM:
            j += 1
        if prof[j][0] - prof[i][0] >= LONG_M and q[i] > 0:
            run = q[i:j + 1]
            m = max(set(run), key=run.count)
            near = [k for k in range(i, j + 1) if abs(1e3 * prof[k][1] - m) <= ENDS_MM]      # its ends: where the width is within ENDS_MM of the stretch's own (a taper that runs into it is not it: the same
            if near and prof[near[-1]][0] - prof[near[0]][0] >= LONG_M:                        # cell was told "from 61 mm" in one message and "from 71 mm" in the next, read in the running lab 22:05)
                lo, hi = prof[near[0]][0] - 0.5 * STEP_M, prof[near[-1]][0] + 0.5 * STEP_M
                out.append((0.0 if lo <= FOOT_M else lo, None if hi >= h - TOP_M else hi, m))
        i = j + 1
    return out


def of(sess, d) -> dict | None:
    """{"prof", "runs"} of a thing the switch speaks of, measured once a session (its shape does not change); None: the switch is off, or it is not such a thing."""
    if not on() or (d.get("cap") and d["cap"].get("on")) or not d.get("r") or float(d.get("h") or 0.0) < TALL * 2.0 * float(d["r"]):
        return None
    kept = sess.__dict__.setdefault("_widths", {})
    if d["n"] not in kept:
        try:
            prof = measure(sess, d)
            runs = stretches(prof, float(d["h"])) if prof else []
            told = 2e3 * float(d["r"])
            top = max(prof, key=lambda q: q[1]) if prof else None
            widest = (top[0], int(round(1e3 * top[1]))) if top and all(abs(int(round(1e3 * top[1])) - w) > SAME_MM for _a, _b, w in runs) else None      # a thing that tapers: no stretch has its widest width
            kept[d["n"]] = {"prof": prof, "runs": runs, "widest": widest} if runs and any(told - w >= 1e3 * THINNER_M for _a, _b, w in runs) else None
        except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
            print(f"[rua] widths: not measured: {exc!r}"[:300], flush=True)
            return None
    return kept[d["n"]]


def _say(lo, hi, w) -> str:
    if lo == 0.0 and hi is None:
        return f"{w} mm across"
    if lo == 0.0:
        return f"{w} mm across up to {1e3 * hi:.0f} mm above its base"
    return f"{w} mm across from {1e3 * lo:.0f} mm above its base to " + ("its top" if hi is None else f"{1e3 * hi:.0f} mm above its base")


def size(sess, d) -> str | None:
    """'20 mm across up to 60 mm above its base, 12 mm across from 72 mm above its base to its top, 308 mm tall' in place of '20 mm across, 308 mm tall'."""
    p = of(sess, d)
    if p is None:
        return None
    tall, W = f", {1e3 * d['h']:.0f} mm tall", p.get("widest")
    if not W:
        return ", ".join(_say(*r) for r in p["runs"]) + tall
    below, above = [r for r in p["runs"] if r[0] < W[0]], [r for r in p["runs"] if r[0] >= W[0]]
    falls = bool(above) and all(w1 <= w0 + 0.0003 for (s0, w0), (_s1, w1) in zip(p["prof"], p["prof"][1:]) if W[0] <= s0 < above[0][0])
    head = f"{W[1]} mm across at its widest, {1e3 * W[0]:.0f} mm above its base"
    return ", ".join([_say(*r) for r in below] + [head + (", narrowing to " + _say(*above[0]) if falls else "")] + [_say(*r) for r in above[1 if falls else 0:]]) + tall


def _above(sess, d, z) -> float:
    """How far above its base along its axis the thing is at the action frame's height z."""
    from . import _facts as F

    z0, z1 = F.at(sess, d["base"])[2], F.at(sess, d["top"])[2]
    return float(d["h"]) * (float(z) - z0) / max(1e-6, z1 - z0)


def free(sess, d, rim, wide, rt) -> tuple:
    """(the width a hand closes on, the radius of its top) of the part that is free above the holder's top; as given where the switch does not speak."""
    p = of(sess, d)
    if p is None:
        return wide, rt
    s0 = _above(sess, d, rim["z"])
    up = [w for s, w in p["prof"] if s >= s0 + STEP_M and w > 0.0]
    top = [w for s, w in p["prof"] if s >= float(d["h"]) - 0.010 and w > 0.0]
    if not up or not top or max(up) > wide - 0.5 * THINNER_M:
        return wide, rt
    return float(round(max(up), 3)), 0.5 * float(round(max(top), 3))


def opening(sess, d, rim) -> str:
    """'holder's opening round it at z 0.988 is 21.5 mm wide: 0.8 mm beside its 20 mm part on each side, 4.8 mm beside its 12 mm part. ' or ''; a thing that tapers: "... 0.8 mm beside its widest part (20 mm), 4.8 mm beside its 12 mm part ..."."""
    p = of(sess, d)
    if p is None:
        return ""
    try:
        from rua.isaac import clearance as CL
        from rua.isaac import observe as OB

        o, a, b = np.asarray(OB.env_origin(sess.inner), float), np.asarray(d["axis"], float), np.asarray(d["base"], float)
        c = b + a / np.linalg.norm(a) * _above(sess, d, rim["z"] - UNDER_RIM_M)
        sk, got = CL._skip(sess.inner, (d["n"], f"{d['n']}_cap")), []
        for i in range(SIDES // 2):
            t = math.pi * i / (SIDES // 2)
            w = np.array([math.cos(t), math.sin(t), 0.0])
            hh = [CL.first_other(CL._rays(c + o, s * w, OPEN_OUT_M), sk) for s in (1.0, -1.0)]
            if all(x is not None and str(x[1]).split("/")[0] == rim["name"] for x in hh):
                got.append(float(hh[0][0]) + float(hh[1][0]))
        if not got:
            return ""
        wide = min(got)
        runs, W = sorted({w for _a, _b, w in p["runs"]}, reverse=True), p.get("widest")
        room = [f"{0.5 * (1e3 * wide - w):.1f} mm beside its {w} mm part" for w in runs if 1e3 * wide - w > 0.0]
        tight = [f"its {w} mm part is wider" for w in runs if 1e3 * wide - w <= 0.0]
        if W:
            (room if 1e3 * wide - W[1] > 0.0 else tight).insert(0, f"{0.5 * (1e3 * wide - W[1]):.1f} mm beside its widest part ({W[1]} mm)" if 1e3 * wide - W[1] > 0.0 else f"its widest part ({W[1]} mm) is wider")
        return (f"{rim['name']}'s opening round it at z {rim['z']:.3f} is {1e3 * wide:.1f} mm wide where it is narrowest: " + ", ".join(room + tight) + (" on each side when it stands in the middle. " if room else ". "))
    except Exception as exc:  # noqa: BLE001 - a fact, never the end of a verb's opening
        print(f"[rua] widths: opening not measured: {exc!r}"[:300], flush=True)
        return ""
