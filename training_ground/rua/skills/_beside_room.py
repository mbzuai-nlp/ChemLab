"""How a hand stands beside the middle of a thing nearly as wide as its opening, WITH the most room there and on the straight way to it (12-23, HOST2_BESIDE_ROOM; default 0 = the first hold
that stands clear at all, _clear_turn.way_beside).

Why: the 1 L waste jar on the balance's pan (lab 3): the hold that was named (yaw 75, power 105 to 121 mm) stands clear only by the 4 mm move() forgives, and on the straight way in through the side
opening the hand is 1 to 6 mm inside the jar or the frame: 3 of 24 picks of run3 and run4.  15 deg turned less and 6 mm further from the palm's side it has 4 to 5 mm of air all the way.
Measured on the hand as the planner knows it (balls that bulge out up to 2.5 mm), alone: palm, fingers and what is rigid with them; the hold itself is then asked of move()'s own check with
the arm.  A fact with its numbers; nothing moves, no judge, no pay, no place."""
from __future__ import annotations

import os

import numpy as np

ENV = "HOST2_BESIDE_ROOM"
TURNS = (75, 65, 55, 45, 85)                                             # deg about the vertical, the fingers towards the other side; the palm upright
TO_PALM_M, TO_WRIST_M = (0.015, 0.020, 0.025, 0.030, 0.035), (-0.007, 0.0, 0.007, 0.014)      # the grip point from the thing's middle: towards the palm, back along the fingers (what the hands closed on, 5 of 5)
WIDER_MM = (10, 14, 18, 24, 30)                                         # open this much more than the thing is wide
WAY_M, STEP_M = 0.20, 0.01                                              # the straight way to it that is looked at
ROOM_M, ASKED = 0.001, 4                                                # less air than this: no way is named; holds asked of move()'s own check at most


def on() -> bool:
    return (os.environ.get(ENV) or "0") not in ("0", "")


def way(ad, bs, hand, of, mid, wide, zs, shapes) -> dict | None:
    """{ypr, shape, v: openings (m), p: the grip point, room_mm, frm: [x, y, z] where the straight way begins} or None (no such hold, or a body that does not say)."""
    from rua.host2 import hand_words as HW

    look = getattr(ad, "hand_room", None)
    if look is None:
        return None
    side, best, pics = (1.0 if hand == "right" else -1.0), [], {}
    out = np.array([0.0, -side, 0.0])                                    # from its own side: the right hand from the right
    s = np.arange(0.0, WAY_M + 1e-9, STEP_M)
    for k in shapes:
        mms = [m for m in (int(round(1e3 * wide)) + a for a in WIDER_MM) if m <= ad.TRIED_MM[k][-1]]
        for z in zs:
            for t in TURNS:
                ypr = (side * t, 0.0, side * 90.0)
                R = np.asarray(HW.rot_ypr(*ypr), float)
                P = np.array([np.array([float(mid[0]), float(mid[1]), float(z)]) + R @ np.array([-b, 0.0, a]) for a in TO_PALM_M for b in TO_WRIST_M])
                for m in mms:
                    r = look(bs, hand, k, 1e-3 * m, R, of(k), P, pics)
                    if r is None:
                        return None
                    p = P[np.asarray(r, float) >= ROOM_M]                # (the way is looked at only for the holds that stand clear)
                    if len(p):
                        r = np.asarray(look(bs, hand, k, 1e-3 * m, R, of(k), (p[:, None] + s[None, :, None] * out).reshape(-1, 3), pics), float).reshape(len(p), len(s)).min(1)
                        i = int(r.argmax())
                        best.append((float(r[i]), k, m, ypr, p[i], R))
    left = ASKED
    for r, k, m, ypr, p, R in sorted(best, key=lambda b: -b[0]):
        if r < ROOM_M or left <= 0:
            return None
        left -= 1
        q = HW.quat(R)
        v = (ad.openings(bs, hand, {k: (HW.shift([float(c) for c in p], q, of(k), -1.0), HW.rot(q))}, {k: (m,)}) or {}).get(k)
        if v:
            return {"ypr": ypr, "shape": k, "v": v, "p": [round(float(c), 3) for c in p], "room_mm": 1e3 * r, "frm": [round(float(c), 3) for c in p + WAY_M * out]}
    return None


def words(ad, hand, r) -> str:
    y, p, o = r["ypr"]
    g, f = r["p"], r["frm"]
    return (f"{hand} hand, yaw_deg {y:.0f}, pitch_deg {p:.0f}, roll_deg {o:.0f}, {ad.open_words(r['shape'], r['v'])}, grip point at [{g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f}]: {r['room_mm']:.0f} mm of air round the "
            f"hand there, and as much all along the straight line to it from [{f[0]:.3f}, {f[1]:.3f}, {f[2]:.3f}] with the hand open and turned so")
