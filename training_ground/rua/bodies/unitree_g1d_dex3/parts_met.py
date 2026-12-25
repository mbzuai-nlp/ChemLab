"""HOST2_GLASS_OR_CAP: what the closing digits of this hand meet first on an upright round vessel with its cap on: its glass or its cap.

The hand's own collision balls (model/spheres.json: all links of thumb, index and middle finger, not their ends alone: over a bottle a finger's FIRST link lies on the cap's edge while its end is still
beside the glass), the shape's own way of closing, two upright cylinders (glass, cap).  No arm, no room.  Checked on 619 recorded closings of power and pinch on capped bottles in picks (run2, run3, run4,
all labs): a record of the project."""
from __future__ import annotations

import functools

import numpy as np

STEPS, DIGITS = 61, ("thumb", "index", "middle")
ASIDE_M, UP_MM = (-0.005, 0.0, 0.005), 3               # said only where it holds for a bottle 5 mm nearer or farther and 3 mm higher or lower too


@functools.lru_cache(maxsize=None)
def _balls(shape) -> tuple:
    """[step] -> {digit: (centres from the grip point in the left hand's frame, radii)}, open to closed."""
    from . import around as AW, closing as C, kin as KM, spec as S

    K = C._kin()
    b, M, g = AW.body_of(K, KM.ROOT), np.array(S.PALM_IN_HAND["left"], float), np.asarray(C.of_hand(C.grip_from_point(shape), "left"), float)
    palm, out, q0 = b["palms"]["left"][0], [], {n: 0.0 for n in K.joints}
    links = {d: [(n, np.asarray(s, float)) for n, s in b["spheres"].items() if n.startswith("left_hand_" + d)] for d in DIGITS}
    for i in range(STEPS):
        T, _ = K.fk(dict(q0, **S.shape_joint_q("left", shape, i / (STEPS - 1.0))))
        Rl, pl = np.asarray(T[palm][0], float), np.asarray(T[palm][1], float)
        R, o = Rl @ M.T, pl + Rl @ np.array([S.GRASP_X_M, 0.0, 0.0])
        out.append({d: (np.vstack([((s[:, :3] @ np.asarray(T[n][0], float).T + T[n][1]) - o) @ R - g for n, s in L]), np.concatenate([s[:, 3] for _n, s in L])) for d, L in links.items()})
    return tuple(out)


def _level(u):
    x = np.array([1.0, 0.0, 0.0])
    x = x - (x @ u) * u
    if np.linalg.norm(x) < 0.3:
        x = np.array([0.0, 0.0, 1.0])
        x = x - (x @ u) * u
    return x / np.linalg.norm(x)


@functools.lru_cache(maxsize=512)
def both_on_glass(shape, up, glass_r_mm, cap_r_mm, cap_lo_mm, top_mm, lo_mm, hi_mm, outline=None) -> tuple:
    """For each whole mm lo_mm .. hi_mm of the grip point's height over the vessel's foot: do the thumb and a finger both meet the glass first?  up: the vertical in the LEFT hand's frame (closing.up_in_hand).
    -> bools: at that height as it is, and (second tuple) at it and round it (ASIDE_M, UP_MM).
    outline: ((radius, from, to) in mm over the foot, ..) of the glass where it is measured (HOST2_CAP_SHOULDER): a litre bottle is 92 mm wide up to 168 mm and 37 at its neck; as one cylinder up to its cap a finger
    that closed on the cap was reckoned on the glass (acetanilide k 307, 208)."""
    u = np.asarray(up, float)
    u /= np.linalg.norm(u)
    x, H = _level(u), 1e-3 * np.arange(lo_mm - UP_MM, hi_mm + UP_MM + 1)
    parts = (*(tuple((1e-3 * r, 1e-3 * a, 1e-3 * b) for r, a, b in outline) if outline else ((1e-3 * glass_r_mm, 0.0, 1e-3 * cap_lo_mm),)), (1e-3 * cap_r_mm, 1e-3 * cap_lo_mm, 1e-3 * top_mm))
    good = np.zeros((len(ASIDE_M), len(H)), bool)
    for a, dx in enumerate(ASIDE_M):
        on = {}
        for d in DIGITS:
            left, glass = np.ones(len(H), bool), np.zeros(len(H), bool)
            for step in _balls(shape):
                c, r = step[d]
                c = c - dx * x
                z = c @ u
                rho = np.sqrt(np.maximum(0.0, (c * c).sum(1) - z * z))
                zz = z[None] + H[left][:, None]
                g = [(np.hypot(np.maximum(0.0, np.maximum(lo - zz, zz - hi)), np.maximum(0.0, rho - R)) - r).min(1) for R, lo, hi in parts]
                g = [np.minimum.reduce(g[:-1]), g[-1]]
                hit = np.minimum(*g) <= 0.0
                k = np.nonzero(left)[0][hit]
                glass[k] = (g[0] <= g[1])[hit]
                left[k] = False
                if not left.any():
                    break
            on[d] = glass
        good[a] = on["thumb"] & (on["index"] | on["middle"])
    mid, n = good[ASIDE_M.index(0.0)], len(H)
    every = good.all(0)
    return tuple(bool(mid[i]) for i in range(UP_MM, n - UP_MM)), tuple(bool(every[i - UP_MM:i + UP_MM + 1].all()) for i in range(UP_MM, n - UP_MM))
