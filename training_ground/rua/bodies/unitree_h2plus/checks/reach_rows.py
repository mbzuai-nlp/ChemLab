"""reach_rows.py: the reach box the lab's rooms fit their pads with (rua/host2/room/place.py _reach_model, spots.py side_reach), for the H2 Plus.

    python -B -m rua.bodies.unitree_h2plus.checks.reach_rows [--samples 4000000] [--jobs 16]

writes `rows` + `chassis_front_m` into model/reach_envelope.json (its other fields stay) and model/reach_lateral.json, the two files the G1-D has, with the
same sampling (its model/reach.py: joints drawn inside their URDF limits, the farthest grasp point per 5 cm of height): the point the controls use
(spec.GRASP_POINT), the waist's three joints + the arm's seven (what a move uses), pelvis at its standing height, and - this body can fall over its feet, the G1-D
drives on wheels - only poses whose centre of mass lies spec.BALANCE_MARGIN_M inside the feet's outline (the session's own refusal WOULD_TIP).  Below
STAND_FROM_M, where the standing body's arm runs out of length: the pelvis lowered by posture (down to spec.PELVIS_SQUAT_M), the same rule.  "Front" = the toes."""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
CELL, Y_HALF = 0.05, 0.30
EDGES = (0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)            # = the G1-D's reach_lateral.json
SIDE = "right"
STAND_FROM_M = 0.85                                                       # ours: from here up (every bench top, pad and tool of the labs) the standing body's own values


def draw(a):
    """(height above the floor, distance beyond the toes, distance to the hand's own side) of the drawn poses that keep the balance."""
    seed, n, low = a
    from rua.bodies.unitree_h2plus import spec as S
    from rua.bodies.unitree_h2plus.model import kin
    m, rng = kin.Model(), np.random.default_rng(seed)
    c = kin.body_constants(m)
    H0, ankle = float(c["pelvis_height_standing"]), float(c["foot_frame"]["left"][0])
    names = kin.WAIST + [f"{SIDE}_{j}_joint" for j in kin.ARM]
    lim = np.array([m.limits[j] for j in names])
    Q = {j: v for j, v in zip(names, rng.uniform(lim[:, 0], lim[:, 1], (n, len(names))).T)}
    T = m.fk(Q, n=n)                                                       # legs straight; a bent leg's mass stays between the feet and the pelvis
    com = m.com_of(T)
    R, p = T[S.PALM_LINK.format(side=SIDE)]
    g = p + R @ np.array(S.GRASP_POINT[SIDE])
    h = rng.uniform(S.PELVIS_SQUAT_M, H0, n) if low else np.full(n, H0)
    dx = -ankle + S.PELVIS_SHIFT_AT_SQUAT_M * (H0 - h) / (H0 - S.PELVIS_SQUAT_M)      # session._pelvis_b
    cx, cy = com[:, 0] + dx, com[:, 1]
    ok = (cx - S.FOOT_X_M[0] >= S.BALANCE_MARGIN_M) & (S.FOOT_X_M[1] - cx >= S.BALANCE_MARGIN_M) & (S.FOOT_Y_OUTER_M - np.abs(cy) >= S.BALANCE_MARGIN_M)
    own = -g[:, 1] if SIDE == "right" else g[:, 1]
    return np.stack([g[:, 2] + h, g[:, 0] + dx - S.FOOT_X_M[1], own], 1)[ok].astype(np.float32)


def rows(P):
    env, lat = {}, {}
    k = np.floor(P[:, 0] / CELL).astype(int)
    for b in range(int(k.min()), int(k.max()) + 1):
        q = P[k == b]
        z = round(b * CELL, 2)
        near = q[(np.abs(q[:, 2]) < Y_HALF) & (q[:, 1] > 0.0)]
        if len(near) >= 20:
            env[z] = round(float(near[:, 1].max()), 3)
        cells = [q[(q[:, 2] >= lo) & (q[:, 2] < hi) & (q[:, 1] > 0.0)][:, 1] for lo, hi in zip(EDGES, EDGES[1:])]
        if any(len(c) >= 20 for c in cells):
            lat[z] = [round(float(np.percentile(c, 99.5)), 3) if len(c) >= 20 else None for c in cells]
    return env, lat


def main():
    from rua.bodies.unitree_h2plus import spec as S
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=8_000_000)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    t0, n = time.time(), 50_000
    with Pool(a.jobs) as p:
        up = np.concatenate(p.map(draw, [(s, n, False) for s in range(a.samples // n)]))
        low = np.concatenate(p.map(draw, [(10_000 + s, n, True) for s in range(a.samples // n)]))
    (e0, l0), (e1, l1) = rows(up), rows(low)
    def whole(up_, low_):
        return {z: v for d_, on in ((up_, lambda z: z >= STAND_FROM_M), (low_, lambda z: z < STAND_FROM_M)) for z, v in d_.items() if on(z)}
    env, lat = whole(e0, e1), whole(l0, l1)
    note = (f"rows (12-22, checks/reach_rows.py): the controls' grasp point spec.GRASP_POINT, waist + arm, pelvis at its standing height (below {STAND_FROM_M} m: lowered by posture), "
            f"centre of mass {S.BALANCE_MARGIN_M} m inside the feet; |y| < {Y_HALF} m; front = the toes. Self-collision and the bench are not checked.")
    f = HERE / "model" / "reach_envelope.json"
    d = json.loads(f.read_text())
    d.update(chassis_front_m=S.FOOT_X_M[1], rows_note=note, rows=[{"height_m": z, "max_beyond_front_m": env[z]} for z in sorted(env, reverse=True)])
    f.write_text(json.dumps(d, indent=1))
    (HERE / "model" / "reach_lateral.json").write_text(json.dumps({
        "model": d["model"], "side": SIDE, "samples": 2 * a.samples, "made": time.strftime("%Y-%m-%d") + ", checks/reach_rows.py", "lateral_edges_m": EDGES,
        "value": "99.5th percentile of the grasp point's distance beyond the toes in the cell (reach_envelope.json rows hold the largest value for |y| < 0.30 m)",
        "not_checked": "self-collision, collision with the bench", "rows": [{"height_m": z, "beyond_front_m": lat[z]} for z in sorted(lat)]}, indent=1))
    print(len(up), len(low), "poses keep the balance;", round(time.time() - t0, 1), "s")
    for z in sorted(env, reverse=True):
        print(z, env[z], lat.get(z))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
