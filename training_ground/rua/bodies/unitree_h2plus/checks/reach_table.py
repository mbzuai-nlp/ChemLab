"""reach_table.py: how far each hand of the H2 Plus gets, on the robot model alone (no scene, nothing in the way).

    python -B -m rua.bodies.unitree_h2plus.checks.reach_table [--jobs 16]        -> rua/bodies/unitree_h2plus/reach_table.json

For a height z and a side y (own side of the hand positive) of the action frame: the largest x at which the body's own pre-check of a move
(Session._plan along the straight line from the tucked arms, waist and arm, then the balance rule; standing upright at full height) finds a
pose of the grasp point, for three ways of holding the hand (any yaw of YAWS), and the smallest x down to which it still does without a gap
(min_x_m; any yaw of YAWS or SIDE_YAWS, down to X_BACK).  Same format as the G1-D's table; the step facts state it for the place of the thing
a step names (rua/skills/_facts.py reach_line).  Left hand; the right hand is its mirror image."""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "reach_table.json"
Z = (0.4, 0.55, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8)      # 0.85, 0.95: what stands on a 0.90 m bench, where the sideways palm's lower end lies
Y = (-0.6, -0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6, 0.75)
KINDS = {"side": (0.0, -90.0), "palm_down": (0.0, 0.0), "fingers_down": (90.0, 0.0)}         # (pitch, roll) of the left hand
YAWS = {"side": (0, -30, 30, -60, 60), "palm_down": (0, -30, 30, -60, 60), "fingers_down": (0, -45, 45, -90, 90)}
SIDE_YAWS = (90, -90, 120, -120)
X_FAR, X_NEAR, STEP, X_BACK = 1.00, 0.10, 0.05, -0.30
N_PATH = 40


def model_session():
    """A Session with only what the pre-check of a move needs: the robot model, the standing pose, the tucked arms."""
    from rua.bodies._twohand import contract as C
    from rua.bodies.unitree_h2plus import session as SM, spec as S
    from rua.bodies.unitree_h2plus.model import kin
    s = object.__new__(SM.Session)
    s.M = kin.Model()
    s.const = kin.body_constants(s.M)
    s.ankle_x = float(s.const["foot_frame"]["left"][0])
    s.chains = {h: SM.Chain(s.M, h) for h in C.HANDS}
    s.names = s.rnames = list(s.M.movable)
    s.idx = {n: i for i, n in enumerate(s.names)}
    s.lim = np.array([s.M.limits[n] for n in s.names])
    s.waist = list(S.WAIST_JOINTS)
    s.arm = {h: [f"{h}_{j}_joint" for j in S.ARM_JOINTS] for h in C.HANDS}
    s.h_cmd, s.hip_cmd, s.back_cmd = float(s.const["pelvis_height_standing"]), 0.0, 0.0
    s.holding, s.omass = {h: None for h in C.HANDS}, {}
    s.q_cmd = np.zeros(len(s.names))
    for h in C.HANDS:
        s.q_cmd[[s.idx[n] for n in s.arm[h]]] = s._carry_arm(h, S.HANG_ARM_RAD)
    return s


def solved(s, x, y, z, yaw, pitch, roll) -> bool:
    from rua.bodies.unitree_h2plus import session as SM, spec as S
    gp = S.GRASP_POINT["left"]
    p0, R0 = s._hand_model("left", s.q_cmd, gp)[:2]
    H0 = R0 @ SM.R_REF.T
    w, p1 = SM.log_R(SM.euler_H(yaw, pitch, roll) @ H0.T), np.array([x, y, z])
    t = SM.Task("left", gp, lambda u: (p0 + u * (p1 - p0), SM.exp_R(u * w) @ H0))
    try:
        s._check_goal([t], s.waist + s.arm["left"], N_PATH)
        return True
    except SM.Refused:
        return False


def cell(a):
    kind, z, y = a
    global _S
    try:
        s = _S
    except NameError:
        s = _S = model_session()
    pitch, roll = KINDS[kind]

    def ok(x, more=()):
        return any(solved(s, x, y, z, yaw, pitch, roll) for yaw in YAWS[kind] + tuple(v for v in more if v not in YAWS[kind]))
    x = X_FAR
    while x > X_NEAR and not ok(x):
        x = round(x - STEP, 3)
    if x <= X_NEAR:
        return kind, z, y, None, None
    lo = x
    while lo > X_BACK and ok(round(lo - STEP, 3), SIDE_YAWS):
        lo = round(lo - STEP, 3)
    if x < X_FAR and ok(round(x + STEP / 2, 3)):
        x = round(x + STEP / 2, 3)
    return kind, z, y, x, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    cells = [(k, z, y) for k in KINDS for z in Z for y in Y]
    out, near = ({k: [[None] * len(Y) for _ in Z] for k in KINDS} for _ in range(2))
    with Pool(a.jobs) as p:
        for k, z, y, x, lo in p.imap_unordered(cell, cells):
            out[k][Z.index(z)][Y.index(y)], near[k][Z.index(z)][Y.index(y)] = x, lo
    OUT.write_text(json.dumps({"what": __doc__.split("\n\n")[0], "hand": "left (the right hand: mirror y)", "z_m": Z, "y_own_side_m": Y, "step_m": STEP / 2,
                               "max_x_m": out, "min_x_m": near, "wall_s": round(time.time() - t0, 1)}, indent=1))
    print(OUT, round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
