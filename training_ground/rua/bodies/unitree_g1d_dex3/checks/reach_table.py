"""reach_table.py: how far each hand of the G1-D gets, on the robot model alone (no scene, nothing in the way).

    python -B -m rua.bodies.unitree_g1d_dex3.checks.reach_table [--jobs 16]        -> rua/bodies/unitree_g1d_dex3/reach_table.json

For a height z and a side y (own side of the hand positive) of the action frame: the largest x at which the body's own solver
(Session._ik_model, the pre-check of every move, use = 'whole', from the tucked arms, torso upright) finds a pose of the grasp point, for
three ways of holding the hand (any yaw of YAWS), and the smallest x down to which it still does without a gap (min_x_m; any yaw of
YAWS or SIDE_YAWS, down to X_BACK: beside the body, where an open door's grip can be).  The step facts of the hand verbs state it for the place of the thing the step names
(rua/skills/_facts.py reach_line).  Left hand; the right hand is its mirror image."""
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
Z = (0.4, 0.55, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8)
Y = (-0.6, -0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6, 0.75)
KINDS = {"side": (0.0, -90.0), "palm_down": (0.0, 0.0), "fingers_down": (90.0, 0.0)}         # (pitch, roll) of the left hand
YAWS = {"side": (0, -30, 30, -60, 60), "palm_down": (0, -30, 30, -60, 60), "fingers_down": (0, -45, 45, -90, 90)}
SIDE_YAWS = (90, -90, 120, -120)
X_FAR, X_NEAR, STEP, X_BACK = 1.15, 0.20, 0.05, -0.30
CHASSIS_Z_M = 0.1144                          # the chassis frame over the floor when the robot stands (read from the simulator)


def model_session():
    """A Session with only what the reach pre-check needs: the robot model, its joint limits, the tucked arms, the robot at its station."""
    from rua.bodies.unitree_g1d_dex3 import kin as K, session as SM, spec as S
    s = object.__new__(SM.Session)
    s.K = K.Kin()
    s.arm = {h: [f"{h}_{x}" for x in S.ARM_JOINT_SUFFIXES] for h in SM.SIDES}
    s.torso = list(S.COLUMN_JOINTS) + [S.WAIST_PITCH_JOINT, S.WAIST_YAW_JOINT]
    s.names = s.torso + s.arm["left"] + s.arm["right"]
    s.J = {n: i for i, n in enumerate(s.names)}
    lim = [(s.K.joints[n]["lo"], s.K.joints[n]["hi"]) for n in s.names]
    s.lo, s.hi = np.array([x[0] for x in lim]), np.array([x[1] for x in lim])
    s.palm = {h: f"{h}_hand_palm_link" for h in SM.SIDES}
    s.M = {h: np.array(S.PALM_IN_HAND[h]) for h in SM.SIDES}
    s.grasp_local = np.array([S.GRASP_X_M, 0.0, 0.0])
    s.pAc, s.RAc = np.array([0.0, 0.0, CHASSIS_Z_M]), np.eye(3)
    s.q0 = {n: 0.0 for n in s.names}
    for h in SM.SIDES:
        s.q0.update({n: float(v) for n, v in zip(s.arm[h], S.TUCKED_ARM_RAD[h])})
    return s


def cell(a):
    kind, z, y = a
    from rua.bodies.unitree_g1d_dex3 import session as SM
    global _S
    try:
        s = _S
    except NameError:
        s = _S = model_session()
    joints = s.torso + s.arm["left"]
    pitch, roll = KINDS[kind]

    def ok(x, more=()):
        for yaw in YAWS[kind] + tuple(v for v in more if v not in YAWS[kind]):
            R = SM.hand_rotation(yaw, pitch, roll) @ s.M["left"]
            t = SM._Task("left", s.grasp_local, np.zeros(3), R, np.array([x, y, z]), R)
            if s._ik_model([t], joints, dict(s.q0), seeds=s._seeds({"left"}))[0]:
                return True
        return False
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
