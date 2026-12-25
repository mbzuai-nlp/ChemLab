"""How far over a lab bench can the G1-D + Dex3-1 put its right hand, and can it reach the floor in front of itself?

Bench: a static box, top 0.857 m above the floor, 0.75 m deep, 1.5 m wide, its front face GAP (5 mm) ahead of the chassis front edge.
Grasp point: 0.09 m along +x of right_hand_palm_link.  Free joints: the column (both stages moved together), waist pitch, the 7 right-arm
joints; waist yaw 0, left arm tucked, fingers straight.  Position only: the palm's direction is recorded, not prescribed.

Two stages, both in this file:
  1. pose search on the URDF (numpy): random poses + hill climbing, maximising the grasp point's distance beyond the bench front edge at each
     target height, subject to (a) bench / floor / chassis / column / torso clearance of spheres laid along the torso, head and both arms,
     (b) whole-body centre of mass behind the front casters' contact line by a margin, (c) static joint torques under a fraction of the URDF
     effort limits.  Three levels of margins (tight -> safe).
  2. the simulator decides (PhysX CPU, bench collision ON, free base standing on its wheels): the pose is set and held 4 s, then measured
     for 1 s: where the grasp point really is, chassis tilt, force on the bench, joint errors, base shift.  Gravity is carried by a
     feed-forward torque on each free joint (the static torque from the URDF, then corrected twice by what the position drive still has to
     add), as the motors' own command interface allows (position + feed-forward torque); the sum must stay inside the URDF effort limit.
     Without it the soft arm gains sag by up to 0.09 rad and a pose next to a joint limit cannot be held.  The wheels are held at their
     angle (position drive, 2000 N m/rad) so the base stands still; nothing else holds the base.
     A pose counts only if: tilt < 1 deg, bench force < 1 N at any time, every free revolute joint within 0.02 rad and the column within
     2 mm of the pose, every joint's holding torque inside its limit, base shift < 5 mm.  Per height the reported reach is the best pose
     that passed.
Two bench cases: "bench" = a bare bench (nothing on it: torso and head may hang low over it), and "bench_keepout_0.30" = torso, head and
shoulders must stay out of the 0.30 m above the bench top (where instruments stand); forearm and hand may enter.  The keep-out is a
rule of the pose search only: the simulator's bench is the bare box in both cases.
--mode bench (default) -> checks/reach_bench.json ; --mode floor (no bench: lowest grasp point 0.25 m in front of the chassis) merges
its result into the same file.   Run: python reach_bench.py --headless --device cpu [--mode floor]
"""
import argparse
import importlib.util
import json
import math
import os
import time
import traceback
import xml.etree.ElementTree as ET

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="bench", choices=["bench", "floor"])
ap.add_argument("--samples", type=int, default=1_200_000)
ap.add_argument("--search_only", type=int, default=0)
app = None
if "--search_only" in " ".join(__import__("sys").argv):        # the pose search alone needs no simulator
    args = ap.parse_args()
else:
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    app = AppLauncher(args).app

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "..", "model", "g1_d_with_dex3_1.urdf")
OUT = os.path.join(HERE, "reach_bench.json")
T0 = time.monotonic()

FLOOR = 0.1114                 # chassis origin above the floor (drive wheel bottom; measured standing height in smoke_result.json)
FRONT = 0.2727                 # chassis front edge, chassis frame
GAP = 0.005
BENCH_TOP, BENCH_DEPTH, BENCH_WIDTH = 0.857, 0.75, 1.5
XB = FRONT + GAP               # bench front face, chassis frame x
GRASP_X = 0.09
SUPPORT_FRONT = 0.1417         # front caster wheels' contact line, chassis frame x (casters trailing; measured in smoke_result.json)
HEIGHTS = [0.90, 1.00, 1.20, 1.50, 1.70]
SIDE = "right"
ARM = [f"{SIDE}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
TUCK = {"left_shoulder_roll_joint": 0.15, "right_shoulder_roll_joint": -0.15, "left_elbow_joint": 1.2, "right_elbow_joint": 1.2}
EFFORT = {"Yaw_Joint": 80.0, **{j: (5.0 if ("wrist_pitch" in j or "wrist_yaw" in j) else 25.0) for j in ARM}}
LEVELS = [dict(name="tight", clr=0.005, com=0.005, tq=0.97), dict(name="medium", clr=0.012, com=0.02, tq=0.90), dict(name="safe", clr=0.03, com=0.04, tq=0.80)]
CHASSIS_BOX = ((-0.265, 0.2727), (-0.2625, 0.2625), (-0.0775, 0.0855))      # AGV_link.STL bounds, chassis frame
COLUMN_R = 0.08                                                              # LZ_ot_Link.STL half width
PIVOT_Z0 = 0.5275 + 0.01 + 0.018 + 0.008 + 0.066                             # waist pitch axis above the chassis origin, column down


def log(m):
    print(f"[reach] {time.monotonic() - T0:7.1f} {m}", flush=True)


# ------------------------------------------------------------------------------------------------ kinematics on the URDF
def rot(axis, q):
    a = np.asarray(axis, float)
    x, y, z = a / np.linalg.norm(a)
    q = np.atleast_1d(np.asarray(q, float))
    c, s = np.cos(q), np.sin(q)
    C = 1 - c
    R = np.empty(q.shape + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = c + x * x * C, x * y * C - z * s, x * z * C + y * s
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = y * x * C + z * s, c + y * y * C, y * z * C - x * s
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = z * x * C - y * s, z * y * C + x * s, c + z * z * C
    return R


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class Tree:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        f = lambda s: np.array([float(v) for v in s.split()])
        self.mass, self.com = {}, {}
        for l in root.findall("link"):
            i = l.find("inertial")
            self.mass[l.get("name")] = float(i.find("mass").get("value")) if i is not None else 0.0
            self.com[l.get("name")] = f(i.find("origin").get("xyz")) if i is not None and i.find("origin") is not None else np.zeros(3)
        self.joints, self.kids = {}, {}
        for j in root.findall("joint"):
            o = j.find("origin")
            lim = j.find("limit")
            d = dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                     xyz=f(o.get("xyz")) if o is not None and o.get("xyz") else np.zeros(3), R0=rpy(*f(o.get("rpy"))) if o is not None and o.get("rpy") else np.eye(3),
                     axis=f(j.find("axis").get("xyz")) if j.find("axis") is not None else np.array([0.0, 0.0, 1.0]),
                     lo=float(lim.get("lower")) if lim is not None and lim.get("lower") else 0.0, hi=float(lim.get("upper")) if lim is not None and lim.get("upper") else 0.0)
            self.joints[d["name"]] = d
            self.kids.setdefault(d["parent"], []).append(d)
        self.order, todo = [], ["AGV_link"]
        while todo:
            l = todo.pop(0)
            self.order.append(l)
            todo += [j["child"] for j in self.kids.get(l, [])]
        self.total_mass = sum(self.mass.values())

    def fk(self, q):
        """q: joint name -> array (N) or float.  Returns link -> (R, p) (broadcastable), joint -> (world axis, world origin)."""
        T = {"AGV_link": (np.eye(3)[None], np.zeros((1, 3)))}
        ax = {}
        for l in self.order:
            R, p = T[l]
            for j in self.kids.get(l, []):
                pc = p + R @ j["xyz"]
                Rc = R @ j["R0"]
                v = q.get(j["name"], 0.0)
                if j["type"] == "prismatic":
                    pc = pc + (Rc @ j["axis"]) * np.atleast_1d(np.asarray(v, float))[:, None]
                elif j["type"] in ("revolute", "continuous"):
                    ax[j["name"]] = (Rc @ (j["axis"] / np.linalg.norm(j["axis"])), pc)
                    Rc = Rc @ rot(j["axis"], v)
                T[j["child"]] = (Rc, pc)
        return T, ax

    def statics(self, T, ax, names):
        """Whole-body centre of mass and the static gravity torque on the named joints."""
        S, M = {}, {}
        for l in reversed(self.order):
            R, p = T[l]
            s = self.mass[l] * (p + R @ self.com[l])
            m = self.mass[l]
            for j in self.kids.get(l, []):
                s = s + S[j["child"]]
                m = m + M[j["child"]]
            S[l], M[l] = s, m
        com = S["AGV_link"] / M["AGV_link"]
        tq = {}
        for n in names:
            a, o = ax[n]
            d = S[self.joints[n]["child"]] - M[self.joints[n]["child"]] * o
            tq[n] = 9.81 * (a[..., 0] * d[..., 1] - a[..., 1] * d[..., 0])      # torque the joint must supply to hold against gravity (signed)
        self.last_subtree_mass = M
        return com, tq


TREE = Tree(URDF)
J = TREE.joints
LO = np.array([J["Yaw_Joint"]["lo"]] + [J[n]["lo"] for n in ARM])
HI = np.array([J["Yaw_Joint"]["hi"]] + [J[n]["hi"] for n in ARM])
HI[2] = min(HI[2], 0.2) if SIDE == "right" else HI[2]          # right shoulder roll: keep the arm from swinging inwards through the body
SY = 1.0 if SIDE == "right" else -1.0
# spheres: (link, centre in link frame, radius, group); sizes follow the vendor meshes' bounds (torso 0.216 wide, palm 0.042 thick and
# 0.088 wide, fingers 0.026 thick reaching x = 0.176, thumb sticking 0.117 out of the palm face).  A coarse filter: the simulator's
# collision shapes decide afterwards.
SPH = [("torso_link", (0.008, 0, 0.05), 0.11, "torso"), ("torso_link", (0.008, 0, 0.15), 0.11, "torso"), ("torso_link", (0.008, 0, 0.25), 0.11, "torso"),
       ("torso_link", (0.004, 0, 0.33), 0.085, "head"), ("torso_link", (0.004, 0, 0.42), 0.085, "head"), ("Yaw_Link", (0, 0, 0.04), 0.06, "torso")]
for side, sy in (("right", 1.0), ("left", -1.0)):
    g = "arm" if side == SIDE else "other_arm"
    SPH += [(f"{side}_shoulder_roll_link", (0, 0, 0), 0.05, "upper"), (f"{side}_shoulder_yaw_link", (0, 0, -0.05), 0.045, "upper"),
            (f"{side}_elbow_link", (0, 0, 0), 0.045, g), (f"{side}_elbow_link", (0.05, 0, 0), 0.04, g),
            (f"{side}_wrist_roll_link", (0.03, 0, 0), 0.032, g), (f"{side}_wrist_pitch_link", (0.02, 0, 0), 0.032, g), (f"{side}_wrist_yaw_link", (0.01, 0, 0), 0.032, g)]
    SPH += [(f"{side}_hand_palm_link", (x, 0, z), 0.028, g) for x in (0.025, 0.065) for z in (-0.022, 0.022)]
    SPH += [(f"{side}_hand_palm_link", (x, 0, z), 0.016, g) for x in (0.10, 0.13, 0.165) for z in (-0.0285, 0.0285)]
    SPH += [(f"{side}_hand_palm_link", (0.023, sy * y, 0), 0.016, g) for y in (0.04, 0.075, 0.105)]
SR = np.array([s[2] for s in SPH])
G = {k: np.array([i for i, s in enumerate(SPH) if s[3] == k]) for k in ("torso", "head", "upper", "arm", "other_arm")}
FORE = np.array([i for i, s in enumerate(SPH) if s[3] == "arm" and "elbow" not in s[0]])       # wrist + hand of the reaching arm


def holding_torques(pose):
    """Signed static holding torque / force of every free joint for one pose (joint name -> N m or N)."""
    q = dict(TUCK)
    q.update({k: np.array([v]) for k, v in pose.items()})
    T, ax = TREE.fk(q)
    _, tq = TREE.statics(T, ax, list(EFFORT))
    out = {n: float(np.ravel(v)[0]) for n, v in tq.items()}
    out["LZ_mt_Joint"] = 9.81 * TREE.last_subtree_mass["LZ_mt_Link"]
    out["LZ_it_Joint"] = 9.81 * TREE.last_subtree_mass["LZ_it_Link"]
    return out


def core(X):
    """X (N, 8) = waist pitch + 7 arm joints, column down.  Geometry in the chassis frame."""
    q = dict(TUCK)
    q["Yaw_Joint"] = X[:, 0]
    for k, n in enumerate(ARM):
        q[n] = X[:, 1 + k]
    T, ax = TREE.fk(q)
    com, tq = TREE.statics(T, ax, list(EFFORT))
    Rp, pp = T[f"{SIDE}_hand_palm_link"]
    grasp = pp + Rp[..., 0] * GRASP_X
    C = np.stack([np.broadcast_to(T[l][1] + T[l][0] @ np.array(c, float), (len(X), 3)) for l, c, _, _ in SPH], axis=1)       # (N, S, 3)
    tqr = np.max(np.stack([np.broadcast_to(np.abs(tq[n]) / EFFORT[n], (len(X),)) for n in EFFORT], 1), 1)
    return dict(grasp=np.broadcast_to(grasp, (len(X), 3)), palm_x=np.broadcast_to(Rp[..., 0], (len(X), 3)), com_x=np.broadcast_to(com[..., 0], (len(X),)), tq=tqr, C=C)


def feasible(geo, h, lv, bench, keepout=0.0):
    """Mask of poses that pass every kinematic / static test at column height h (N), and the smallest clearance seen."""
    C = geo["C"]
    z = C[..., 2] + h[:, None] + FLOOR                       # above the floor (every sphere sits above the column)
    x, y = C[..., 0], C[..., 1]
    ok = (h >= 0.0) & (h <= 0.42) & (geo["com_x"] <= SUPPORT_FRONT - lv["com"]) & (geo["tq"] <= lv["tq"])
    clr = np.full(len(h), 9.0)
    if bench:
        d = np.hypot(np.maximum(XB - x, 0.0), np.maximum(z - BENCH_TOP, 0.0)) - SR
        clr = np.minimum(clr, d.min(1))
        if keepout > 0.0:                                    # torso, head, shoulders stay out of the space where instruments stand
            kb = np.concatenate([G["torso"], G["head"], G["upper"]])
            d = np.hypot(np.maximum(XB - x[:, kb], 0.0), np.maximum(z[:, kb] - (BENCH_TOP + keepout), 0.0)) - SR[kb]
            clr = np.minimum(clr, d.min(1))
    clr = np.minimum(clr, (z - SR).min(1))                                                            # floor
    mv = np.concatenate([G["arm"], G["other_arm"], G["head"]])                                        # things that can swing into the chassis / column
    cz = z[:, mv] - FLOOR
    (x0, x1), (y0, y1), (z0, z1) = CHASSIS_BOX
    dbox = np.sqrt(np.maximum(np.maximum(x0 - x[:, mv], x[:, mv] - x1), 0) ** 2 + np.maximum(np.maximum(y0 - y[:, mv], y[:, mv] - y1), 0) ** 2
                   + np.maximum(np.maximum(z0 - cz, cz - z1), 0) ** 2) - SR[mv]
    clr = np.minimum(clr, dbox.min(1))
    top = (PIVOT_Z0 + h)[:, None]
    rho = np.hypot(x[:, mv], y[:, mv])
    dcol = np.where(cz < top, rho - COLUMN_R, np.hypot(np.maximum(rho - COLUMN_R, 0.0), np.maximum(cz - top, 0.0))) - SR[mv]
    clr = np.minimum(clr, dcol.min(1))
    fa, tb = FORE, np.concatenate([G["torso"], G["head"]])                                    # forearm + hand against torso + head
    dd = np.linalg.norm(C[:, fa, None, :] - C[:, None, tb, :], axis=-1) - SR[fa][None, :, None] - SR[tb][None, None, :]
    self_clr = dd.reshape(len(h), -1).min(1)
    return ok & (clr >= lv["clr"]) & (self_clr >= 0.0), clr


def objective(geo, target, lv, mode, keepout=0.0):
    """Returns (score to maximise, feasibility mask, column height)."""
    g = geo["grasp"]
    if mode == "bench":
        h = target - FLOOR - g[:, 2]                         # the column sets the height exactly
        ok, clr = feasible(geo, h, lv, True, keepout)
        ok &= np.abs(g[:, 1]) <= 0.30
        return g[:, 0] - XB, ok, h
    h = np.zeros(len(g))                                     # floor: column down, lowest grasp point at x = front + target
    ok, clr = feasible(geo, h, lv, False)
    ok &= (np.abs(g[:, 0] - (FRONT + target)) <= 0.02) & (np.abs(g[:, 1]) <= 0.30)
    return -(g[:, 2] + FLOOR), ok, h


def search(targets, mode, n, seed=0, keepout=0.0):
    rng = np.random.default_rng(seed)
    best = {(t, lv["name"]): (np.empty((0, 8)), np.empty(0)) for t in targets for lv in LEVELS}
    CH = 60_000
    for c in range(0, n, CH):
        X = rng.uniform(LO, HI, (CH, 8))
        geo = core(X)
        for t in targets:
            for lv in LEVELS:
                s, ok, _ = objective(geo, t, lv, mode, keepout)
                if ok.any():
                    Xb, sb = best[(t, lv["name"])]
                    Xa, sa = np.concatenate([Xb, X[ok]]), np.concatenate([sb, s[ok]])
                    k = np.argsort(-sa)[:48]
                    best[(t, lv["name"])] = (Xa[k], sa[k])
        if c % (CH * 5) == 0:
            log(f"search {mode}: {c + CH} samples")
    out = {}
    for t in targets:
        for lv in LEVELS:
            Xb, sb = best[(t, lv["name"])]
            if not len(Xb):
                out[(t, lv["name"])] = []
                continue
            for it in range(70):                              # hill climbing around the best samples
                sig = 0.12 * (0.93 ** it)
                Xc = np.clip(np.repeat(Xb, 16, 0) + rng.normal(0, sig, (len(Xb) * 16, 8)), LO, HI)
                geo = core(Xc)
                s, ok, _ = objective(geo, t, lv, mode, keepout)
                s = np.where(ok, s, -9.0).reshape(len(Xb), 16)
                k = s.argmax(1)
                better = s[np.arange(len(Xb)), k] > sb
                Xb = np.where(better[:, None], Xc.reshape(len(Xb), 16, 8)[np.arange(len(Xb)), k], Xb)
                sb = np.where(better, s[np.arange(len(Xb)), k], sb)
            geo = core(Xb)
            s, ok, h = objective(geo, t, lv, mode, keepout)
            _, clr = feasible(geo, h, lv, mode == "bench", keepout)
            rows, used = [], []
            for i in np.argsort(-sb):
                if any(np.abs(Xb[i] - u).max() < 0.15 for u in used):      # keep poses that differ
                    continue
                used.append(Xb[i])
                pose = {"LZ_mt_Joint": float(h[i]) / 2, "LZ_it_Joint": float(h[i]) / 2, "Yaw_Joint": float(Xb[i, 0]), **{n: float(Xb[i, 1 + k]) for k, n in enumerate(ARM)}}
                rows.append(dict(level=lv["name"], pose={a: round(b, 4) for a, b in pose.items()}, static_holding_torque={a: round(b, 2) for a, b in holding_torques(pose).items()},
                                 predicted=dict(beyond_bench_front_m=round(float(geo["grasp"][i, 0] - XB), 4), beyond_chassis_front_m=round(float(geo["grasp"][i, 0] - FRONT), 4),
                                                grasp_height_m=round(float(geo["grasp"][i, 2] + h[i] + FLOOR), 4), grasp_y_m=round(float(geo["grasp"][i, 1]), 4),
                                                com_x_m=round(float(geo["com_x"][i]), 4), com_margin_to_front_casters_m=round(float(SUPPORT_FRONT - geo["com_x"][i]), 4),
                                                worst_static_torque_over_limit=round(float(geo["tq"][i]), 3), min_sphere_clearance_m=round(float(clr[i]), 4),
                                                palm_x_axis=[round(float(v), 3) for v in geo["palm_x"][i]])))
                if len(rows) == 3:
                    break
            out[(t, lv["name"])] = rows
            log(f"search {mode} keepout {keepout} target {t} level {lv['name']}: best {rows[0]['predicted']['beyond_bench_front_m'] if mode == 'bench' else rows[0]['predicted']['grasp_height_m']}")
    return out


# ------------------------------------------------------------------------------------------------ simulator
def simulate(cands, mode):
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation

    spec = importlib.util.spec_from_file_location("g1d_cfg", os.path.join(HERE, "..", "sim", "cfg.py"))
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    DT = 1.0 / 120.0
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cpu"))
    floor = sim_utils.CuboidCfg(size=(20.0, 20.0, 0.2), collision_props=sim_utils.CollisionPropertiesCfg())
    floor.func("/World/Floor", floor, translation=(0.0, 0.0, -0.1))
    sensor, sensor_err = None, None
    if mode == "bench":
        bench = sim_utils.CuboidCfg(size=(BENCH_DEPTH, BENCH_WIDTH, BENCH_TOP), collision_props=sim_utils.CollisionPropertiesCfg(),
                                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True), activate_contact_sensors=True)
        bench.func("/World/Bench", bench, translation=(XB + BENCH_DEPTH / 2, 0.0, BENCH_TOP / 2))
        try:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg
            sensor = ContactSensor(ContactSensorCfg(prim_path="/World/Bench", update_period=0.0, history_length=1))
        except Exception:
            sensor_err = traceback.format_exc()
    robot = Articulation(C.make_cfg(pos=(0.0, 0.0, FLOOR + 0.001)))
    sim.reset()
    robot.reset()
    t = lambda v: v.torch if hasattr(v, "torch") else v
    names, bodies = list(robot.joint_names), list(robot.body_names)
    Jn = {n: i for i, n in enumerate(names)}
    Bn = {n: i for i, n in enumerate(bodies)}
    lim = t(robot.data.joint_pos_limits)[0].clone()
    q_def = t(robot.data.default_joint_pos)[0].clone()
    root_def = t(robot.data.root_link_pose_w)[0].clone()
    tgt = q_def.clone()
    ff = torch.zeros_like(tgt)
    stiff = t(robot.data.joint_stiffness)[0].clone()
    force = [0.0]
    wheel_ids = [Jn["Left_Wheel_Joint"], Jn["Right_Wheel_Joint"]]
    robot.write_joint_stiffness_to_sim_index(stiffness=2000.0, joint_ids=wheel_ids)      # brakes: hold the wheel angles

    def step(n=1):
        for _ in range(n):
            robot.set_joint_position_target_index(target=tgt.unsqueeze(0))
            robot.set_joint_effort_target_index(target=ff.unsqueeze(0))
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(DT)
            if sensor is not None:
                sensor.update(DT)
                force[0] = float(t(sensor.data.net_forces_w)[0].norm())

    def tilt():
        x, y, z, w = [float(c) for c in t(robot.data.root_link_pose_w)[0][3:7]]
        return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))

    step(240)
    home = t(robot.data.root_link_pose_w)[0].clone()
    info = dict(bench_force_sensor=("ok" if sensor is not None else ("not used" if mode != "bench" else "FAILED: " + str(sensor_err)[-300:])), home_root=[round(float(v), 5) for v in home[:3]])
    if sensor is not None:                                     # does the sensor see anything at all?  push the hand into the bench top once
        robot.write_joint_state_to_sim_index(position=q_def.unsqueeze(0), velocity=torch.zeros(1, len(names)))
        probe = {"LZ_mt_Joint": 0.0, "LZ_it_Joint": 0.0, "Yaw_Joint": 0.0, "right_shoulder_pitch_joint": -1.2, "right_elbow_joint": 1.0}
        for n, v in probe.items():
            tgt[Jn[n]] = v
        fmax = 0.0
        for _ in range(360):
            step()
            fmax = max(fmax, force[0])
        info["sensor_probe_hand_pressed_on_bench_N"] = round(fmax, 2)
        log(f"sensor probe: max force {fmax:.2f} N")

    def verify(pose, hold):
        robot.write_root_pose_to_sim_index(root_pose=root_def.unsqueeze(0))
        robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6))
        Q = q_def.clone()
        for n, v in pose.items():
            Q[Jn[n]] = v
        robot.write_joint_state_to_sim_index(position=Q.unsqueeze(0), velocity=torch.zeros(1, len(names)))
        tgt[:] = Q
        ff[:] = 0.0
        ids = [Jn[n] for n in pose]
        effort = torch.tensor([500.0 if "LZ" in n else EFFORT.get(n, 25.0) for n in pose])
        tol = torch.tensor([0.002 if "LZ" in n else 0.02 for n in pose])
        for n, v in hold.items():
            ff[Jn[n]] = v
        ff[ids] = torch.minimum(torch.maximum(ff[ids], -effort), effort)
        tmax, fmax = 0.0, 0.0
        for rnd_ in range(3):                                   # 2 s, then two corrections of the feed-forward by what the drive still adds
            for k in range(240 if rnd_ == 0 else 120):
                step()
                tmax, fmax = max(tmax, tilt()), max(fmax, force[0])
                if tmax > 20.0:
                    break
            if tmax > 20.0 or rnd_ == 2:
                break
            q = t(robot.data.joint_pos)[0]
            ff[ids] = torch.minimum(torch.maximum(ff[ids] + stiff[ids] * (tgt[ids] - q[ids]), -effort), effort)
        th, fh, gp, n_ = 0.0, 0.0, np.zeros(3), 0
        for k in range(120):
            if tmax > 20.0:
                break
            step()
            th, fh = max(th, tilt()), max(fh, force[0])
            bp = t(robot.data.body_link_pose_w)[0][Bn[f"{SIDE}_hand_palm_link"]]
            x, y, z, w = [float(c) for c in bp[3:7]]
            ax = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)])
            gp += np.array([float(bp[0]), float(bp[1]), float(bp[2])]) + GRASP_X * ax
            n_ += 1
        q = t(robot.data.joint_pos)[0]
        root = t(robot.data.root_link_pose_w)[0]
        err = (q[ids] - Q[ids]).abs()
        total = (ff[ids] + stiff[ids] * (tgt[ids] - q[ids])).abs() / effort          # feed-forward + what the position drive adds, over the limit
        gp = gp / max(1, n_)
        k_ = int((err / tol).argmax())
        res = dict(tipped_over=bool(tmax > 20.0), tilt_max_deg=round(max(tmax, th), 3), bench_force_max_N=round(max(fmax, fh), 2), bench_force_last_second_N=round(fh, 2),
                   worst_joint=list(pose)[k_], worst_joint_error=round(float(err[k_]), 5), max_holding_torque_over_limit=round(float(total.max()), 3),
                   holding_torque_over_limit={n: round(float(total[i]), 3) for i, n in enumerate(pose)},
                   base_shift_mm=round(math.hypot(float(root[0] - home[0]), float(root[1] - home[1])) * 1000, 2),
                   grasp_point_world=[round(float(v), 4) for v in gp], beyond_bench_front_m=round(float(gp[0]) - XB, 4), beyond_chassis_front_m=round(float(gp[0] - float(root[0])) - FRONT, 4),
                   grasp_height_m=round(float(gp[2]), 4), ax_palm=[round(float(v), 3) for v in ax] if n_ else None)
        res["passed"] = bool((not res["tipped_over"]) and res["tilt_max_deg"] < 1.0 and res["bench_force_max_N"] < 1.0 and bool((err <= tol).all())
                             and res["max_holding_torque_over_limit"] <= 1.0 and res["base_shift_mm"] < 5.0)
        return res

    def dump(name):
        bp = t(robot.data.body_link_pose_w)[0]
        json.dump({b: [round(float(v), 6) for v in bp[i]] for b, i in Bn.items()}, open(os.path.join(HERE, f"poses_{name}.json"), "w"))

    results, dumped = {}, set()
    for key, rows in cands.items():
        for r in rows:
            r["simulated"] = v = verify(r["pose"], r["static_holding_torque"])
            log(f"{mode} {key}: pred {r['predicted']['beyond_bench_front_m']:.3f} @ {r['predicted']['grasp_height_m']:.3f} -> sim {v['beyond_bench_front_m']:.3f} @ {v['grasp_height_m']:.3f} "
                f"tilt {v['tilt_max_deg']} force {v['bench_force_max_N']} err {v['worst_joint_error']} {v['worst_joint']} torque {v['max_holding_torque_over_limit']} shift {v['base_shift_mm']} pass {v['passed']}")
            if v["passed"] and (key[0], key[2]) not in dumped and key[2] == "":
                dumped.add((key[0], key[2]))
                verify(r["pose"], r["static_holding_torque"])
                dump(f"{mode}_{key[0]:.2f}")
        results[key] = rows
    return results, info


def main():
    targets = HEIGHTS if args.mode == "bench" else [0.25]
    cases = [("", 0.0), ("_keepout_0.30", 0.30)] if args.mode == "bench" else [("", 0.0)]
    cands = {}
    for suffix, keepout in cases:
        for (t_, lvn), rows in search(targets, args.mode, args.samples, keepout=keepout).items():
            cands[(t_, lvn, suffix)] = rows
    info = {}
    if not args.search_only:
        cands, info = simulate(cands, args.mode)
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    R["setup"] = dict(bench=dict(top_m=BENCH_TOP, depth_m=BENCH_DEPTH, width_m=BENCH_WIDTH, front_face_ahead_of_chassis_front_m=GAP), grasp_point="0.09 m along +x of right_hand_palm_link",
                      free_joints=["LZ_mt_Joint", "LZ_it_Joint", "Yaw_Joint"] + ARM, fixed="waist yaw 0, left arm tucked, fingers straight",
                      support_front_x_m=SUPPORT_FRONT, floor_below_chassis_origin_m=FLOOR, levels=LEVELS, samples=args.samples,
                      pass_rule="tilt < 1 deg, bench force < 1 N at any time, free revolute joints within 0.02 rad and column within 2 mm of the pose, holding torque <= URDF effort limit, base shift < 5 mm",
                      holding="feed-forward torque per free joint (static torque, corrected twice) + the cfg's position drives; wheels held by a 2000 N m/rad position drive",
                      cases={"bench": "bare bench", "bench_keepout_0.30": "torso, head, shoulders kept out of the 0.30 m above the bench top (pose-search rule only)"},
                      lab_items_behind_bench_front_m=dict(typical_range=[0.35, 0.62], median=0.45, max=0.71))
    for suffix, keepout in cases:
        sec = {}
        for t_ in targets:
            rows = [r for lv in LEVELS for r in cands[(t_, lv["name"], suffix)]]
            passed = [r for r in rows if r.get("simulated", {}).get("passed")]
            if args.mode == "bench":
                best = max(passed, key=lambda r: r["simulated"]["beyond_bench_front_m"]) if passed else None
                sec[f"{t_:.2f}"] = dict(target_height_m=t_, best_passed_beyond_bench_front_m=None if best is None else best["simulated"]["beyond_bench_front_m"],
                                        best_passed_height_m=None if best is None else best["simulated"]["grasp_height_m"], best_passed_level=None if best is None else best["level"],
                                        reaches_0p45=None if best is None else bool(best["simulated"]["beyond_bench_front_m"] >= 0.45),
                                        reaches_0p62=None if best is None else bool(best["simulated"]["beyond_bench_front_m"] >= 0.62),
                                        kinematic_best_per_level={lv["name"]: (cands[(t_, lv["name"], suffix)][0]["predicted"]["beyond_bench_front_m"] if cands[(t_, lv["name"], suffix)] else None) for lv in LEVELS},
                                        n_tried=len(rows), n_passed=len(passed), best=best, tried=rows)
            else:
                best = min(passed, key=lambda r: r["simulated"]["grasp_height_m"]) if passed else None
                sec["floor_0.25m_ahead"] = dict(target_ahead_of_chassis_front_m=t_, lowest_passed_grasp_height_m=None if best is None else best["simulated"]["grasp_height_m"],
                                                at_ahead_of_chassis_front_m=None if best is None else best["simulated"]["beyond_chassis_front_m"],
                                                kinematic_lowest_per_level={lv["name"]: (cands[(t_, lv["name"], suffix)][0]["predicted"]["grasp_height_m"] if cands[(t_, lv["name"], suffix)] else None) for lv in LEVELS},
                                                n_tried=len(rows), n_passed=len(passed), best=best, tried=rows)
        R[args.mode + suffix] = sec
        for k, v in sec.items():
            log(f"RESULT {args.mode + suffix} {k}: " + json.dumps({a: b for a, b in v.items() if a not in ("best", "tried")}))
    R[args.mode + "_run"] = dict(info, wall_seconds=round(time.monotonic() - T0, 1), simulated=not args.search_only)
    json.dump(R, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)
    log("DONE")


try:
    main()
except Exception:
    traceback.print_exc()
    print("[reach] FAILED", flush=True)
finally:
    if app is not None:
        app.close()
