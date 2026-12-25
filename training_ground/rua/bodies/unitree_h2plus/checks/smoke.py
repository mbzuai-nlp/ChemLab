"""Headless smoke test of the Unitree H2 Plus USD (model/usd/h2_plus.usd through sim/cfg.py).  Physics on the CPU.

  --part physics   (default)  three robots in one scene, 5 m apart:
        Free    root free, plain joint position hold, no balance controller            -> test a
        Held    root pinned by the simulator (fix_root_link at spawn), feet touching    -> tests b, c, d, e
        HeldSC  the same with self-collision ON                                          -> rest + hand close/open only
  --part render    the Held robot alone, three PNGs (front, side, three-quarter) into this folder

Writes smoke_result.json (the render part merges its entry into the same file).
Run under the project's Isaac launch rules:  python smoke.py --headless --device cpu [--part render --enable_cameras]
"""
import argparse
import json
import math
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--part", default="physics", choices=["physics", "render"])
ap.add_argument("--hand-armature", type=float, default=None)
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "sim")))
import cfg as C  # noqa: E402

kin = C.kin
DT = 0.005
OUT = os.path.join(HERE, "smoke_result.json")
M = kin.Model()
CONST = kin.body_constants(M)
H0 = CONST["pelvis_height_standing"]


def quat_R(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Bot:
    def __init__(self, art, origin):
        self.a = art
        self.origin = np.array(origin, float)
        self.names = list(art.joint_names)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.bidx = {n: i for i, n in enumerate(art.body_names)}
        self.dev = art.data.joint_pos.torch.device
        self.ids = torch.arange(1, device=self.dev)
        self.tgt = art.data.default_joint_pos.torch[0].cpu().numpy().astype(float).copy()

    def q(self):
        return self.a.data.joint_pos.torch[0].cpu().numpy().astype(float).copy()

    def qd(self):
        return self.a.data.joint_vel.torch[0].cpu().numpy().astype(float).copy()

    def body(self, name):
        p = self.a.data.body_link_pose_w.torch[0, self.bidx[name]].cpu().numpy().astype(float)
        return quat_R(p[3:7]), p[:3] - self.origin

    def verts(self, name):
        R, p = self.body(name)
        return M.mesh_vertices(name) @ R.T + p

    def set_targets(self, d=None):
        for k, v in (d or {}).items():
            self.tgt[self.idx[k]] = v
        self.a.set_joint_position_target_index(target=torch.tensor(self.tgt[None], dtype=torch.float32, device=self.dev))

    def reset(self):
        q = self.a.data.default_joint_pos.torch.clone()
        self.a.write_joint_position_to_sim_index(position=q)
        self.a.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        self.set_targets()

    def set_root(self, x, z):
        pose = torch.tensor([[self.origin[0] + x, self.origin[1], z, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=self.dev)
        self.a.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=self.ids)
        self.a.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=self.dev), env_ids=self.ids)


def build(specs):
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9)).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9)))
    arts = {k: (Articulation(C.make_cfg(f"/World/{k}", pos=(o[0], o[1], H0), hand_armature=args.hand_armature, **kw)), o) for k, (o, kw) in specs.items()}
    for k, (o, kw) in specs.items():
        if kw.get("fix_root"):
            print("[smoke] finish_fix_root", k, json.dumps(C.finish_fix_root(f"/World/{k}")), flush=True)
    return sim, arts


def physics():
    res = {"dt_s": DT, "device": args.device, "hand_armature": args.hand_armature, "solver_iterations": [8, 4],
           "gains_rule": f"stiffness = URDF effort limit / {C.POS_ERR_AT_LIMIT} rad, damping = stiffness * {C.DAMPING_TIME} s (sim/cfg.py)"}
    sim, arts = build({"Free": ((0.0, 5.0), {}), "Held": ((0.0, 0.0), dict(fix_root=True)), "HeldSC": ((0.0, -5.0), dict(fix_root=True, self_collision=True))})
    sim.reset()
    bots = {k: Bot(a, (o[0], o[1], 0.0)) for k, (a, o) in arts.items()}
    for b in bots.values():
        b.reset()
    free, held, sc = bots["Free"], bots["Held"], bots["HeldSC"]
    t_wall = time.time()
    nstep = [0]

    def step(n=1, each=None):
        for i in range(n):
            for b in bots.values():
                b.a.write_data_to_sim()
            sim.step(render=False)
            for b in bots.values():
                b.a.update(DT)
            nstep[0] += 1
            if each is not None:
                each(i)

    step(1)
    # ---------------- e: mass and height as loaded
    mass = float(held.a.data.body_mass.torch[0].sum())
    head_top = float(held.verts("head_yaw_link")[:, 2].max())
    sole = float(min(held.verts("left_ankle_pitch_link")[:, 2].min(), held.verts("right_ankle_pitch_link")[:, 2].min()))
    res["e_mass_height"] = {"mass_loaded_kg": round(mass, 4), "mass_urdf_kg": round(sum(M.mass.values()), 4), "mass_published_kg": "about 70 (H2)",
                            "n_bodies": held.a.num_bodies, "n_joints": held.a.num_joints, "head_top_m": round(head_top, 4),
                            "height_published_m": "about 1.82", "pelvis_height_m": round(float(held.body("pelvis")[1][2]), 4),
                            "lowest_foot_point_m": round(sole, 5), "joint_order_matches_urdf_names": sorted(held.names) == sorted(M.movable)}
    lim = held.a.data.joint_pos_limits.torch[0].cpu().numpy()
    bad = [n for n in held.names if abs(lim[held.idx[n], 0] - M.limits[n][0]) > 1e-4 or abs(lim[held.idx[n], 1] - M.limits[n][1]) > 1e-4]
    res["e_mass_height"]["joint_limits_differing_from_urdf"] = bad
    print("[smoke] e", json.dumps(res["e_mass_height"]), flush=True)

    # ---------------- a (Free) + b (Held, HeldSC): 5 s
    log = {"t": [], "tilt_deg": [], "pelvis_z": []}
    fall = {"t_tilt_10deg": None, "t_tilt_45deg": None, "t_pelvis_below_0.6m": None}
    drift = {k: {"max_err": 0.0, "max_speed_last_s": 0.0} for k in ("Held", "HeldSC")}
    q0 = {k: bots[k].q() for k in ("Held", "HeldSC")}

    def each(i):
        t = (i + 1) * DT
        R, p = free.body("pelvis")
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
        if i % 20 == 19:
            log["t"].append(round(t, 2)); log["tilt_deg"].append(round(tilt, 2)); log["pelvis_z"].append(round(float(p[2]), 3))
        if fall["t_tilt_10deg"] is None and tilt > 10:
            fall["t_tilt_10deg"] = round(t, 3)
        if fall["t_tilt_45deg"] is None and tilt > 45:
            fall["t_tilt_45deg"] = round(t, 3)
        if fall["t_pelvis_below_0.6m"] is None and p[2] < 0.6:
            fall["t_pelvis_below_0.6m"] = round(t, 3)
        for k in ("Held", "HeldSC"):
            e = float(np.abs(bots[k].q() - bots[k].tgt).max())
            drift[k]["max_err"] = max(drift[k]["max_err"], e)
            if t > 4.0:
                drift[k]["max_speed_last_s"] = max(drift[k]["max_speed_last_s"], float(np.abs(bots[k].qd()).max()))

    step(int(5.0 / DT), each)
    R, p = free.body("pelvis")
    res["a_free_standing"] = {**fall, "tilt_deg_at_5s": round(math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2])))), 2),
                              "pelvis_height_at_5s_m": round(float(p[2]), 3), "pelvis_xy_at_5s_m": [round(float(p[0]), 3), round(float(p[1]), 3)],
                              "every_0.1s": log, "finite": bool(np.isfinite(free.q()).all()),
                              "note": "position hold at the standing pose only, no balance controller"}
    print("[smoke] a", json.dumps({k: v for k, v in res["a_free_standing"].items() if k != "every_0.1s"}), flush=True)
    for k, key in (("Held", "b_held_rest_5s"), ("HeldSC", "b2_held_rest_5s_self_collision_on")):
        b = bots[k]
        err = np.abs(b.q() - b.tgt)
        worst = int(np.argmax(err))
        res[key] = {"max_abs_joint_error_during_5s_rad": round(drift[k]["max_err"], 5), "max_abs_joint_error_at_5s_rad": round(float(err.max()), 5),
                    "worst_joint_at_5s": b.names[worst], "max_joint_speed_last_second_rad_s": round(drift[k]["max_speed_last_s"], 5),
                    "max_joint_change_over_5s_rad": round(float(np.abs(b.q() - q0[k]).max()), 5),
                    "lowest_foot_point_m": round(float(min(b.verts("left_ankle_pitch_link")[:, 2].min(), b.verts("right_ankle_pitch_link")[:, 2].min())), 5),
                    "pelvis_height_m": round(float(b.body("pelvis")[1][2]), 5), "finite": bool(np.isfinite(b.q()).all())}
        print("[smoke]", key, json.dumps(res[key]), flush=True)

    # ---------------- c: single joints to targets (Held)
    home = held.tgt.copy()

    def move(b, d, t_settle):
        b.set_targets(d)
        step(int(t_settle / DT))

    def probe(b, names, t_settle):
        rows = {}
        for n in names:
            lo, hi = M.limits[n]
            rows[n] = []
            for frac in (0.15, 0.85):
                tgt = lo + frac * (hi - lo)
                move(b, {n: tgt}, t_settle)
                rows[n].append({"cmd": round(tgt, 4), "got": round(float(b.q()[b.idx[n]]), 4), "err": round(float(b.q()[b.idx[n]] - tgt), 5),
                                "speed": round(float(abs(b.qd()[b.idx[n]])), 4)})
            move(b, {n: float(home[b.idx[n]])}, t_settle)
            rows[n].append({"cmd": round(float(home[b.idx[n]]), 4), "got": round(float(b.q()[b.idx[n]]), 4),
                            "err": round(float(b.q()[b.idx[n]] - home[b.idx[n]]), 5), "speed": round(float(abs(b.qd()[b.idx[n]])), 4)})
        return rows

    def summary(rows):
        w = max(((abs(r["err"]), n) for n, rr in rows.items() for r in rr))
        return {"joints": len(rows), "targets_each": 3, "max_abs_error_rad": round(w[0], 5), "worst_joint": w[1],
                "max_end_speed_rad_s": round(max(r["speed"] for rr in rows.values() for r in rr), 4)}

    c = {"targets": "15 % and 85 % of the URDF limit range, then back to the standing pose; one joint at a time, others held"}
    for g, t_settle in (("waist", 1.5), ("head", 1.0), ("arms", 1.5), ("hands", 0.6)):
        rows = probe(held, C.GROUPS[g], t_settle)
        c[g] = {"settle_s": t_settle, **summary(rows), "per_joint": rows}
        print("[smoke] c", g, json.dumps({k: v for k, v in c[g].items() if k != "per_joint"}), flush=True)
    # full-hand close / open, both hands, on Held (self-collision off) and HeldSC (on)
    flex = [n for n in C.GROUPS["hands"] if not n.endswith("_AA") and "pinky_CMC" not in n]

    def hand_cycle(b):
        out = {}
        close = {n: M.limits[n][0] + 0.8 * (M.limits[n][1] - M.limits[n][0]) for n in flex}
        ids = [b.idx[n] for n in C.GROUPS["hands"]]
        for label, tgt in (("close_80pct", close), ("open", {n: 0.0 for n in flex})):
            start = {n: b.tgt[b.idx[n]] for n in flex}
            peak = [0.0]
            for i in range(int(1.0 / DT)):                       # 1 s ramp
                s = (i + 1) / (1.0 / DT)
                b.set_targets({n: start[n] + s * (tgt[n] - start[n]) for n in flex})
                step(1)
            jit = [0.0]

            def each(i):
                if i >= int(0.5 / DT):
                    jit[0] = max(jit[0], float(np.abs(b.qd()[ids]).max()))
            step(int(1.0 / DT), each)                            # 1 s hold
            err = np.abs(b.q()[ids] - b.tgt[ids])
            out[label] = {"max_abs_error_rad": round(float(err.max()), 5), "worst_joint": C.GROUPS["hands"][int(np.argmax(err))],
                          "joints_within_0.02_rad": int((err < 0.02).sum()), "of": len(ids),
                          "max_speed_last_0.5s_rad_s": round(jit[0], 4), "finite": bool(np.isfinite(b.q()).all())}
        return out

    c["full_hand_close_open_self_collision_off"] = hand_cycle(held)
    print("[smoke] c hand", json.dumps(c["full_hand_close_open_self_collision_off"]), flush=True)
    c["full_hand_close_open_self_collision_on"] = hand_cycle(sc)
    print("[smoke] c hand SC", json.dumps(c["full_hand_close_open_self_collision_on"]), flush=True)
    res["c_joint_targets"] = c

    # ---------------- d: pelvis lowered to the squat height, legs following (Held)
    env = json.load(open(os.path.join(C.MODEL_DIR, "reach_envelope.json")))["pelvis_lowering"]
    h_low, dx_low = env["lowest_pelvis_height_m"], env["pelvis_shift_used_m"]
    T_MOVE = 6.0
    n = int(T_MOVE / DT)
    s = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    hs, dxs = H0 + s * (h_low - H0), s * dx_low
    legq, ok_all = {}, True
    for side in ("left", "right"):
        q, r, ok = kin.leg_ik(M, side, dxs, hs, 0.0, const=CONST)
        legq[side] = q
        ok_all &= bool(ok.all())
    d = {"pelvis_height_target_m": h_low, "pelvis_shift_target_m": dx_low, "move_time_s": T_MOVE, "ik_path_inside_limits": ok_all,
         "how": "the held root is moved with write_root_link_pose_to_sim_index every step; the 12 leg joints get the leg-IK targets "
                "(feet flat at their standing place) as position targets; floor contact is on"}
    foot0 = {sd: held.body(f"{sd}_ankle_pitch_link")[1].copy() for sd in ("left", "right")}
    legn = {sd: [f"{sd}_{j}_joint" for j in kin.LEG] for sd in ("left", "right")}
    track = [0.0]

    def run_path(order):
        for i in order:
            held.set_targets({nm: float(legq[sd][i, k]) for sd in ("left", "right") for k, nm in enumerate(legn[sd])})
            held.set_root(float(dxs[i]), float(hs[i]))
            step(1)
            track[0] = max(track[0], max(abs(held.q()[held.idx[nm]] - held.tgt[held.idx[nm]]) for sd in legn for nm in legn[sd]))

    def foot_state():
        out = {}
        for sd in ("left", "right"):
            R, p = held.body(f"{sd}_ankle_pitch_link")
            v = held.verts(f"{sd}_ankle_pitch_link")
            out[sd] = {"tilt_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2])))), 3), "lowest_point_m": round(float(v[:, 2].min()), 5),
                       "highest_sole_corner_m": round(float(np.sort(v[:, 2])[: max(4, len(v) // 50)].max()), 5),
                       "moved_xy_m": [round(float(p[0] - foot0[sd][0]), 4), round(float(p[1] - foot0[sd][1]), 4)]}
        return out

    run_path(range(n))
    step(int(2.0 / DT))
    legs_all = legn["left"] + legn["right"]
    err = {nm: float(held.q()[held.idx[nm]] - held.tgt[held.idx[nm]]) for nm in legs_all}
    d["at_squat"] = {"pelvis_height_m": round(float(held.body("pelvis")[1][2]), 4), "pelvis_x_m": round(float(held.body("pelvis")[1][0]), 4),
                     "leg_targets_rad": {nm: round(float(held.tgt[held.idx[nm]]), 4) for nm in legn["right"]},
                     "leg_joint_error_rad": {nm: round(v, 5) for nm, v in err.items()}, "max_abs_leg_error_rad": round(max(abs(v) for v in err.values()), 5),
                     "max_leg_tracking_error_during_move_rad": round(float(track[0]), 5), "feet": foot_state(),
                     "max_joint_speed_rad_s": round(float(np.abs(held.qd()).max()), 4), "finite": bool(np.isfinite(held.q()).all())}
    print("[smoke] d squat", json.dumps(d["at_squat"]), flush=True)
    run_path(range(n - 1, -1, -1))
    step(int(1.0 / DT))
    err = {nm: float(held.q()[held.idx[nm]] - held.tgt[held.idx[nm]]) for nm in legs_all}
    d["back_at_standing"] = {"pelvis_height_m": round(float(held.body("pelvis")[1][2]), 4), "max_abs_leg_error_rad": round(max(abs(v) for v in err.values()), 5),
                             "feet": foot_state()}
    print("[smoke] d back", json.dumps(d["back_at_standing"]), flush=True)
    res["d_squat"] = d
    res["sim_steps"] = nstep[0]
    res["wall_s"] = round(time.time() - t_wall, 1)
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    res["renders"] = old.get("renders")
    json.dump(res, open(OUT, "w"), indent=1)
    print("[smoke] PHYSICS DONE", res["wall_s"], "s", nstep[0], "steps", flush=True)


def render():
    from isaaclab.sensors import Camera, CameraCfg
    info = {"files": [], "ok": False}
    sim, arts = build({"Held": ((0.0, 0.0), dict(fix_root=True))})
    views = {"front": ((3.2, 0.0, 1.1), (0.0, 0.0, 0.95)), "side": ((0.0, -3.2, 1.1), (0.0, 0.0, 0.95)), "three_quarter": ((2.4, -2.2, 1.6), (0.0, 0.0, 0.9))}
    cams = {}
    for k in views:
        cams[k] = Camera(CameraCfg(prim_path=f"/World/cam_{k}", update_period=0, height=1080, width=720, data_types=["rgb"],
                                   spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 50.0))))
    sim.reset()
    b = Bot(arts["Held"][0], (0.0, 0.0, 0.0))
    b.reset()
    for k, (eye, tgt) in views.items():
        cams[k].set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32), torch.tensor([tgt], dtype=torch.float32))
    for i in range(40):
        b.a.write_data_to_sim()
        sim.step(render=True)
        b.a.update(DT)
        for c in cams.values():
            c.update(DT)
    from PIL import Image
    for k, c in cams.items():
        rgb = c.data.output["rgb"]
        rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[0].cpu().numpy()[..., :3].astype(np.uint8)
        fn = os.path.join(HERE, f"render_{k}.png")
        Image.fromarray(rgb).save(fn)
        info["files"].append({"file": os.path.basename(fn), "mean": round(float(rgb.mean()), 2), "std": round(float(rgb.std()), 2)})
    info["ok"] = all(f["std"] > 3.0 for f in info["files"])
    old = json.load(open(OUT)) if os.path.exists(OUT) else {}
    old["renders"] = info
    json.dump(old, open(OUT, "w"), indent=1)
    print("[smoke] RENDER DONE", json.dumps(info), flush=True)


try:
    physics() if args.part == "physics" else render()
except Exception:
    import traceback

    traceback.print_exc()
    print("[smoke] FAILED", flush=True)
finally:
    app.close()
