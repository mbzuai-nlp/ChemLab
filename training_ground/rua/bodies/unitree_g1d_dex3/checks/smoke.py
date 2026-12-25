"""Headless smoke test of the Unitree G1-D + Dex3-1 articulation (model/usd, sim/cfg.py) with physics running (PhysX on CPU, dt 1/120 s).

Measures and writes checks/smoke_result.json:
  a  rest 5 s on the floor: root height, tilt, drift, which wheels touch
  b  column: both stages to full stroke and back (achieved vs commanded, time, tilt)
  c  waist pitch 45 / 90 deg and waist yaw +-90 deg with the column at mid height (tilt, whole-body centre of mass vs the wheels), plus the
     worst forward lean (column up, waist 90 deg, both arms stretched ahead)
  d  every arm joint and every hand joint to 3 targets inside its limits (achieved vs commanded, drive torque), for the default gains and
     for the stiff reference gains; static shoulder torque with the arm stretched out (-> payload the 25 N m limit leaves)
  e  base: 1 m forward and a 90 deg turn on the spot through the two wheel joints (differential drive): open loop (a fixed wheel-speed
     profile), then the same closed on wheel odometry
  f  total mass as loaded
Also writes checks/poses_<name>.json (every body's world pose) for checks/render_soft.py.
Nothing here fixes the base or changes a vendor number.  Run: python smoke.py --headless --device cpu [--self_collision 1] [--tag x]
"""
import argparse
import importlib.util
import json
import math
import os
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--self_collision", type=int, default=0)
ap.add_argument("--sections", default="a,b,c,d,e")
ap.add_argument("--tag", default="")
from isaaclab.app import AppLauncher

AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("g1d_cfg", os.path.join(HERE, "..", "sim", "cfg.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

DT = 1.0 / 120.0
T0 = time.monotonic()
OUT = os.path.join(HERE, f"smoke_result{('_' + args.tag) if args.tag else ''}.json")
R = dict(dt=DT, device="cpu", self_collision=bool(args.self_collision), sections=args.sections, errors=[])


def log(m):
    print(f"[smoke] {time.monotonic() - T0:7.1f} {m}", flush=True)


def flush():
    json.dump(R, open(OUT + ".tmp", "w"), indent=1)
    os.replace(OUT + ".tmp", OUT)


def t(v):
    return v.torch if hasattr(v, "torch") else v


def rmat(q):
    x, y, z, w = [float(c) for c in q]
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cpu"))
    floor = sim_utils.CuboidCfg(size=(20.0, 20.0, 0.2), collision_props=sim_utils.CollisionPropertiesCfg(),
                                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)))
    floor.func("/World/Floor", floor, translation=(0.0, 0.0, -0.1))
    robot = Articulation(C.make_cfg(self_collision=bool(args.self_collision)))
    sim.reset()
    robot.reset()
    names, bodies = list(robot.joint_names), list(robot.body_names)
    J = {n: i for i, n in enumerate(names)}
    B = {n: i for i, n in enumerate(bodies)}
    lim = t(robot.data.joint_pos_limits)[0].clone()
    q_def = t(robot.data.default_joint_pos)[0].clone()
    tgt = q_def.clone()
    vt = torch.zeros_like(tgt)
    wheel_ids = [J["Left_Wheel_Joint"], J["Right_Wheel_Joint"]]
    root_def = t(robot.data.root_link_pose_w)[0].clone()
    R["n_joints"], R["n_bodies"] = len(names), len(bodies)
    R["joint_names"] = names
    R["limits"] = {n: [round(float(lim[i, 0]), 5), round(float(lim[i, 1]), 5)] for n, i in J.items() if "Caster" not in n and "Wheel" not in n}
    mass = t(robot.data.body_mass)[0].reshape(-1)
    R["f_mass"] = dict(loaded_kg=round(float(mass.sum()), 4), urdf_kg=71.597, per_body_min_kg=round(float(mass.min()), 6))
    log(f"joints {len(names)} bodies {len(bodies)} mass {float(mass.sum()):.3f}")
    flush()

    def step(n=1):
        for _ in range(n):
            robot.set_joint_position_target_index(target=tgt.unsqueeze(0))
            robot.set_joint_velocity_target_index(target=vt[wheel_ids].unsqueeze(0), joint_ids=wheel_ids)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(DT)

    def state():
        pose = t(robot.data.root_link_pose_w)[0]
        M = rmat(pose[3:7])
        bp = t(robot.data.body_link_pose_w)[0]
        com = (t(robot.data.body_com_pos_w)[0] * mass[:, None]).sum(0) / mass.sum()
        d = [float(com[k] - pose[k]) for k in range(3)]
        com_b = [sum(M[r][c] * d[r] for r in range(3)) for c in range(3)]          # centre of mass in the chassis frame
        cz = {w: float(bp[B[w], 2]) - (C.WHEEL_RADIUS if w in ("Left_Wheel_Link", "RIght_Wheel_Link") else C.CASTER_WHEEL_RADIUS)
              for w in bodies if "Wheel_Link" in w}
        sup = {}
        for w in bodies:
            if "Wheel_Link" in w:
                dd = [float(bp[B[w], k] - pose[k]) for k in range(3)]
                sup[w] = sum(M[r][0] * dd[r] for r in range(3))
        return dict(x=float(pose[0]), y=float(pose[1]), z=float(pose[2]), tilt_deg=math.degrees(math.acos(max(-1.0, min(1.0, M[2][2])))),
                    pitch_down_deg=math.degrees(math.asin(max(-1.0, min(1.0, -M[2][0])))), roll_deg=math.degrees(math.asin(max(-1.0, min(1.0, M[2][1])))),
                    yaw_deg=math.degrees(math.atan2(M[1][0], M[0][0])), com_chassis=[round(c, 4) for c in com_b],
                    wheel_bottom_clearance_mm={k: round(v * 1000, 2) for k, v in cz.items()},
                    support_front_x=round(max(v for k, v in sup.items() if "Caster_F" in k), 4),
                    support_rear_x=round(min(v for k, v in sup.items() if "Caster_R" in k), 4),
                    head_top_m=round(float(bp[B["head_link"], 2]) + 0.5306 * rmat(bp[B["head_link"], 3:7])[2][2], 4))

    def rnd(d, k=4):
        return {a: (round(b, k) if isinstance(b, float) else b) for a, b in d.items()}

    def dump_pose(name):
        bp = t(robot.data.body_link_pose_w)[0]
        json.dump({b: [round(float(v), 6) for v in bp[i]] for b, i in B.items()}, open(os.path.join(HERE, f"poses_{name}.json"), "w"))

    def reset_robot():
        robot.write_root_pose_to_sim_index(root_pose=root_def.unsqueeze(0))
        robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6))
        robot.write_joint_state_to_sim_index(position=q_def.unsqueeze(0), velocity=torch.zeros(1, len(names)))
        tgt[:] = q_def
        vt[:] = 0.0
        step(240)

    def move(goal, rate, hold, tip_deg=20.0):
        """Ramp the named joints' targets to goal at `rate` (unit/s), hold; returns worst tilt and whether it tipped (tilt > tip_deg)."""
        start = {n: float(tgt[J[n]]) for n in goal}
        n_ramp = max(1, int(math.ceil(max(abs(goal[n] - start[n]) for n in goal) / rate / DT)))
        worst, tipped = 0.0, False
        for k in range(n_ramp + int(hold / DT)):
            a = min(1.0, (k + 1) / n_ramp)
            for n in goal:
                tgt[J[n]] = start[n] + a * (goal[n] - start[n])
            step()
            if k % 6 == 0:
                M = rmat(t(robot.data.root_link_pose_w)[0][3:7])
                tl = math.degrees(math.acos(max(-1.0, min(1.0, M[2][2]))))
                worst = max(worst, tl)
                if tl > tip_deg:
                    tipped = True
                    break
        return worst, tipped

    def jq(n):
        return float(t(robot.data.joint_pos)[0][J[n]])

    def jtau(n):
        return float(t(robot.data.applied_torque)[0][J[n]])

    # ---------------------------------------------------------------- a  rest
    step(1)
    s0 = state()
    zs, tilts, s_1s = [], [], None
    for k in range(int(5.0 / DT)):
        step()
        if k == int(1.0 / DT):
            s_1s = state()
        if k % 12 == 0:
            p = t(robot.data.root_link_pose_w)[0]
            zs.append(float(p[2]))
            tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, rmat(p[3:7])[2][2])))))
    s1 = state()
    lv = t(robot.data.root_link_vel_w)[0] if hasattr(robot.data, "root_link_vel_w") else None
    qerr = (t(robot.data.joint_pos)[0] - tgt).abs()
    arm_ids = [i for n, i in J.items() if "Caster" not in n and "Wheel" not in n]
    R["a_rest"] = dict(seconds=5.0, start=rnd(s0), end=rnd(s1), z_min=round(min(zs), 5), z_max=round(max(zs), 5), z_last_second_range_mm=round((max(zs[-10:]) - min(zs[-10:])) * 1000, 3),
                       tilt_max_deg=round(max(tilts), 4), tilt_end_deg=round(tilts[-1], 4), drift_xy_mm=round(math.hypot(s1["x"] - s0["x"], s1["y"] - s0["y"]) * 1000, 3),
                       drift_xy_mm_after_first_second=round(math.hypot(s1["x"] - s_1s["x"], s1["y"] - s_1s["y"]) * 1000, 3),
                       yaw_drift_deg=round(s1["yaw_deg"] - s0["yaw_deg"], 4), end_speed=None if lv is None else [round(float(v), 5) for v in lv],
                       max_joint_error_rad=round(float(qerr[arm_ids].max()), 5), worst_joint=names[arm_ids[int(qerr[arm_ids].argmax())]],
                       expected_z_if_drive_wheels_on_floor=C.FLOOR_BELOW_ORIGIN)
    dump_pose("rest")
    log(f"a rest: z {s1['z']:.4f} tilt {tilts[-1]:.3f} deg drift {R['a_rest']['drift_xy_mm']} mm clear {s1['wheel_bottom_clearance_mm']}")
    flush()
    secs = args.sections.split(",")

    # ---------------------------------------------------------------- b  column
    if "b" in secs:
        res = {}
        for label, goal in (("up", 0.21), ("down", 0.0)):
            # target ramped at the URDF speed limit (0.05 m/s per stage); PhysX's own joint speed limit cannot be used (see sim/cfg.py)
            start = float(tgt[J["LZ_mt_Joint"]])
            n_ramp = int(round(abs(goal - start) / C.COLUMN_MAX_SPEED / DT))
            worst, tk, t_reach, torque_max = 0.0, 0, None, 0.0
            while tk < n_ramp + int(5.0 / DT):
                a_ = min(1.0, (tk + 1) / n_ramp)
                tgt[J["LZ_mt_Joint"]] = tgt[J["LZ_it_Joint"]] = start + a_ * (goal - start)
                step()
                tk += 1
                if tk % 6 == 0:
                    worst = max(worst, state()["tilt_deg"])
                    torque_max = max(torque_max, abs(jtau("LZ_mt_Joint")))
                if tk >= n_ramp and abs(jq("LZ_mt_Joint") - goal) < 1e-3 and abs(jq("LZ_it_Joint") - goal) < 1e-3:
                    t_reach = tk * DT
                    break
            step(120)
            s = state()
            res[label] = dict(commanded_each=goal, achieved_mt=round(jq("LZ_mt_Joint"), 5), achieved_it=round(jq("LZ_it_Joint"), 5),
                              seconds_to_within_1mm=None if t_reach is None else round(t_reach, 2), tilt_max_deg=round(worst, 4), tilt_end_deg=round(s["tilt_deg"], 4),
                              drive_force_max_N=round(torque_max, 1), hold_force_mt_N=round(jtau("LZ_mt_Joint"), 1), hold_force_it_N=round(jtau("LZ_it_Joint"), 1), head_top_m=s["head_top_m"],
                              root_z=round(s["z"], 5), com_chassis=s["com_chassis"])
            if label == "up":
                dump_pose("column_up")
            log(f"b column {label}: {res[label]}")
        res["stroke_total_m"] = round(res["up"]["achieved_mt"] + res["up"]["achieved_it"], 4)
        R["b_column"] = res
        flush()

    # ---------------------------------------------------------------- c  waist
    if "c" in secs:
        res = {}
        move({"LZ_mt_Joint": 0.105, "LZ_it_Joint": 0.105}, 0.05, 1.0)
        P, Y = C.WAIST_PITCH, C.WAIST_YAW

        def waist(label, goal, extra=None, rate=0.5):
            g = dict(goal)
            g.update(extra or {})
            worst, tipped = move(g, rate, 2.0)
            s = state()
            res[label] = dict(commanded_deg={k: round(math.degrees(v), 1) for k, v in goal.items()}, achieved_deg={k: round(math.degrees(jq(k)), 2) for k in goal},
                              drive_torque_Nm={k: round(jtau(k), 1) for k in (P, Y)}, tilt_max_deg=round(worst, 3), tilt_end_deg=round(s["tilt_deg"], 3),
                              pitch_down_end_deg=round(s["pitch_down_deg"], 3), roll_end_deg=round(s["roll_deg"], 3), tipped_over=tipped,
                              com_chassis=s["com_chassis"], support_front_x=s["support_front_x"], support_rear_x=s["support_rear_x"],
                              com_margin_to_front_support_m=round(s["support_front_x"] - s["com_chassis"][0], 4),
                              wheel_bottom_clearance_mm=s["wheel_bottom_clearance_mm"], root_drift_mm=round(math.hypot(s["x"], s["y"]) * 1000, 1))
            log(f"c {label}: tilt max {worst:.2f} end {s['tilt_deg']:.2f} tipped {tipped} com {s['com_chassis']} torque {res[label]['drive_torque_Nm']} ach {res[label]['achieved_deg']}")
            flush()
            if tipped:
                reset_robot()
                move({"LZ_mt_Joint": 0.105, "LZ_it_Joint": 0.105}, 0.05, 1.0)
            return tipped

        waist("pitch_45", {P: math.radians(45)})
        if not waist("pitch_90", {P: math.radians(90)}):
            dump_pose("waist_pitch_90")
        waist("pitch_0", {P: 0.0})
        waist("yaw_+90", {Y: math.radians(90)})
        waist("yaw_-90", {Y: math.radians(-90)})
        waist("yaw_0", {Y: 0.0})
        waist("pitch_90_yaw_90", {P: math.radians(90), Y: math.radians(90)})
        waist("back_to_0", {P: 0.0, Y: 0.0})
        # worst forward lean: column fully up, waist 90 deg, both arms stretched ahead along the torso (shoulder pitch -pi/2 from "down" is
        # forward of the torso; with the torso horizontal the arm must point along the torso axis: shoulder pitch -3.0, elbow +pi/2 = straight)
        move({"LZ_mt_Joint": 0.21, "LZ_it_Joint": 0.21}, 0.05, 1.0)
        if not waist("worst_lean_column_up_pitch_90_arms_ahead", {P: math.radians(90)},
                     extra={"left_shoulder_pitch_joint": -3.0, "right_shoulder_pitch_joint": -3.0, "left_elbow_joint": 1.5708, "right_elbow_joint": 1.5708}):
            dump_pose("worst_lean")
        R["c_waist"] = res
        reset_robot()
        flush()

    # ---------------------------------------------------------------- d  arm and hand joints
    if "d" in secs:
        def sweep(group, rate, hold):
            rows = {}
            base = sorted({n.split("_", 1)[1] for n in names if any(k in n for k in group) and n.startswith(("left_", "right_"))})
            for jn in base:
                for frac in (0.25, 0.5, 0.75):
                    goal = {}
                    for side in ("left", "right"):
                        n = f"{side}_{jn}"
                        goal[n] = float(lim[J[n], 0]) + frac * float(lim[J[n], 1] - lim[J[n], 0])
                    move(goal, rate, hold)
                    for n, g in goal.items():
                        rows.setdefault(n, []).append(dict(commanded=round(g, 4), achieved=round(jq(n), 4), error=round(jq(n) - g, 4), drive_torque=round(jtau(n), 3)))
                move({f"{s}_{jn}": float(q_def[J[f"{s}_{jn}"]]) for s in ("left", "right")}, rate, 0.5)
            return rows

        def summary(rows):
            worst = max(((abs(r["error"]), n, r) for n, rr in rows.items() for r in rr), key=lambda x: x[0])
            return dict(n_joints=len(rows), n_targets=sum(len(v) for v in rows.values()), max_abs_error_rad=worst[0], worst_joint=worst[1], worst_row=worst[2],
                        mean_abs_error_rad=round(sum(abs(r["error"]) for rr in rows.values() for r in rr) / sum(len(v) for v in rows.values()), 5))

        arms = sweep(("shoulder", "elbow", "wrist"), 2.0, 1.5)
        R["d_arms_default_gains"] = dict(gains="G129_CFG_WITH_DEX3_BASE_FIX (100/100/40/40/20, 15/15/8/8/4)", summary=summary(arms), rows=arms)
        log(f"d arms default: {R['d_arms_default_gains']['summary']}")
        flush()
        reset_robot()
        hands = sweep(("_hand_",), 2.0, 1.0)
        R["d_hands"] = dict(gains="G129_CFG_WITH_DEX3_BASE_FIX (8 / 1.5)", summary=summary(hands), rows=hands)
        log(f"d hands: {R['d_hands']['summary']}")
        flush()
        reset_robot()
        # arm stretched straight ahead, horizontal: what holding it costs the shoulder (limit 25 N m)
        move({"right_shoulder_pitch_joint": -1.5708, "right_elbow_joint": 1.5708, "right_shoulder_roll_joint": 0.0}, 1.0, 2.0)
        bp = t(robot.data.body_link_pose_w)[0]
        sh, pm = bp[B["right_shoulder_pitch_link"]], bp[B["right_hand_palm_link"]]
        Mp = rmat(pm[3:7])
        gx = [float(pm[k]) + C.GRASP_X * Mp[k][0] for k in range(3)]
        lever = math.hypot(gx[0] - float(sh[0]), gx[1] - float(sh[1]))
        tau = abs(jtau("right_shoulder_pitch_joint"))
        R["d_arm_outstretched"] = dict(shoulder_pitch_commanded=-1.5708, achieved=round(jq("right_shoulder_pitch_joint"), 4), elbow_achieved=round(jq("right_elbow_joint"), 4),
                                       shoulder_pitch_hold_torque_Nm=round(tau, 2), elbow_hold_torque_Nm=round(abs(jtau("right_elbow_joint")), 2),
                                       wrist_pitch_hold_torque_Nm=round(abs(jtau("right_wrist_pitch_joint")), 3),
                                       grasp_point_lever_from_shoulder_m=round(lever, 3), grasp_point_height_m=round(gx[2], 3),
                                       payload_left_by_25Nm_shoulder_limit_kg=round((25.0 - tau) / (9.81 * lever), 2),
                                       note="derived from the measured hold torque, not a lift test; the 5 N m wrist limit is the tighter one for loads held away from the wrist")
        log(f"d outstretched: {R['d_arm_outstretched']}")
        dump_pose("arm_out")
        flush()
        reset_robot()
        # the stiff reference gains, same sweep
        ids = [J[n] for n in names if any(k in n for k in ("shoulder", "elbow", "wrist"))]
        robot.write_joint_stiffness_to_sim_index(stiffness=C.ARM_GAINS_STIFF["stiffness"], joint_ids=ids)
        robot.write_joint_damping_to_sim_index(damping=C.ARM_GAINS_STIFF["damping"], joint_ids=ids)
        robot.write_joint_armature_to_sim_index(armature=C.ARM_GAINS_STIFF["armature"], joint_ids=ids)
        step(120)
        arms2 = sweep(("shoulder", "elbow", "wrist"), 2.0, 1.5)
        R["d_arms_stiff_gains"] = dict(gains="G1_INSPIRE_FTP_CFG (3000 / 100, armature 0.001), URDF effort limits", summary=summary(arms2), rows=arms2)
        log(f"d arms stiff: {R['d_arms_stiff_gains']['summary']}")
        g = C.ARM_GAINS_DEX3
        import re
        for pat, v in g["stiffness"].items():
            jj = [J[n] for n in names if re.fullmatch(pat, n)]
            robot.write_joint_stiffness_to_sim_index(stiffness=v, joint_ids=jj)
            robot.write_joint_damping_to_sim_index(damping=g["damping"][pat], joint_ids=jj)
        robot.write_joint_armature_to_sim_index(armature=g["armature"], joint_ids=ids)
        reset_robot()
        flush()

    # ---------------------------------------------------------------- e  base
    if "e" in secs:
        SIGN = {"Left_Wheel_Joint": -1.0, "Right_Wheel_Joint": 1.0}     # URDF axes: left 0 -1 0, right 0 1 0; forward roll = +y rotation

        def profile(dist, vmax, acc, left, right):
            """Open-loop trapezoid of wheel rim travel `dist` (m); left/right = direction factors.  Returns commanded wheel angle."""
            ta = vmax / acc
            da = 0.5 * acc * ta * ta
            tc = (dist - 2 * da) / vmax
            n = int(round((2 * ta + tc) / DT))
            ang = 0.0
            turned = [0.0, 0.0]                                   # wheel joint readings wrap at 2 pi: unwrap them
            prev_ = [jq("Left_Wheel_Joint"), jq("Right_Wheel_Joint")]
            for k in range(n):
                tt = (k + 0.5) * DT
                v = acc * tt if tt < ta else (vmax if tt < ta + tc else max(0.0, acc * (2 * ta + tc - tt)))
                w = v / C.WHEEL_RADIUS
                ang += w * DT
                vt[J["Left_Wheel_Joint"]] = SIGN["Left_Wheel_Joint"] * left * w
                vt[J["Right_Wheel_Joint"]] = SIGN["Right_Wheel_Joint"] * right * w
                step()
                for i_, n_ in enumerate(("Left_Wheel_Joint", "Right_Wheel_Joint")):
                    turned[i_] += (jq(n_) - prev_[i_] + math.pi) % (2 * math.pi) - math.pi
                    prev_[i_] = jq(n_)
            vt[:] = 0.0
            step(180)
            return ang, n * DT, turned

        def drive_closed(rim_left, rim_right, vmax, acc, timeout=20.0):
            """The same drive closed on wheel odometry: each wheel's speed = P control (4 /s) on its remaining rim travel, speed and
            acceleration limited; travel measured from the wheel joint angles (unwrapped; the joint SPEED readings are biased under
            load and integrating them gave 24 deg of yaw error on the straight run).  No ground-truth pose is fed back."""
            goal = {"Left_Wheel_Joint": rim_left, "Right_Wheel_Joint": rim_right}
            done_ = {k: 0.0 for k in goal}
            v_now = {k: 0.0 for k in goal}
            sat, k_, quiet = 0, 0, 0
            prev = {n: jq(n) for n in goal}
            while k_ < int(timeout / DT) and quiet < 30:
                for n in goal:
                    want = max(-vmax, min(vmax, 4.0 * (goal[n] - done_[n])))
                    v_now[n] += max(-acc * DT, min(acc * DT, want - v_now[n]))
                    vt[J[n]] = SIGN[n] * v_now[n] / C.WHEEL_RADIUS
                step()
                k_ += 1
                for n in goal:
                    dq = (jq(n) - prev[n] + math.pi) % (2 * math.pi) - math.pi
                    prev[n] = jq(n)
                    done_[n] += SIGN[n] * dq * C.WHEEL_RADIUS
                sat += int(any(abs(jtau(n)) > 7.99 for n in goal))
                quiet = quiet + 1 if all(abs(goal[n] - done_[n]) < 5e-4 for n in goal) else 0
            vt[:] = 0.0
            step(180)
            return dict(seconds=round(k_ * DT, 2), rim_travel_m={n: round(done_[n], 4) for n in goal}, timed_out=bool(quiet < 30))

        s0 = state()
        ang, secs_, turned = profile(1.0, 0.3, 0.5, 1.0, 1.0)
        s1 = state()
        R["e_drive_forward"] = dict(commanded_m=1.0, commanded_wheel_angle_rad=round(ang, 4), wheel_angle_achieved_rad=[round(turned[0], 4), round(turned[1], 4)],
                                    seconds=round(secs_, 2), achieved_dx_m=round(s1["x"] - s0["x"], 4), achieved_dy_m=round(s1["y"] - s0["y"], 4),
                                    yaw_change_deg=round(s1["yaw_deg"] - s0["yaw_deg"], 3), tilt_end_deg=round(s1["tilt_deg"], 3), root_z_end=round(s1["z"], 5),
                                    wheel_bottom_clearance_mm=s1["wheel_bottom_clearance_mm"])
        log(f"e forward: {R['e_drive_forward']}")
        dump_pose("after_drive")
        flush()
        arc = (math.pi / 2) * C.WHEEL_TRACK / 2
        ang, secs_, turned = profile(arc, 0.15, 0.3, -1.0, 1.0)                   # left wheel back, right wheel forward = turn left (+yaw)
        s2 = state()
        dyaw = (s2["yaw_deg"] - s1["yaw_deg"] + 180) % 360 - 180
        R["e_turn_90"] = dict(commanded_deg=90.0, commanded_wheel_angle_rad=round(ang, 4), wheel_angle_achieved_rad=[round(turned[0], 4), round(turned[1], 4)], commanded_rim_travel_m=round(arc, 4), seconds=round(secs_, 2), achieved_yaw_deg=round(dyaw, 3),
                              position_shift_mm=round(math.hypot(s2["x"] - s1["x"], s2["y"] - s1["y"]) * 1000, 1), tilt_end_deg=round(s2["tilt_deg"], 3))
        log(f"e turn: {R['e_turn_90']}")
        flush()
        # the same two moves closed on wheel odometry
        reset_robot()
        s0 = state()
        info = drive_closed(1.0, 1.0, 0.3, 0.5)
        s1 = state()
        R["e_drive_forward_odometry_loop"] = dict(commanded_m=1.0, achieved_dx_m=round(s1["x"] - s0["x"], 4), achieved_dy_m=round(s1["y"] - s0["y"], 4),
                                                  yaw_change_deg=round(s1["yaw_deg"] - s0["yaw_deg"], 3), tilt_end_deg=round(s1["tilt_deg"], 3), **info)
        log(f"e forward (odometry loop): {R['e_drive_forward_odometry_loop']}")
        info = drive_closed(-arc, arc, 0.15, 0.3)
        s2 = state()
        dyaw = (s2["yaw_deg"] - s1["yaw_deg"] + 180) % 360 - 180
        R["e_turn_90_odometry_loop"] = dict(commanded_deg=90.0, achieved_yaw_deg=round(dyaw, 3), position_shift_mm=round(math.hypot(s2["x"] - s1["x"], s2["y"] - s1["y"]) * 1000, 1),
                                            tilt_end_deg=round(s2["tilt_deg"], 3), **info)
        log(f"e turn (odometry loop): {R['e_turn_90_odometry_loop']}")
        for kk in range(5):
            step(120)
        s3 = state()
        R["e_stand_after_drive_5s_drift_mm"] = round(math.hypot(s3["x"] - s2["x"], s3["y"] - s2["y"]) * 1000, 2)
        flush()
    R["wall_seconds"] = round(time.monotonic() - T0, 1)
    R["done"] = True
    flush()
    log("DONE")


try:
    main()
except Exception:
    R["errors"].append(traceback.format_exc())
    traceback.print_exc()
    flush()
    print("[smoke] FAILED", flush=True)
finally:
    app.close()
