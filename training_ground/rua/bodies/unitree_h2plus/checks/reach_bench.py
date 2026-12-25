"""How far over a lab bench can the Unitree H2 Plus put its right hand's grasp point?

Scene: a solid box as the bench (top 0.857 m above the floor, 0.75 m deep, 1.5 m wide, down to the floor), its front face 1 mm in
front of the robot's toes; both feet flat at their standing place; the pelvis is held (by the simulator in the sim part) and may be
lowered / shifted fore-aft as far as the leg joints allow (leg IK); right arm reaches, left arm swung back out of the way.

  --part search   numpy pose search (FK from the URDF, model/kin.py): for each target height the pose that puts the grasp point farthest
                  beyond the bench front edge without body-bench or body-floor penetration (points on the convex hulls of the URDF
                  collision meshes, about 1.5 cm apart, must stay 5 mm clear of the box; a coarse self-collision guard: forearms / hands / torso / head against the hulls of
                  torso, pelvis, head and thighs).  Also the lowest grasp point 0.25 m in front of the toes with no bench.
  --part sim      every pose found is set in Isaac (pelvis-held, joint position drives, PhysX collisions with the bench ON) and stepped for
                  1 s twice: bench away / bench in place.  If the bench does not push the robot, both runs end in the same joint angles.

Variants
  waist_pitch   pelvis height + fore-aft shift, waist pitch, right arm                    (what the task asked for)
  waist_all     the same with waist yaw and roll
  hip_hinge     the same plus the pelvis pitched forward by the hips (0 .. 1.2 rad)
each without and with the condition "centre of mass above the feet" (a free-standing robot needs it; a held pelvis does not).

Writes reach_bench.json.   Run: python -I reach_bench.py --part search ;  python reach_bench.py --part sim --headless --device cpu
(the search takes about 50 min on 2 cores; it was run as three processes, one per variant, with --variants X --out part_X.json, then
 --part merge --inputs part_a.json,part_b.json,part_c.json)
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--part", default="search", choices=["search", "merge", "sim"])
ap.add_argument("--samples", type=int, default=300_000)
ap.add_argument("--variants", default="waist_pitch,waist_all,hip_hinge", help="search part: which variants this process does")
ap.add_argument("--out", default=None, help="search part: write here instead of reach_bench.json (to run the variants in parallel)")
ap.add_argument("--inputs", default="", help="merge part: comma-separated partial files written with --out")
if "--part" in sys.argv and sys.argv[sys.argv.index("--part") + 1] == "sim":
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(ap)
    args = ap.parse_args()
    app = AppLauncher(args).app
else:
    args = ap.parse_args()
    app = None

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.normpath(os.path.join(HERE, "..", "model"))
sys.path.insert(0, MODEL_DIR)
import kin  # noqa: E402

OUT = os.path.join(HERE, "reach_bench.json")
M = kin.Model()
CONST = kin.body_constants(M)
H0, TOES, HEEL = CONST["pelvis_height_standing"], CONST["toes_x"], CONST["heel_x"]
BENCH = dict(top=0.857, depth=0.75, width=1.5, gap=0.001)
XB = TOES + BENCH["gap"]                         # bench front face, x in the frame of the standing pelvis
SIDE = "right"
ARM = [f"{SIDE}_{j}_joint" for j in kin.ARM]
LEFT_BACK = {"left_shoulder_pitch_joint": 0.5, "left_shoulder_roll_joint": 0.2, "left_elbow_joint": 1.57}
HEIGHTS = [0.90, 0.95, 1.00, 1.20, 1.50, 1.70]          # 0.95 added: bottles on the bench are held at about 0.90-1.00 m
ORDER = [1.20, 1.00, 0.95, 0.90, 1.50, 1.70]            # search order: every height starts from the best poses of the ones before
FLOOR_X = 0.25
Y_HALF = 0.30
TOL = 0.002          # floor and self-collision guard: points may be this far inside
CLEAR = 0.005        # bench: every body point keeps this distance from the bench surfaces (the feet, 1 mm from the front face, excepted)
VARIANTS = {"waist_pitch": (["waist_pitch_joint"], False), "waist_all": (kin.WAIST, False), "hip_hinge": (kin.WAIST, True)}
PITCH_MAX = 1.2


# ------------------------------------------------------------------------------------------------ search (numpy)
def hull_points(link, rng):
    """Points on the convex hull of the link's URDF collision geometry (link frame) + the hull's half-spaces."""
    from scipy.spatial import ConvexHull
    v = M.mesh_vertices(link)
    hull = ConvexHull(v)
    tri = v[hull.simplices]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    hv = v[hull.vertices]
    nv = int(np.clip(area.sum() / 0.02 ** 2, 12, 80))
    if len(hv) > nv:
        hv = hv[rng.choice(len(hv), nv, replace=False)]
    n = int(np.clip(area.sum() / 0.015 ** 2, 12, 220))
    pick = rng.choice(len(tri), n, p=area / area.sum())
    a, b = rng.random(n), rng.random(n)
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    surf = tri[pick, 0] + a[:, None] * (tri[pick, 1] - tri[pick, 0]) + b[:, None] * (tri[pick, 2] - tri[pick, 0])
    # coarse copies for the self-collision guard: a hull of 60 of the vertices (inside the true hull), 24 of the points
    sub = v[hull.vertices][rng.choice(len(hull.vertices), min(60, len(hull.vertices)), replace=False)]
    allp = np.concatenate([hv, surf])
    return allp, ConvexHull(sub).equations, allp[rng.choice(len(allp), 24, replace=False)]


def prepare():
    rng = np.random.default_rng(1)
    pts, eqs, few = {}, {}, {}
    for l in M.links:
        if M.col[l]:
            pts[l], eqs[l], few[l] = hull_points(l, rng)
    fore = lambda s: [l for l in pts if l.startswith(s + "_") and (any(k in l for k in ("elbow", "wrist_yaw", "hand_C_MC")) or l.endswith("_DP"))]  # noqa: E731
    thighs = ["left_hip_yaw_link", "right_hip_yaw_link"]
    pairs = [(fore("right") + fore("left"), ["torso_link", "pelvis", "head_yaw_link"] + thighs), (["torso_link", "head_yaw_link"], thighs)]
    return pts, eqs, pairs, few


def evaluate(P, pts, eqs, pairs, few, with_bench, need_com):
    """P: dict of arrays (n) for dx, h, th and every sampled joint.  Adds the leg IK; returns feasibility flags and details."""
    n = len(P["dx"])
    q = {k: v for k, v in P.items() if k.endswith("_joint")}
    q.update({k: np.full(n, v) for k, v in LEFT_BACK.items()})
    ok = np.ones(n, bool)
    for s in ("left", "right"):
        lq, r, okk = kin.leg_ik(M, s, P["dx"], P["h"], P["th"], const=CONST, iters=40)
        ok &= okk
        q.update({f"{s}_{j}_joint": lq[:, i] for i, j in enumerate(kin.LEG)})
    R = kin.rot([0, 1, 0], P["th"])
    p0 = np.stack([P["dx"], np.zeros(n), P["h"]], 1)
    T = M.fk(q, n=n, root_R=R, root_p=p0)
    pen_bench, pen_floor, pen_self = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    W = {}
    for l, v in pts.items():
        w = np.einsum("nij,kj->nki", T[l][0], v) + T[l][1][:, None, :]
        W[l] = w
        pen_floor |= (w[..., 2] < -TOL).any(1)
        if with_bench and not l.endswith("ankle_pitch_link"):
            inside = (w[..., 0] > XB - CLEAR) & (w[..., 0] < XB + BENCH["depth"] + CLEAR) & (np.abs(w[..., 1]) < BENCH["width"] / 2 + CLEAR) & (w[..., 2] < BENCH["top"] + CLEAR)
            pen_bench |= inside.any(1)
    for movers, hulls in pairs:
        mw = np.concatenate([np.einsum("nij,kj->nki", T[ml][0], few[ml]) + T[ml][1][:, None, :] for ml in movers], 1)
        for hl in hulls:
            Rh, ph = T[hl]
            A, b = eqs[hl][:, :3], eqs[hl][:, 3]
            loc = np.einsum("nji,nkj->nki", Rh, mw - ph[:, None, :])                 # points in the hull link's frame
            pen_self |= ((loc @ A.T + b) < -TOL).all(2).any(1)
    com = M.com_of(T)
    com_ok = (com[:, 0] >= HEEL) & (com[:, 0] <= TOES)
    Rg, pg = T[f"{SIDE}_hand_C_MC"]
    g = pg + Rg @ kin.GRASP[SIDE]
    feas = ok & ~pen_bench & ~pen_floor & ~pen_self & (com_ok | (not need_com))
    return dict(feasible=feas, leg_ok=ok, pen_bench=pen_bench, pen_floor=pen_floor, pen_self=pen_self, com_x=com[:, 0], grasp=g, q=q)


def solve_pelvis(P, mode, target):
    """Fill the dependent pelvis coordinate so that the grasp point meets the target; returns the objective (bigger is better)."""
    n = len(P["th"])
    q = {k: v for k, v in P.items() if k.endswith("_joint")}
    Rg, pg = M.fk(q, links=[f"{SIDE}_hand_C_MC"], n=n)[f"{SIDE}_hand_C_MC"]
    g = (pg + Rg @ kin.GRASP[SIDE])
    gw = np.einsum("nij,nj->ni", kin.rot([0, 1, 0], P["th"]), g)
    if mode == "bench":                       # height fixed -> pelvis height; maximise x beyond the bench front
        P["h"] = target - gw[:, 2]
        obj = gw[:, 0] + P["dx"] - XB
    else:                                     # x fixed (in front of the toes) -> pelvis shift; minimise height
        P["dx"] = TOES + target - gw[:, 0]
        obj = -(gw[:, 2] + P["h"])
    valid = (np.abs(gw[:, 1]) < Y_HALF) & (P["h"] >= 0.30) & (P["h"] <= H0) & (np.abs(P["dx"]) <= 0.5)
    return np.where(valid, obj, -np.inf)


def search(mode, target, variant, need_com, tools, rng, n0, K=8, rounds=14, seeds=None, elites_out=None):
    elites_out = [] if elites_out is None else elites_out
    waist, hinge = VARIANTS[variant]
    names = waist + ARM
    lim = np.array([M.limits[j] for j in names])
    free = "dx" if mode == "bench" else "h"
    flo, fhi = (-0.5, 0.5) if mode == "bench" else (0.30, H0)

    def draw(n):
        P = {j: rng.uniform(lim[i, 0], lim[i, 1], n) for i, j in enumerate(names)}
        P["th"] = rng.uniform(0, PITCH_MAX, n) if hinge else np.zeros(n)
        P[free] = rng.uniform(flo, fhi, n)
        return P

    def take(P, idx):
        return {k: v[idx] for k, v in P.items()}

    best = []                                                  # (objective, {name: value})

    def consider(P, obj, n_top, n_random=0, chunk=250):
        """Check the n_top best-looking candidates and n_random others (the best-looking ones usually go through the bench)."""
        order = np.argsort(-obj)
        order = order[np.isfinite(obj[order])]
        rest = order[n_top:]
        order = np.concatenate([order[:n_top], rng.choice(rest, min(n_random, len(rest)), replace=False) if len(rest) else rest]).astype(int)
        for i in range(0, len(order), chunk):
            idx = order[i:i + chunk]
            Pc = take(P, idx)
            E = evaluate(Pc, *tools, with_bench=(mode == "bench"), need_com=need_com)
            for k in np.where(E["feasible"])[0]:
                best.append((float(obj[idx[k]]), {kk: float(vv[k]) for kk, vv in Pc.items()}))
        best.sort(key=lambda t: -t[0])
        del best[K:]

    P = draw(n0)
    consider(P, solve_pelvis(P, mode, target), n_top=1500, n_random=3500)
    for r in range(rounds):
        if not best and not seeds:
            P = draw(n0)
            consider(P, solve_pelvis(P, mode, target), n_top=0, n_random=5000)
            continue
        per = 250
        pool = [b[1] for b in best] + (list(seeds or []) if r < 3 else [])      # elites of neighbouring targets join the first rounds
        m_ = len(pool) * per
        sg = 0.8 ** r * np.where(rng.random(m_) < 0.5, 1.0, 0.3)                # half of the offspring stay close to their parent
        P = {}
        for i, j in enumerate(names):
            P[j] = np.clip(np.repeat([s_.get(j, 0.0) for s_ in pool], per) + rng.normal(0, 0.2, m_) * sg, lim[i, 0], lim[i, 1])
        P["th"] = np.clip(np.repeat([s_["th"] for s_ in pool], per) + rng.normal(0, 0.1, m_) * sg, 0, PITCH_MAX) if hinge else np.zeros(m_)
        P[free] = np.clip(np.repeat([s_[free] for s_ in pool], per) + rng.normal(0, 0.05, m_) * sg, flo, fhi)
        consider(P, solve_pelvis(P, mode, target), n_top=m_)
    elites_out[:] = [b[1] for b in best]
    if not best:
        return None
    obj, s = best[0]
    P = {k: np.array([v]) for k, v in s.items()}
    E = evaluate(P, *tools, with_bench=(mode == "bench"), need_com=need_com)
    joints = {k: round(float(v[0]), 5) for k, v in E["q"].items()}
    g = E["grasp"][0]
    return dict(pelvis={"shift_x_m": round(s["dx"], 4), "height_m": round(s["h"], 4), "pitch_rad": round(s["th"], 4)}, joints=joints,
                grasp_point={"beyond_bench_front_m": round(float(g[0] - XB), 4), "in_front_of_toes_m": round(float(g[0] - TOES), 4),
                             "y_m": round(float(g[1]), 4), "height_m": round(float(g[2]), 4)},
                com_x_from_heel_m=round(float(E["com_x"][0] - HEEL), 4), foot_length_m=round(TOES - HEEL, 4),
                com_above_feet=bool(HEEL <= E["com_x"][0] <= TOES), feasible_recheck=bool(E["feasible"][0]))


def part_search():
    t0 = time.time()
    tools = prepare()
    rng = np.random.default_rng(0)
    res = {"bench": {**BENCH, "front_face_x_from_standing_pelvis_m": round(XB, 4), "solid_down_to_floor": True},
           "grasp_point": {"frame": f"{SIDE}_hand_C_MC", "xyz_m": kin.GRASP[SIDE].tolist()}, "left_arm": LEFT_BACK,
           "method": __doc__.split("--part sim")[0].split("--part search")[1].strip(), "samples_first_round": args.samples,
           "position_only": "the hand's orientation at the target is free; items on the bench are not modelled",
           "bench_reach": {}, "floor_point": {}}
    for variant in args.variants.split(","):
        held_elites, floor_elites = [], []
        for need_com in (False, True):
            key = variant + ("__com_above_feet" if need_com else "__pelvis_held")
            rows, pool = {}, list(held_elites)
            for z in ORDER:
                el = []
                r = search("bench", z, variant, need_com, tools, rng, args.samples, seeds=pool[-24:], elites_out=el)
                pool += el
                rows[f"{z:.2f}"] = r
                print("[bench]", key, z, None if r is None else (r["grasp_point"]["beyond_bench_front_m"], r["pelvis"], r["com_above_feet"]),
                      round(time.time() - t0), "s", flush=True)
            res["bench_reach"][key] = {f"{z:.2f}": rows[f"{z:.2f}"] for z in HEIGHTS}
            held_elites = pool if not need_com else []
            fl = []
            r = search("floor", FLOOR_X, variant, need_com, tools, rng, args.samples, seeds=floor_elites, elites_out=fl)
            floor_elites = fl if not need_com else []
            res["floor_point"][key] = r
            print("[floor]", key, None if r is None else (r["grasp_point"]["height_m"], r["pelvis"], r["com_above_feet"]), round(time.time() - t0), "s", flush=True)
            json.dump(res, open(args.out or OUT, "w"), indent=1)
    res["search_wall_s"] = round(time.time() - t0, 1)
    finish(res, args.out or OUT)
    print("[bench] SEARCH DONE", res["search_wall_s"], "s", flush=True)


def part_merge():
    parts = [json.load(open(p)) for p in args.inputs.split(",")]
    res = parts[0]
    for p in parts[1:]:
        res["bench_reach"].update(p["bench_reach"])
        res["floor_point"].update(p["floor_point"])
    res["search_wall_s"] = [p["search_wall_s"] for p in parts]
    # the search is stochastic: a pose found for a narrower case is also valid for every wider case, so each case takes the best of them
    names = list(VARIANTS)

    def better(a, b, sect):
        if a is None or b is None:
            return b is not None
        if sect == "bench_reach":
            return b["grasp_point"]["beyond_bench_front_m"] > a["grasp_point"]["beyond_bench_front_m"]
        return b["grasp_point"]["height_m"] < a["grasp_point"]["height_m"]
    for sect in ("bench_reach", "floor_point"):
        for tag in ("__com_above_feet", "__pelvis_held"):
            for i, v in enumerate(names):
                if v + tag not in res[sect]:
                    continue
                donors = [n + tag for n in names[:i]] + ([n + "__com_above_feet" for n in names[:i + 1]] if tag == "__pelvis_held" else [])
                for d in donors:
                    if d not in res[sect]:
                        continue
                    if sect == "floor_point":
                        if better(res[sect][v + tag], res[sect][d], sect):
                            res[sect][v + tag] = dict(res[sect][d], pose_taken_from=d)
                    else:
                        for z in res[sect][v + tag]:
                            if better(res[sect][v + tag][z], res[sect][d][z], sect):
                                res[sect][v + tag][z] = dict(res[sect][d][z], pose_taken_from=d)
    finish(res, OUT)
    print("[bench] MERGED", list(res["bench_reach"]), flush=True)


def finish(res, path):
    # the question: 0.45 m and 0.62 m behind the bench front edge at bench height
    ans = {}
    for key, rows in res["bench_reach"].items():
        ans[key] = {f"at_{z}_m": (None if rows[z] is None else {"max_beyond_front_m": rows[z]["grasp_point"]["beyond_bench_front_m"],
                                                               "reaches_0.45": rows[z]["grasp_point"]["beyond_bench_front_m"] >= 0.45,
                                                               "reaches_0.62": rows[z]["grasp_point"]["beyond_bench_front_m"] >= 0.62,
                                                               "reaches_0.71": rows[z]["grasp_point"]["beyond_bench_front_m"] >= 0.71})
                    for z in ("0.90", "0.95", "1.00")}
    res["answer_items_at_bench_height"] = ans
    res["floor_point_note"] = f"lowest grasp-point height {FLOOR_X} m in front of the toes, no bench; hand and body may not go below the floor"
    json.dump(res, open(path, "w"), indent=1)


# ------------------------------------------------------------------------------------------------ sim (Isaac)
def part_sim():
    import math

    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "sim")))
    import cfg as C
    DT = 0.005
    res = json.load(open(OUT))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    art = Articulation(C.make_cfg("/World/Held", fix_root=True))
    C.finish_fix_root("/World/Held")
    size = (BENCH["depth"], BENCH["width"], BENCH["top"])
    home = (XB + BENCH["depth"] / 2, 0.0, BENCH["top"] / 2)
    away = (home[0] + 10.0, 0.0, home[2])
    bench = RigidObject(RigidObjectCfg(prim_path="/World/Bench", spawn=sim_utils.CuboidCfg(
        size=size, rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True), collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.55))), init_state=RigidObjectCfg.InitialStateCfg(pos=away)))
    sim.reset()
    dev = art.data.joint_pos.torch.device
    ids = torch.arange(1, device=dev)
    names = list(art.joint_names)
    bidx = {n: i for i, n in enumerate(art.body_names)}

    def put_bench(pos):
        bench.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[*pos, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=dev), env_ids=ids)

    def run(sol, with_bench, seconds=1.0):
        put_bench(home if with_bench else away)
        q = torch.tensor([[sol["joints"].get(n, 0.0) for n in names]], dtype=torch.float32, device=dev)
        th = sol["pelvis"]["pitch_rad"]
        pose = torch.tensor([[sol["pelvis"]["shift_x_m"], 0.0, sol["pelvis"]["height_m"], 0.0, math.sin(th / 2), 0.0, math.cos(th / 2)]],
                            dtype=torch.float32, device=dev)
        art.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
        art.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev), env_ids=ids)
        art.write_joint_position_to_sim_index(position=q)
        art.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        art.set_joint_position_target_index(target=q)
        vmax = 0.0
        for i in range(int(seconds / DT)):
            art.write_data_to_sim()
            bench.write_data_to_sim()
            sim.step(render=False)
            art.update(DT)
            bench.update(DT)
            if i >= int(seconds / DT) - 40:
                vmax = max(vmax, float(art.data.joint_vel.torch[0].abs().max()))
        qa = art.data.joint_pos.torch[0].cpu().numpy().astype(float)
        p = art.data.body_link_pose_w.torch[0, bidx[f"{SIDE}_hand_C_MC"]].cpu().numpy().astype(float)
        x, y, z, w = p[3:7]
        Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                       [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        g = p[:3] + Rm @ kin.GRASP[SIDE]
        return qa, g, q[0].cpu().numpy().astype(float), vmax

    def check(sol, with_bench_case):
        if sol is None:
            return None
        qB, gB, qc, vB = run(sol, False)
        out = {"grasp_point_no_bench": {"beyond_bench_front_m": round(float(gB[0] - XB), 4), "height_m": round(float(gB[2]), 4)},
               "max_joint_error_no_bench_rad": round(float(np.abs(qB - qc).max()), 5)}
        if with_bench_case:
            qA, gA, _, vA = run(sol, True)
            dq = np.abs(qA - qB)
            out.update({"grasp_point_with_bench": {"beyond_bench_front_m": round(float(gA[0] - XB), 4), "height_m": round(float(gA[2]), 4)},
                        "max_joint_change_caused_by_bench_rad": round(float(dq.max()), 5), "joint_most_changed": names[int(dq.argmax())],
                        "grasp_point_moved_by_bench_m": round(float(np.linalg.norm(gA - gB)), 5), "max_joint_speed_end_rad_s": round(vA, 4),
                        "bench_pushes_robot": bool(dq.max() > 0.002 or np.linalg.norm(gA - gB) > 0.002)})
        else:
            out["max_joint_speed_end_rad_s"] = round(vB, 4)
        out["finite"] = bool(np.isfinite(qB).all())
        return out

    # positive control: a pose that certainly penetrates (standing, right arm straight forward-down through the bench top)
    ctrl = {"pelvis": {"shift_x_m": 0.0, "height_m": H0, "pitch_rad": 0.0}, "joints": {"right_shoulder_pitch_joint": -0.5, "right_elbow_joint": 1.57}}
    res["sim_positive_control"] = {"pose": "standing, right arm straight, 0.5 rad forward of straight down: the fingers end about 6 cm below the bench top",
                                   **check(ctrl, True)}
    print("[bench-sim] control", json.dumps(res["sim_positive_control"]), flush=True)
    for key, rows in res["bench_reach"].items():
        for z, sol in rows.items():
            if sol is not None:
                sol["sim"] = check(sol, True)
                print("[bench-sim]", key, z, json.dumps(sol["sim"]), flush=True)
    for key, sol in res["floor_point"].items():
        if sol is not None:
            sol["sim"] = check(sol, False)
            print("[bench-sim] floor", key, json.dumps(sol["sim"]), flush=True)
    res["sim_method"] = ("each pose: pelvis pose + joint angles written, joint targets = the same angles, 1 s of physics at 200 Hz with the bench "
                         "(kinematic box) 10 m away, then again with the bench in place; 'bench_pushes_robot' = any joint differs by > 0.002 rad "
                         "or the grasp point by > 2 mm between the two runs")
    json.dump(res, open(OUT, "w"), indent=1)
    print("[bench-sim] SIM DONE", flush=True)


try:
    {"search": part_search, "merge": part_merge, "sim": part_sim}[args.part]()
except Exception:
    import traceback

    traceback.print_exc()
    print("[bench] FAILED", flush=True)
finally:
    if app is not None:
        app.close()
