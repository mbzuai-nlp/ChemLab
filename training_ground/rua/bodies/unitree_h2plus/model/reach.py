"""Reach envelope of the Unitree H2 Plus model, from the vendor URDF alone (no simulator): which (distance in front of the toes,
height above the floor) cells one hand's grasp point can be put at for some pose inside the joint limits.
Adapted from rua/bodies/unitree_g1d_dex3/model/reach.py (same idea: numpy FK over sampled joints, STL bounds for the floor).
Position only; self-collision, collision with a bench and balance are NOT checked here (checks/reach_bench.py does the bench).

Modes (all with both feet flat on the floor at their standing place, pelvis upright unless said otherwise)
  standing_arm_only      legs straight (all leg joints 0), waist 0, the 7 arm joints free
  standing_waist_pitch   + waist_pitch_joint free
  standing_waist_all     + waist yaw / roll / pitch free
  lowered_waist_pitch    + pelvis lowered by hips / knees / ankles (leg IK inside the leg limits); the pelvis may also shift fore-aft, but
                         only as far as the centre of mass (URDF masses, arms and waist at 0) stays above the feet (heel .. toes)
  lowered_waist_all      the same with all three waist joints
  lowered_any_shift_waist_all   the same with ANY fore-aft pelvis shift the leg limits allow: only meaningful while the simulator holds
                         the pelvis (a free-standing robot would fall forward)
  hinge_waist_all        (extra) the pelvis also pitched forward by the hips (0 .. 1.2 rad), centre of mass above the feet as above

Run: python3 -I reach.py [samples]      prints a table and writes reach_envelope.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kin  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = 0.05
Y_HALF = 0.30          # the grasp point must be in front of the body: |y| < 0.30 m from the body centre line


def grasp_points(m, side, q, n):
    T = m.fk(q, links=[f"{side}_hand_C_MC"], n=n)
    R, p = T[f"{side}_hand_C_MC"]
    return p + R @ kin.GRASP[side]


def sample_refine(m, side, names, n, score_fn, rng, rounds=4, keep=64, per=400, sigma=0.25):
    """Uniform samples of the joints `names`, then a few rounds of local search around the best samples of every score bucket.
    score_fn(G) -> (bucket id (n), score (n)); returns {bucket: (best score, q)}."""
    lim = np.array([m.limits[j] for j in names])
    best = {}

    def consider(Q):
        G = grasp_points(m, side, {j: Q[:, i] for i, j in enumerate(names)}, len(Q))
        b, s = score_fn(G)
        order = np.lexsort((-s, b))
        b, s, Q = b[order], s[order], Q[order]
        first = np.r_[True, b[1:] != b[:-1]]
        for bi, si, qi in zip(b[first], s[first], Q[first]):
            if np.isfinite(si) and (bi not in best or si > best[bi][0]):
                best[int(bi)] = (float(si), qi.copy())

    consider(rng.uniform(lim[:, 0], lim[:, 1], (n, len(names))))
    for r in range(rounds):
        sg = sigma / (2 ** r)
        seeds = np.array([v[1] for v in best.values()])
        Q = np.clip(np.repeat(seeds, per, 0) + rng.normal(0, sg, (len(seeds) * per, len(names))), lim[:, 0], lim[:, 1])
        consider(Q)
    return best


def envelope(m, side, names, n, c, rng):
    """Standing rows: for every 5 cm height cell the farthest grasp point in front of the toes (pelvis upright at standing height)."""
    def score(G):
        z = G[:, 2] + c["pelvis_height_standing"]
        x = G[:, 0] - c["toes_x"]
        return np.floor(z / CELL).astype(int), np.where(np.abs(G[:, 1]) < Y_HALF, x, -np.inf)
    best = sample_refine(m, side, names, n, score, rng)
    return {b: v[0] for b, v in best.items()}, best


def rows_of(d):
    return [{"height_m": round(b * CELL, 2), "max_beyond_toes_m": round(d[b], 3)} for b in sorted(d, reverse=True)]


def shifted(base_fine, shifts):
    """Union of a fine (1 cm) standing envelope under pelvis shifts [(dz, dx)], re-binned to CELL rows."""
    out = {}
    for dz, dx in shifts:
        for b, x in base_fine.items():
            k = int(np.floor((b * 0.01 + 0.005 + dz) / CELL))
            if x + dx > out.get(k, -np.inf):
                out[k] = x + dx
    return out


def main(n=2_000_000, side="right"):
    m = kin.Model()
    c = kin.body_constants(m)
    rng = np.random.default_rng(0)
    arm = [f"{side}_{j}_joint" for j in kin.ARM]
    H0 = c["pelvis_height_standing"]

    # ---- single numbers
    T0 = m.fk({})
    sh = T0[f"{side}_shoulder_pitch_link"][1][0]

    def arm_len_score(G):
        return np.zeros(len(G), int), np.linalg.norm(G - sh, axis=1)
    arm_len = sample_refine(m, side, arm, 400_000, arm_len_score, rng, rounds=6)[0]

    def top_score(G):
        return np.zeros(len(G), int), G[:, 2]
    top = sample_refine(m, side, arm, 400_000, top_score, rng, rounds=6)[0]
    tips = {}
    for f in kin.FINGERS:
        R, p = T0[f"{side}_{f}_fingertip"]
        Rp, pp = T0[f"{side}_hand_C_MC"]
        tips[f] = (Rp[0].T @ (p[0] - pp[0])).round(4).tolist()

    # ---- hand opening: thumb tip to index / middle tip (fingertip link frame origins)
    def tip(f, q, n):
        R, p = m.fk(q, links=[f"{side}_{f}_fingertip", f"{side}_hand_C_MC"], n=n)[f"{side}_{f}_fingertip"]
        Rp, pp = m.fk({}, links=[f"{side}_hand_C_MC"], n=1)[f"{side}_hand_C_MC"]
        return (p - pp) @ Rp[0]                      # in the palm frame
    aperture = {}
    nn = 400_000
    for f in ("index", "middle"):
        jt = [j for j in m.movable if j.startswith(f"{side}_thumb")]
        jf = [j for j in m.movable if j.startswith(f"{side}_{f}")]
        lim = np.array([m.limits[j] for j in jt + jf])
        Q = rng.uniform(lim[:, 0], lim[:, 1], (nn, len(lim)))
        res = {}
        for rnd in range(5):
            a = tip("thumb", {j: Q[:, i] for i, j in enumerate(jt)}, len(Q))
            b = tip(f, {j: Q[:, len(jt) + i] for i, j in enumerate(jf)}, len(Q))
            d = np.linalg.norm(a - b, axis=1)
            face = float(m.mesh_vertices(f"{side}_hand_C_MC")[:, 0].max())
            opp = (a[:, 0] > face + 0.03) & (b[:, 0] > face + 0.03)          # both tips at least 30 mm in front of the palm face
            for key, mask in (("max_any_pose_m", np.ones(len(Q), bool)), ("max_both_tips_30mm_in_front_of_palm_m", opp)):
                if mask.any():
                    i = np.where(mask)[0][np.argmax(d[mask])]
                    if key not in res or d[i] > res[key][0]:
                        res[key] = (float(d[i]), Q[i].copy())
            seeds = np.array([v[1] for v in res.values()])
            Q = np.clip(np.repeat(seeds, 50_000, 0) + rng.normal(0, 0.2 / 2 ** rnd, (len(seeds) * 50_000, len(lim))), lim[:, 0], lim[:, 1])
        a0, b0 = tip("thumb", {}, 1)[0], tip(f, {}, 1)[0]
        aperture[f] = {"all_joints_zero_m": round(float(np.linalg.norm(a0 - b0)), 4), **{k: round(v[0], 4) for k, v in res.items()}}

    # ---- pelvis lowering: which (height, fore-aft shift, pitch) the legs allow with both feet flat
    hs = np.round(np.arange(0.30, H0 + 1e-9, 0.01), 3)
    dxs = np.round(np.arange(-0.50, 0.501, 0.01), 3)
    Hg, Dg = np.meshgrid(hs, dxs, indexing="ij")
    feas, bal = {}, {}
    for th in [0.0] + [round(t, 2) for t in np.arange(0.1, 1.21, 0.1)]:
        okb = np.ones(Hg.size, bool)
        qd = {}
        for s in ("left", "right"):
            q, r, ok = kin.leg_ik(m, s, Dg.ravel(), Hg.ravel(), th, const=c)
            okb &= ok
            qd.update({f"{s}_{j}_joint": q[:, i] for i, j in enumerate(kin.LEG)})
            if s == side and th == 0.0:
                qg = q.reshape(Hg.shape + (6,))
        feas[th] = okb.reshape(Hg.shape)
        # centre of mass (arms, waist, head, hands at 0) in the world, x relative to the pelvis' standing place
        com = m.com_of(m.fk(qd, n=Hg.size, root_R=kin.rot([0, 1, 0], np.array(th)), root_p=np.stack([Dg.ravel(), 0 * Dg.ravel(), Hg.ravel()], 1)))
        bal[th] = feas[th] & ((com[:, 0] >= c["heel_x"]) & (com[:, 0] <= c["toes_x"])).reshape(Hg.shape)
    f0, b0 = feas[0.0], bal[0.0]
    i_low = int(np.where(f0.any(1))[0][0])
    j_low = np.where(f0[i_low])[0]
    j_mid = int(j_low[len(j_low) // 2])
    squat = {"lowest_pelvis_height_m": float(hs[i_low]), "pelvis_shift_there_m": [float(dxs[j_low[0]]), float(dxs[j_low[-1]])],
             f"{side}_leg_joints_there": dict(zip([f"{side}_{j}_joint" for j in kin.LEG], qg[i_low, j_mid].round(4).tolist())),
             "pelvis_shift_used_m": float(dxs[j_mid]),
             "pelvis_shift_range_by_height": [{"pelvis_height_m": float(hs[i]), "shift_min_m": float(dxs[np.where(f0[i])[0][0]]),
                                               "shift_max_m": float(dxs[np.where(f0[i])[0][-1]]),
                                               "shift_max_com_above_feet_m": float(dxs[np.where(b0[i])[0][-1]]) if b0[i].any() else None}
                                              for i in range(len(hs)) if f0[i].any() and (i - i_low) % 5 == 0],
             "lowest_pelvis_height_com_above_feet_m": float(hs[np.where(b0.any(1))[0][0]]),
             "note": "pelvis upright; grid 1 cm; kinematic only (feet flat, joint limits); thigh-calf contact is not checked; "
                     "'com above feet' = whole-body centre of mass (arms, waist at 0) between heel and toes"}
    # straight down (no fore-aft shift)
    col0 = int(np.argmin(np.abs(dxs)))
    squat["lowest_pelvis_height_no_shift_m"] = float(hs[np.where(f0[:, col0])[0][0]])

    # ---- envelopes
    modes = {}
    A, _ = envelope(m, side, arm, n, c, rng)
    modes["standing_arm_only"] = rows_of(A)
    B, _ = envelope(m, side, ["waist_pitch_joint"] + arm, n, c, rng)
    modes["standing_waist_pitch"] = rows_of(B)
    C, _ = envelope(m, side, kin.WAIST + arm, n, c, rng)
    modes["standing_waist_all"] = rows_of(C)

    def fine(names):                                 # 1 cm rows of the standing envelope, for shifting
        def score(G):
            return np.floor((G[:, 2] + H0) / 0.01).astype(int), np.where(np.abs(G[:, 1]) < Y_HALF, G[:, 0] - c["toes_x"], -np.inf)
        return {b: v[0] for b, v in sample_refine(m, side, names, n, score, rng, rounds=3, per=200).items()}
    shifts_any = [(float(hs[i]) - H0, float(dxs[np.where(f0[i])[0][-1]])) for i in range(len(hs)) if f0[i].any()]
    shifts0 = [(float(hs[i]) - H0, float(dxs[np.where(b0[i])[0][-1]])) for i in range(len(hs)) if b0[i].any()]
    modes["lowered_waist_pitch"] = rows_of(shifted(fine(["waist_pitch_joint"] + arm), shifts0))
    fineC = fine(kin.WAIST + arm)
    modes["lowered_waist_all"] = rows_of(shifted(fineC, shifts0))
    modes["lowered_any_shift_waist_all"] = rows_of(shifted(fineC, shifts_any))

    # hinge: pelvis pitched by th about y; the grasp point set rotates with the pelvis.  Sample pelvis poses x arm/waist samples.
    lim = np.array([m.limits[j] for j in kin.WAIST + arm])
    Q = rng.uniform(lim[:, 0], lim[:, 1], (n, len(lim)))
    G = grasp_points(m, side, {j: Q[:, i] for i, j in enumerate(kin.WAIST + arm)}, n)
    G = G[np.abs(G[:, 1]) < Y_HALF]
    hinge = dict(shifted(fineC, shifts0))
    for th, f in bal.items():
        if th == 0.0:
            continue
        R = kin.rot([0, 1, 0], np.array(th))
        Gr = G @ R.T
        for i in range(0, len(hs), 2):
            if not f[i].any():
                continue
            dx = float(dxs[np.where(f[i])[0][-1]])
            x, z = Gr[:, 0] + dx - c["toes_x"], Gr[:, 2] + hs[i]
            k = np.floor(z / CELL).astype(int)
            order = np.lexsort((-x, k))
            first = np.r_[True, k[order][1:] != k[order][:-1]]
            for kk, xx in zip(k[order][first], x[order][first]):
                if xx > hinge.get(int(kk), -np.inf):
                    hinge[int(kk)] = float(xx)
    modes["hinge_waist_all"] = rows_of(hinge)
    hinge_max = {str(th): bool(f.any()) for th, f in bal.items()}

    out = {
        "model": "H2_Plus.urdf (rua/bodies/_vendor/unitree_ros/robots/h2_plus, see _vendor/SOURCE.txt)", "side": side, "samples": n,
        "grasp_point": {"frame": f"{side}_hand_C_MC", "xyz_m": kin.GRASP[side].tolist(),
                        "definition": "axis of a 70 mm bottle resting against the palm: 35 mm in front of the palm face (collision mesh max x 0.0253), "
                                      "on the middle finger's line, halfway between the thumb base joint and the knuckle row"},
        "standing": {
            "pelvis_height_m": round(H0, 4), "head_top_m": round(H0 + c["head_top_above_pelvis"], 4),
            "shoulder_height_m": round(H0 + c["shoulder_above_pelvis"], 4), "toes_x_from_pelvis_m": round(c["toes_x"], 4),
            "heel_x_from_pelvis_m": round(c["heel_x"], 4), "arm_length_shoulder_to_grasp_point_m": round(arm_len[0], 4),
            "grasp_point_top_height_m": round(top[0] + H0, 4), "fingertips_in_palm_frame_all_zero_m": tips,
            "total_mass_kg": round(sum(m.mass.values()), 4),
        },
        "hand_opening_thumb_tip_to_finger_tip": {**aperture, "note": "distance between fingertip link frame origins (not pad surfaces)"},
        "pelvis_lowering": squat, "pelvis_pitch_feasible_rad": hinge_max,
        "y_filter_m": Y_HALF, "cell_m": CELL, "joint_limits": {j: list(m.limits[j]) for j in kin.WAIST + arm + [f"{side}_{x}_joint" for x in kin.LEG]},
        "modes": modes,
    }
    json.dump(out, open(os.path.join(HERE, "reach_envelope.json"), "w"), indent=1)
    print(json.dumps(out["standing"]))
    print(json.dumps(out["hand_opening_thumb_tip_to_finger_tip"]))
    print(json.dumps({k: v for k, v in squat.items() if k != "pelvis_shift_range_by_height"}))
    print("height above floor -> farthest grasp point in front of the toes (m)")
    names = list(modes)
    print("  h     " + "  ".join(f"{k[:27]:>27s}" for k in names))
    tab = {k: {r["height_m"]: r["max_beyond_toes_m"] for r in v} for k, v in modes.items()}
    for h in sorted({r for t in tab.values() for r in t}, reverse=True):
        if abs(h * 20 % 2) < 1e-6 or h in (0.85, 0.95):
            print(f"  {h:5.2f} " + "  ".join(f"{tab[k].get(h, float('nan')):27.2f}" for k in names))


main(*(int(a) for a in sys.argv[1:2]))
