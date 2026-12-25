"""Static payload at the grasp point that the URDF effort limits of the 7 arm joints allow (gravity only, no motion, no safety margin),
from the URDF masses / centres of mass / joint axes.  Compare with Unitree's published arm payload (about 7 kg rated, 15 kg peak).
Run: python3 -I payload.py   -> payload_static.json"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kin  # noqa: E402

G = 9.81
POSES = {
    "arm_straight_horizontal_forward": {"right_shoulder_pitch_joint": -np.pi / 2, "right_elbow_joint": np.pi / 2},
    "upper_arm_down_forearm_horizontal": {},
    "arm_straight_down": {"right_elbow_joint": np.pi / 2},
}


def main(side="right"):
    m = kin.Model()
    out = {"grasp_point_xyz_in_palm_frame_m": kin.GRASP[side].tolist(), "g": G, "poses": {}}
    arm = [f"{side}_{j}_joint" for j in kin.ARM]
    for name, q in POSES.items():
        T = m.fk(q)
        Rp, pp = T[f"{side}_hand_C_MC"]
        g = pp[0] + Rp[0] @ kin.GRASP[side]
        rows, cap = {}, []
        for jn in arm:
            child = [l for l, r in m.joint_of.items() if r["name"] == jn][0]
            axis = T[child][0][0] @ m.joint_of[child]["axis"]
            pj = T[child][1][0]
            sub = [l for l in m.links if child in m.chain(l)]
            tau_self = sum(np.dot(axis, np.cross(T[l][1][0] + T[l][0][0] @ m.com[l] - pj, [0, 0, -m.mass[l] * G])) for l in sub)
            per_kg = float(np.dot(axis, np.cross(g - pj, [0, 0, -G])))
            lim = m.effort[jn]
            # largest payload with |tau_self + per_kg * P| <= lim
            p_max = float("inf") if abs(per_kg) < 1e-6 else max((lim - tau_self) / per_kg, (-lim - tau_self) / per_kg)
            rows[jn] = {"effort_limit_Nm": lim, "torque_own_weight_Nm": round(float(tau_self), 2), "torque_per_kg_payload_Nm": round(per_kg, 3),
                        "payload_limit_kg": None if not np.isfinite(p_max) else round(p_max, 2)}
            if np.isfinite(p_max):
                cap.append((p_max, jn))
        best = min(cap)
        out["poses"][name] = {"joints": rows, "static_payload_kg": round(best[0], 2), "limited_by": best[1],
                              "distal_mass_kg": round(sum(m.mass[l] for l in m.links if f"{side}_shoulder_pitch_link" in m.chain(l)), 3)}
        print(name, out["poses"][name]["static_payload_kg"], "kg, limited by", best[1])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "payload_static.json"), "w"), indent=1)


main()
