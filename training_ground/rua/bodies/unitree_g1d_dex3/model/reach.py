"""Reach envelope of the G1-D + Dex3-1 model, from the URDF alone (no simulator): which (distance in front of the chassis, height
above the floor) cells one hand's grasp point can be put at, for some pose of column, waist and arm inside the joint limits.
Position only; self-collision and collision with the bench are NOT checked (the simulator check does that).
Run: python3 -I reach.py [samples]      prints a table and writes reach_envelope.json
"""
import json
import os
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "g1_d_with_dex3_1.urdf")
GRASP_X = 0.09            # grasp point: on the palm link's x axis, between thumb and fingers (middle_0 joint is at x = 0.0777)
CELL = 0.05


def stl_bounds(path):
    with open(path, "rb") as f:
        f.seek(80)
        n = struct.unpack("<I", f.read(4))[0]
        a = np.frombuffer(f.read(n * 50), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
    v = a["v"].reshape(-1, 3)
    return v.min(0), v.max(0)


def rot(axis, q):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = axis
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


def main(n=3_000_000, side="right"):
    root = ET.parse(URDF).getroot()
    J = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], f"{side}_hand_palm_link"
    while link in J:
        chain.append(J[link])
        link = J[link].find("parent").get("link")
    chain.reverse()
    mesh = {l.get("name"): l.find("visual/geometry/mesh").get("filename") for l in root.findall("link") if l.find("visual/geometry/mesh") is not None}
    lo, hi = stl_bounds(os.path.join(HERE, mesh["AGV_link"]))
    wl = [j for j in root.findall("joint") if j.get("name") == "Left_Wheel_Joint"][0]
    wlo, _ = stl_bounds(os.path.join(HERE, mesh["Left_Wheel_Link"]))
    wheel_z = float(wl.find("origin").get("xyz").split()[2])
    floor = wheel_z + float(min(wlo[0], wlo[2]))          # the drive wheel's lowest point (it turns about its y axis)
    front = float(hi[0])
    rng = np.random.default_rng(0)
    R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    p = np.zeros((n, 3))
    lim = {}
    for j in chain:
        o = j.find("origin")
        xyz = np.array([float(x) for x in (o.get("xyz") or "0 0 0").split()])
        Ro = rpy(*[float(x) for x in (o.get("rpy") or "0 0 0").split()])
        p = p + R @ xyz
        R = R @ Ro
        t = j.get("type")
        if t == "fixed":
            continue
        a, b = float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))
        lim[j.get("name")] = [a, b]
        q = rng.uniform(a, b, n)
        ax = [float(x) for x in j.find("axis").get("xyz").split()]
        if t == "prismatic":
            p = p + (R @ np.array(ax)) * q[:, None]
        else:
            R = R @ rot(ax, q)
    g = p + R[:, :, 0] * GRASP_X
    x, y, z = g[:, 0] - front, g[:, 1], g[:, 2] - floor
    ok = np.abs(y) < 0.30                                 # in front of the body (within the chassis width, 0.3 m each side)
    cells = {}
    ix, iz = np.floor(x[ok] / CELL).astype(int), np.floor(z[ok] / CELL).astype(int)
    for a, b in set(zip(ix.tolist(), iz.tolist())):
        cells.setdefault(b, []).append(a)
    rows = []
    for b in sorted(cells, reverse=True):
        rows.append({"height_m": round(b * CELL, 2), "max_beyond_front_m": round((max(cells[b]) + 1) * CELL, 2)})
    out = {"model": os.path.basename(URDF), "side": side, "samples": n, "grasp_x_on_palm_m": GRASP_X, "floor_below_chassis_origin_m": round(-floor, 4),
           "chassis_front_m": round(front, 4), "chassis_box_m": [round(float(c), 3) for c in (hi - lo)], "joint_limits": lim,
           "top_m": round(float(z.max()), 3), "bottom_m": round(float(z.min()), 3), "rows": rows}
    json.dump(out, open(os.path.join(HERE, "reach_envelope.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("floor_below_chassis_origin_m", "chassis_front_m", "chassis_box_m", "top_m", "bottom_m")}))
    print("height above floor -> farthest grasp point beyond the chassis front edge (m)")
    for r in rows:
        if abs(r["height_m"] * 20 % 2) < 1e-6 or r["height_m"] in (0.85, 0.95):
            print(f"  {r['height_m']:5.2f}   {r['max_beyond_front_m']:5.2f}")


main(*(int(a) for a in sys.argv[1:2]))
