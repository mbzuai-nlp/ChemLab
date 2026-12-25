"""Pictures of the simulated robot WITHOUT the simulator's renderer.

Why: this box's cards (H200, no RT cores) cannot run Isaac's RTX renderer reliably (project note: crashes with VK_ERROR_DEVICE_LOST and
cards left in "requires reset"), so no camera render or viewport capture was made.  What this draws instead: Unitree's visual meshes
(the STL files the URDF names), each placed at the world pose its body had IN THE SIMULATION (checks/poses_<name>.json, written by
smoke.py / reach_bench.py), as shaded points with a depth buffer, orthographic.  It shows that links sit where they should and what a
pose looks like; it says nothing about materials, lighting or what a robot camera would see.

Run: python -I render_soft.py            (plain numpy + Pillow, no simulator)   -> checks/render_*.png
"""
import json
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model")
PX = 0.002                     # metres per pixel
BENCH = dict(x0=0.2777, depth=0.75, width=1.5, top=0.857)


def stl(path):
    with open(path, "rb") as f:
        f.seek(80)
        n = struct.unpack("<I", f.read(4))[0]
        a = np.frombuffer(f.read(n * 50), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
    return a["v"].astype(np.float64)


def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def sample(tri, rng):
    """Points on triangles, dense enough for PX, with the triangles' normals."""
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    nrm = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    k = np.maximum(1, np.ceil(area / (PX * PX) * 1.6)).astype(int)
    idx = np.repeat(np.arange(len(tri)), k)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    p = tri[idx, 0] + u[:, None] * e1[idx] + v[:, None] * e2[idx]
    n = nrm[idx] / np.maximum(1e-12, np.linalg.norm(nrm[idx], axis=1))[:, None]
    return p, n


def colour(link):
    if "Wheel" in link:
        return (0.12, 0.12, 0.13)
    if link.startswith("Caster") or link in ("AGV_link",):
        return (0.30, 0.31, 0.34)
    if link.startswith("LZ_"):
        return (0.72, 0.73, 0.75)
    if "hand" in link:
        return (0.20, 0.20, 0.22)
    if link in ("head_link", "logo_link", "Lidar_Link") or "Camera" in link:
        return (0.15, 0.15, 0.17)
    return (0.86, 0.87, 0.89)


def box(x0, x1, y0, y1, z0, z1):
    c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[c[a], c[b], c[d]] for a, b, d, e in q] + [[c[a], c[d], c[e]] for a, b, d, e in q])


def cloud(poses, bench):
    root = ET.parse(os.path.join(MODEL, "g1_d_with_dex3_1.urdf")).getroot()
    rng = np.random.default_rng(0)
    P, N, Cc = [], [], []
    for l in root.findall("link"):
        m = l.find("visual/geometry/mesh")
        if m is None or l.get("name") not in poses:
            continue
        p, n = sample(stl(os.path.join(MODEL, m.get("filename"))), rng)
        pose = poses[l.get("name")]
        R = quat_R(pose[3:7])
        P.append(p @ R.T + np.array(pose[:3]))
        N.append(n @ R.T)
        Cc.append(np.tile(colour(l.get("name")), (len(p), 1)))
    extra = [(box(-0.9, 1.6, -1.1, 1.1, -0.02, 0.0), (0.62, 0.60, 0.56))]
    if bench:
        extra.append((box(BENCH["x0"], BENCH["x0"] + BENCH["depth"], -BENCH["width"] / 2, BENCH["width"] / 2, 0.0, BENCH["top"]), (0.55, 0.68, 0.80)))
    for tri, col in extra:
        p, n = sample(tri, rng)
        P.append(p)
        N.append(n)
        Cc.append(np.tile(col, (len(p), 1)))
    return np.concatenate(P), np.concatenate(N), np.concatenate(Cc)


def view_matrix(az_deg, el_deg):
    """Rows: image right, image up, towards the viewer.  az = where the camera stands, measured from +x towards +y; el = above the horizon."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    to_cam = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    up = np.cross(to_cam, right)
    return np.stack([right, up, to_cam])


def render(P, N, Cc, az, el, path, caption, xr=(-1.0, 1.4), zr=(-0.05, 2.05)):
    V = view_matrix(az, el)
    q = P @ V.T
    W, H = int((xr[1] - xr[0]) / PX), int((zr[1] - zr[0]) / PX)
    px = ((q[:, 0] - xr[0]) / PX).astype(int)
    py = ((zr[1] - q[:, 1]) / PX).astype(int)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    light = V.T @ np.array([-0.35, 0.55, 0.76])
    lam = np.abs(N @ (light / np.linalg.norm(light)))             # two-sided: STL windings are not reliable
    col = Cc * (0.35 + 0.65 * lam)[:, None]
    order = np.argsort(q[ok, 2])                                   # far first, near last: the nearest point wins the pixel
    img = np.full((H, W, 3), 1.0)
    img[py[ok][order], px[ok][order]] = col[ok][order]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.text((8, 6), caption, fill=(0, 0, 0))
    d.text((8, H - 16), "software drawing of the vendor visual meshes at the simulated body poses - not a camera render", fill=(90, 90, 90))
    im.save(path)
    print("wrote", os.path.basename(path), im.size)


def main():
    jobs = [("rest", False, [("front", 0, 0, (-1.0, 1.0)), ("side", -90, 0, (-1.0, 1.4)), ("34", -40, 20, (-1.1, 1.3))], "rest pose, column down (after 5 s of physics)"),
            ("column_up", False, [("side", -90, 0, (-1.0, 1.4))], "column at full stroke (2 x 0.21 m)"),
            ("waist_pitch_90", False, [("side", -90, 0, (-1.0, 1.4))], "waist pitch 90 deg, column at mid height"),
            ("worst_lean", False, [("side", -90, 0, (-1.0, 1.4))], "column up, waist 90 deg, both arms stretched ahead"),
            ("bench_1.00", True, [("side", -90, 0, (-1.0, 1.4)), ("34", -40, 20, (-1.1, 1.3))], "farthest reach over the bare bench at 1.00 m (bench top 0.857 m)"),
            ("bench_1.50", True, [("side", -90, 0, (-1.0, 1.4))], "farthest reach over the bare bench at 1.50 m"),
            ("floor_0.25", False, [("side", -90, 0, (-1.0, 1.4))], "lowest grasp point 0.25 m in front of the chassis")]
    for name, bench, views, text in jobs:
        f = os.path.join(HERE, f"poses_{name}.json")
        if not os.path.exists(f):
            print("no poses file for", name)
            continue
        P, N, Cc = cloud(json.load(open(f)), bench)
        for vname, az, el, xr in views:
            render(P, N, Cc, az, el, os.path.join(HERE, f"render_{name}_{vname}.png"), f"{name} / {vname}: {text}", xr=xr)


main()
