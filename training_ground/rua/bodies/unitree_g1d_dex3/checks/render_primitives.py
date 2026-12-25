"""Pictures of moments of primitives_check.py WITHOUT the simulator's renderer (same method and same limits as render_soft.py: this
box's cards cannot run Isaac's RTX renderer reliably).  Draws Unitree's visual meshes at the body poses the simulation had, plus the
test objects as plain cylinders / boxes at their simulated poses, as shaded points with a depth buffer, orthographic.  It shows where
things were; it says nothing about materials, lighting or what a robot camera would see.

Input: checks/prim_poses_<name>.json written by primitives_check.py (snap()).   Run: python -I render_primitives.py   (numpy + Pillow)
"""
import glob
import json
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "model")
PX = 0.002                     # metres per pixel
COLOURS = {"bottle": (0.85, 0.55, 0.20), "tray": (0.25, 0.55, 0.35), "riser": (0.45, 0.45, 0.45), "button": (0.80, 0.20, 0.20)}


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


def box(x0, x1, y0, y1, z0, z1):
    c = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([[c[a], c[b], c[d]] for a, b, d, e in q] + [[c[a], c[d], c[e]] for a, b, d, e in q])


def cylinder(r, h, n=40):
    a = np.linspace(0, 2 * np.pi, n + 1)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    tri = []
    for i in range(n):
        p0, p1 = ring[i], ring[i + 1]
        lo0, lo1, hi0, hi1 = [*p0, -h / 2], [*p1, -h / 2], [*p0, h / 2], [*p1, h / 2]
        tri += [[lo0, lo1, hi1], [lo0, hi1, hi0], [[0, 0, h / 2], hi0, hi1], [[0, 0, -h / 2], lo1, lo0]]
    return np.array(tri, dtype=float)


def link_colour(link):
    if "Wheel" in link:
        return (0.12, 0.12, 0.13)
    if link.startswith("Caster") or link == "AGV_link":
        return (0.30, 0.31, 0.34)
    if link.startswith("LZ_"):
        return (0.72, 0.73, 0.75)
    if "hand" in link:
        return (0.20, 0.20, 0.22)
    return (0.86, 0.87, 0.89)


def cloud(snap):
    root = ET.parse(os.path.join(MODEL, "g1_d_with_dex3_1.urdf")).getroot()
    rng = np.random.default_rng(0)
    P, N, Cc = [], [], []

    def add(tri, pose, col):
        p, n = sample(tri, rng)
        R = quat_R(pose[3:7])
        P.append(p @ R.T + np.array(pose[:3]))
        N.append(n @ R.T)
        Cc.append(np.tile(col, (len(p), 1)))

    for l in root.findall("link"):
        m = l.find("visual/geometry/mesh")
        if m is not None and l.get("name") in snap["links"]:
            add(stl(os.path.join(MODEL, m.get("filename"))), snap["links"][l.get("name")], link_colour(l.get("name")))
    ident = [0, 0, 0, 0, 0, 0, 1]
    b = snap["bench"]
    add(box(-0.9, 1.6, -1.1, 1.1, -0.02, 0.0), ident, (0.62, 0.60, 0.56))
    add(box(b["x0"], b["x0"] + b["depth"], -b["width"] / 2, b["width"] / 2, 0.0, b["top"]), ident, (0.55, 0.68, 0.80))
    for name, o in snap["objects"].items():
        col = next((c for k, c in COLOURS.items() if k in name), (0.5, 0.5, 0.5))
        if o["kind"] == "cylinder":
            add(cylinder(o["radius"], o["height"]), o["pose"], col)
        elif o["kind"] == "boxes":                              # one rigid body made of several boxes (the crate: a base and four walls)
            for part in o["parts"]:
                (sx, sy, sz), (cx, cy, cz) = part["size"], part["centre"]
                add(box(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2), o["pose"], col)
        else:
            sx, sy, sz = o["size"]
            add(box(-sx / 2, sx / 2, -sy / 2, sy / 2, -sz / 2, sz / 2), o["pose"], col)
    return np.concatenate(P), np.concatenate(N), np.concatenate(Cc)


def view_matrix(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    to_cam = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    return np.stack([right, np.cross(to_cam, right), to_cam])


def render(P, N, Cc, az, el, path, caption, xr, zr):
    V = view_matrix(az, el)
    q = P @ V.T
    W, H = int((xr[1] - xr[0]) / PX), int((zr[1] - zr[0]) / PX)
    px = ((q[:, 0] - xr[0]) / PX).astype(int)
    py = ((zr[1] - q[:, 1]) / PX).astype(int)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    light = V.T @ np.array([-0.35, 0.55, 0.76])
    lam = np.abs(N @ (light / np.linalg.norm(light)))
    col = Cc * (0.35 + 0.65 * lam)[:, None]
    order = np.argsort(q[ok, 2])
    img = np.full((H, W, 3), 1.0)
    img[py[ok][order], px[ok][order]] = col[ok][order]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.text((8, 6), caption, fill=(0, 0, 0))
    d.text((8, H - 16), "software drawing of the vendor visual meshes + test objects at the simulated poses - not a camera render", fill=(90, 90, 90))
    im.save(path)
    print("wrote", os.path.basename(path), im.size)


def main():
    for f in sorted(glob.glob(os.path.join(HERE, "prim_poses_*.json"))):
        snap = json.load(open(f))
        name = os.path.basename(f)[len("prim_poses_"):-len(".json")]
        P, N, Cc = cloud(snap)
        render(P, N, Cc, -50, 25, os.path.join(HERE, f"render_prim_{name}.png"), f"{name}: {snap['caption']}", xr=(-0.9, 1.2), zr=(-0.15, 1.35))


if __name__ == "__main__":
    main()
