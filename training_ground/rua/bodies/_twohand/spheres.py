"""A body's links as spheres, for the arm's way finder (around.py): made once per body from its URDF, kept as a json file beside the URDF.

    python -B -m rua.bodies._twohand.spheres URDF OUT.json            (no simulator; numpy + trimesh)

The simulator gives every collision mesh of a link ONE convex hull (sim build: collision_type "Convex Hull"), so the hull of each
<collision> mesh, or its box / cylinder, is what is covered: spheres inside it that bulge out of its faces by at most `out` and leave no
point of its surface more than `in` outside them (greedy cover).  Numbers per link class below (ours).
File: {"links": {link: [[x, y, z, r], ...]}, "fit": {link: {"n", "out_mm", "in_mm" (measured)}}, "urdf": name}; metres, link frame."""
from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

CLASSES = (                                  # (words in the link's name, bulge out m, left uncovered m, grid pitch m)
    (("thumb", "index", "middle", "ring", "pinky", "finger", "_hand_C", "palm"), 0.0015, 0.0025, 0.004),
    (("wrist", "hand", "elbow", "forearm", "shoulder_yaw", "shoulder_roll", "arm"), 0.002, 0.003, 0.006),
    (("shoulder", "head", "torso"), 0.004, 0.005, 0.010),
    (("",), 0.012, 0.015, 0.016))


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def hull_points(col, here):
    """The points of one <collision> element in the link's frame."""
    import trimesh

    g, o = col.find("geometry")[0], col.find("origin")
    f = lambda e, k, d: np.array([float(v) for v in (e.get(k) if e is not None and e.get(k) else d).split()])
    R, t = rpy(*f(o, "rpy", "0 0 0")), f(o, "xyz", "0 0 0")
    if g.tag == "mesh":
        m = trimesh.load(os.path.join(here, g.get("filename")), force="mesh", process=True)
        p = np.asarray(m.convex_hull.vertices) * f(g, "scale", "1 1 1")
    elif g.tag == "box":
        h = f(g, "size", "0 0 0") / 2
        p = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
    elif g.tag in ("cylinder", "capsule"):
        r, L = float(g.get("radius")), float(g.get("length")) / 2
        a = np.linspace(0, 2 * np.pi, 33)[:-1]
        p = np.array([[r * np.cos(x), r * np.sin(x), s * L] for x in a for s in (-1, 1)])
    else:
        r = float(g.get("radius"))
        k = np.arange(200) + 0.5
        ph, th = np.arccos(1 - k / 100), np.pi * (1 + 5 ** 0.5) * k
        p = r * np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
    return p @ R.T + t


def cover(pts, out, inn, pitch, n_surface=1200):
    """Spheres (n, 4) for the convex hull of pts."""
    import trimesh
    from scipy.spatial import ConvexHull

    h = ConvexHull(pts)
    N, d = h.equations[:, :3], -h.equations[:, 3]
    m = trimesh.Trimesh(pts, h.simplices, process=True)
    s = np.concatenate([np.asarray(trimesh.sample.sample_surface(m, n_surface, seed=0)[0]), pts[h.vertices]])
    lo, hi = pts.min(0), pts.max(0)
    pitch = max(pitch, float((np.prod(np.maximum(hi - lo, pitch)) / 9000.0) ** (1 / 3)))
    ax = [np.linspace(a, b, max(3, int(np.ceil((b - a) / pitch)) + 1)) for a, b in zip(lo, hi)]
    c = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    c = np.concatenate([c, s - 0.001 * (s - s.mean(0)) / np.linalg.norm(s - s.mean(0), axis=1, keepdims=True)])
    dep = np.min(d[None, :] - c @ N.T, 1)
    c, dep = c[dep > 0.0005], dep[dep > 0.0005]
    r = dep + out
    cov = np.linalg.norm(s[None] - c[:, None], axis=2) <= (r + inn)[:, None]
    left, take = np.ones(len(s), bool), []
    while left.any():
        gain = (cov & left[None]).sum(1)
        k = int(gain.argmax())
        if gain[k] == 0:
            break
        take.append(k)
        left &= ~cov[k]
    S = np.concatenate([c[take], r[take, None]], 1)
    gap = (np.linalg.norm(s[None] - S[:, None, :3], axis=2) - S[:, 3:4]).min(0)
    return S, float(gap.max()), float(out)


def quick(pts, out=0.0025, inn=0.004, n_grid=700, n_surface=260):
    """cover() for a thing in the hand, at run time: a coarser grid and fewer surface points (a few ms)."""
    import trimesh
    from scipy.spatial import ConvexHull

    pts = np.asarray(pts, float)
    try:
        h = ConvexHull(pts)
    except Exception:  # noqa: BLE001 - flat or a line: one ball round it, or a row of small ones
        a, b = pts.min(0), pts.max(0)
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.01)))
        return np.array([[*(a + (b - a) * (i + 0.5) / k), 0.005] for i in range(k)])
    N, d = h.equations[:, :3], -h.equations[:, 3]
    m = trimesh.Trimesh(pts, h.simplices, process=False)
    s = np.concatenate([np.asarray(trimesh.sample.sample_surface(m, n_surface, seed=0)[0]), pts[h.vertices]])
    lo, hi = pts.min(0), pts.max(0)
    pitch = max(0.002, float((np.prod(np.maximum(hi - lo, 0.002)) / n_grid) ** (1 / 3)))
    ax = [np.linspace(a, b, max(3, int(np.ceil((b - a) / pitch)) + 1)) for a, b in zip(lo, hi)]
    c = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    dep = np.min(d[None, :] - c @ N.T, 1)
    c, dep = c[dep > 0.0003], dep[dep > 0.0003]
    if not len(c):
        return np.array([[*(0.5 * (lo + hi)), float(np.linalg.norm(hi - lo)) / 2]])
    r = dep + out
    if os.environ.get("HOST2_LINE_TRUE", "0") == "1" and dep.max() < inn:      # thinner than twice the slack, its balls stood up to 18 mm apart: 39 % of an NMR tube lay outside them all, a rack's 2 mm deck went between two
        inn = 0.0
    cov = ((s[None] - c[:, None]) ** 2).sum(2) <= ((r + inn) ** 2)[:, None]
    left, take = np.ones(len(s), bool), []
    while left.any() and len(take) < 60:
        g = (cov & left[None]).sum(1)
        k = int(g.argmax())
        if g[k] == 0:
            break
        take.append(k)
        left &= ~cov[k]
    return np.concatenate([c[take], r[take, None]], 1)


def of_thing(parts) -> np.ndarray:
    """Spheres (n, 4) of a thing made of convex parts (list of point sets in one frame): part by part; a hollow or many-parted thing (a vessel's
    wall in slices) as the hull of all its parts."""
    from scipy.spatial import ConvexHull

    vol = 0.0
    for p in parts:
        try:
            vol += ConvexHull(p).volume
        except Exception:  # noqa: BLE001
            pass
    allp = np.concatenate(parts)
    try:
        whole = ConvexHull(allp).volume
    except Exception:  # noqa: BLE001
        whole = 0.0
    if len(parts) == 1 or len(parts) > 40 or (whole > 0 and vol < 0.45 * whole and len(parts) > 6 and np.ptp(allp, 0).max() < 6 * np.sort(np.ptp(allp, 0))[1]):
        return quick(allp)
    return np.concatenate([quick(p) for p in parts])


def build(urdf) -> dict:
    here, links, fit = os.path.dirname(os.path.abspath(urdf)), {}, {}
    for l in ET.parse(urdf).getroot().findall("link"):
        n, S = l.get("name"), []
        for cls in CLASSES:
            if any(w in n for w in cls[0]):
                break
        for col in l.findall("collision"):
            s, gap, out = cover(hull_points(col, here), *cls[1:])
            S.append(s)
            fit[n] = {"n": len(s) + fit.get(n, {}).get("n", 0), "out_mm": round(out * 1e3, 1), "in_mm": round(max(gap * 1e3, fit.get(n, {}).get("in_mm", 0.0)), 2)}
        if S:
            links[n] = [[round(float(v), 5) for v in r] for r in np.concatenate(S)]
    return {"urdf": os.path.basename(urdf), "links": links, "fit": fit}


if __name__ == "__main__":
    d = build(sys.argv[1])
    with open(sys.argv[2], "w") as f:
        json.dump(d, f)
    print({k: (v["n"], v["in_mm"]) for k, v in d["fit"].items()})
    print("spheres", sum(v["n"] for v in d["fit"].values()))
