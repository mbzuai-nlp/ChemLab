"""Visual-only repair of one converter error.  Unitree's head_pitch_link.dae is the only mesh file of the robot with a nested node
tree (motor part + two trim parts under their own transformed node).  The URDF importer places the two trim parts about 1.7 m away
from the robot (it mis-composes the nested node transforms).  This module evaluates the DAE node tree itself and returns, for every
visual sub-mesh of a link, the rigid transform that puts the importer's mesh points where the DAE says they are.
Nothing physical is touched: the link has no collision geometry and its mass / inertia come from the URDF."""
import os
import xml.etree.ElementTree as ET

import numpy as np

import kin


def dae_parts(path):
    """[(points (n,3) in metres in the mesh file frame)] for every instanced geometry, node transforms composed, file units applied.
    No up-axis conversion: with it the motor part would not match the vendor STL of the same link (checked in fit())."""
    r = ET.parse(path).getroot()
    N = "{" + r.tag.split("}")[0][1:] + "}"
    unit = float(r.find(".//" + N + "unit").get("meter"))
    G = {g.get("id"): np.array(g.find(".//" + N + "float_array").text.split(), float).reshape(-1, 3) for g in r.iter(N + "geometry")}

    def mat(n):
        m = np.eye(4)
        for c in n:
            t = c.tag.replace(N, "")
            if t == "translate":
                a = np.eye(4)
                a[:3, 3] = [float(x) for x in c.text.split()]
                m = m @ a
            elif t == "rotate":
                v = [float(x) for x in c.text.split()]
                a = np.eye(4)
                a[:3, :3] = kin.rot(v[:3], np.array(np.radians(v[3])))
                m = m @ a
            elif t == "scale":
                m = m @ np.diag([float(x) for x in c.text.split()] + [1.0])
            elif t == "matrix":
                m = m @ np.array(c.text.split(), float).reshape(4, 4)
        return m
    out = []

    def walk(n, P):
        P = P @ mat(n)
        for ig in n.findall(N + "instance_geometry"):
            v = G[ig.get("url")[1:]]
            out.append((v @ P[:3, :3].T + P[:3, 3]) * unit)
        for c in n.findall(N + "node"):
            walk(c, P)
    for n in r.find(".//" + N + "visual_scene").findall(N + "node"):
        walk(n, np.eye(4))
    return out


def n_nodes(path):
    return sum(1 for _ in open(path, encoding="utf-8", errors="ignore").read().split("<node")) - 1


def fit(P, Q, scale):
    """Rotation R and translation t with Q ~ R (scale P) + t (same point order), and the worst residual in metres."""
    A = P * scale
    ca, cq = A.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (Q - cq))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    t = cq - R @ ca
    return R, t, float(np.abs(A @ R.T + t - Q).max())


def quat_wxyz(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    return float(w), float(np.copysign(x, R[2, 1] - R[1, 2])), float(np.copysign(y, R[0, 2] - R[2, 0])), float(np.copysign(z, R[1, 0] - R[0, 1]))


def nested_dae_links(m):
    """{link: dae path} for links whose visual DAE has more than one node."""
    out = {}
    for link, vis in m.vis.items():
        for v in vis:
            fn = v["attrib"].get("filename", "")
            if v["kind"] == "mesh" and fn.lower().endswith(".dae") and n_nodes(os.path.join(m.dir, fn)) > 1:
                out[link] = os.path.join(m.dir, fn)
    return out
