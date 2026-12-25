"""Kinematics of the G1-D + Dex3-1 from its URDF (model/g1_d_with_dex3_1.urdf): link poses, point Jacobians, centre of mass.
numpy + standard library; no simulator.  session.py uses it for the IK steps (Jacobian at the measured joint angles), for the
reach pre-check of a move (IK_UNREACHABLE) and for the balance pre-check of a posture (WOULD_TIP).

Frame of everything here: the CHASSIS frame = AGV_link's own frame (x forward, y left, z up).  The action frame of the contract is
this frame moved down to the floor: z_action = z_chassis + spec.FLOOR_BELOW_ORIGIN_M while the chassis stands level.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.join(HERE, "model", "g1_d_with_dex3_1.urdf")
TURN_TRUE = os.environ.get("HOST2_TURN_TRUE", "0") == "1"      # step_about
ROOT = "AGV_link"


def rot_axis(axis, q):
    x, y, z = axis
    c, s = math.cos(q), math.sin(q)
    C = 1.0 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s], [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_to_mat(q):
    x, y, z, w = [float(c) for c in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    """(x, y, z, w), w >= 0."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    if q[3] < 0:
        q = [-c for c in q]
    return [float(c) for c in q]


def rotvec(R):
    """Rotation vector (axis * angle, rad) of a rotation matrix."""
    c = max(-1.0, min(1.0, (R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0))
    ang = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        if ang < 1e-6:
            return np.zeros(3)
        d = np.sqrt(np.maximum(0.0, (np.diag(R) + 1.0) / 2.0))        # angle = pi: axis from the diagonal
        k = int(np.argmax(d))
        ax = np.array([R[k, 0] + (1.0 if k == 0 else 0.0), R[k, 1] + (1.0 if k == 1 else 0.0), R[k, 2] + (1.0 if k == 2 else 0.0)])
        return ax / np.linalg.norm(ax) * ang
    return v / n * ang


def step_about(R, axis):
    """The angle (rad) of the small rotation R about the unit vector axis; what a turn sums up step by step.
    (HOST2_TURN_TRUE=1; 0 = rotvec as before): rotvec takes the angle from acos(trace), which is all rounding error for the 0.04 deg one
    physics step of a slow turn makes in the simulator's single precision (it reads 0 for many of them).  A turn of 10 deg at 5 deg/s said "turned
    1.7 deg", one of 40 deg was stopped after 13 as "10 deg behind the commanded turn" with the hand on its path to 0.04 deg."""
    if not TURN_TRUE:
        return float(rotvec(R) @ axis)
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], float)       # axis * sin(angle): keeps its digits at small angles
    n = float(np.linalg.norm(v))
    return 0.0 if n < 1e-12 else float(v @ axis) / n * math.atan2(n, 0.5 * (float(R[0, 0]) + float(R[1, 1]) + float(R[2, 2]) - 1.0))


def rotvec_to_mat(v):
    a = float(np.linalg.norm(v))
    return np.eye(3) if a < 1e-12 else rot_axis(np.asarray(v, float) / a, a)


class Kin:
    def __init__(self, path=URDF):
        root = ET.parse(path).getroot()
        f = lambda s: np.array([float(v) for v in s.split()])
        self.mass, self.com_local = {}, {}
        for l in root.findall("link"):
            i = l.find("inertial")
            self.mass[l.get("name")] = float(i.find("mass").get("value")) if i is not None else 0.0
            self.com_local[l.get("name")] = f(i.find("origin").get("xyz")) if i is not None and i.find("origin") is not None else np.zeros(3)
        self.joints, self.kids, self.parent_joint = {}, {}, {}
        for j in root.findall("joint"):
            o, lim, ax = j.find("origin"), j.find("limit"), j.find("axis")
            a = f(ax.get("xyz")) if ax is not None else np.array([0.0, 0.0, 1.0])
            n = float(np.linalg.norm(a))
            d = dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                     xyz=f(o.get("xyz")) if o is not None and o.get("xyz") else np.zeros(3),
                     R0=rpy(*f(o.get("rpy"))) if o is not None and o.get("rpy") else np.eye(3), axis=a / n if n > 0 else a,
                     lo=float(lim.get("lower")) if lim is not None and lim.get("lower") else 0.0,
                     hi=float(lim.get("upper")) if lim is not None and lim.get("upper") else 0.0,
                     effort=float(lim.get("effort")) if lim is not None and lim.get("effort") else 0.0,
                     velocity=float(lim.get("velocity")) if lim is not None and lim.get("velocity") else 0.0)
            self.joints[d["name"]] = d
            self.kids.setdefault(d["parent"], []).append(d)
            self.parent_joint[d["child"]] = d
        self.order, todo = [], [ROOT]
        while todo:
            l = todo.pop(0)
            self.order.append(l)
            todo += [j["child"] for j in self.kids.get(l, [])]
        self.total_mass = sum(self.mass.values())
        self._anc = {}

    def ancestors(self, link) -> set:
        """Names of the moving joints between the chassis and the link."""
        if link not in self._anc:
            s, l = set(), link
            while l in self.parent_joint:
                j = self.parent_joint[l]
                if j["type"] != "fixed":
                    s.add(j["name"])
                l = j["parent"]
            self._anc[link] = s
        return self._anc[link]

    def fk(self, q: dict, links=None):
        """q: joint name -> value (missing = 0).  Returns (T, F): T[link] = (R, p) in the chassis frame, F[joint] = (type, world axis,
        world origin) of every moving joint.  links: when given, only the chains to those links are computed."""
        need = None
        if links is not None:
            need = {ROOT}
            for l in links:
                while l in self.parent_joint:
                    need.add(l)
                    l = self.parent_joint[l]["parent"]
        T, F = {ROOT: (np.eye(3), np.zeros(3))}, {}
        for l in self.order:
            if l not in T:
                continue
            R, p = T[l]
            for j in self.kids.get(l, []):
                if need is not None and j["child"] not in need:
                    continue
                pc, Rc = p + R @ j["xyz"], R @ j["R0"]
                v = float(q.get(j["name"], 0.0))
                if j["type"] == "prismatic":
                    a = Rc @ j["axis"]
                    F[j["name"]] = ("p", a, pc)
                    pc = pc + a * v
                elif j["type"] in ("revolute", "continuous"):
                    F[j["name"]] = ("r", Rc @ j["axis"], pc)
                    Rc = Rc @ rot_axis(j["axis"], v)
                T[j["child"]] = (Rc, pc)
        return T, F

    def jac(self, F, link, point, joints):
        """6 x len(joints) Jacobian (linear on top, angular below) of a world point fixed to `link`."""
        anc = self.ancestors(link)
        J = np.zeros((6, len(joints)))
        for k, n in enumerate(joints):
            if n not in anc:
                continue
            t, a, o = F[n]
            if t == "p":
                J[:3, k] = a
            else:
                J[:3, k] = np.cross(a, point - o)
                J[3:, k] = a
        return J

    def com(self, T, extra=()):
        """Whole-body centre of mass (chassis frame) and mass; extra = [(mass, world point)] added (a held object)."""
        s, m = np.zeros(3), 0.0
        for l, (R, p) in T.items():
            if self.mass.get(l, 0.0) > 0:
                s += self.mass[l] * (p + R @ self.com_local[l])
                m += self.mass[l]
        for mm, pp in extra:
            s += mm * np.asarray(pp, float)
            m += mm
        return s / m, m
