"""Small numpy forward kinematics of a URDF tree (no simulator).  Used by reach.py and checks/reach_bench.py.
Every offset, axis and limit is read from the URDF; nothing is stored here.

NOTE - the grasp point in this file is NOT the one the controls use.  GRASP below is (0.060, +-0.010, 0.060) m in the palm
link frame (<side>_hand_C_MC); the session and the manual use spec.GRASP_POINT = (0.063, +-0.010, 0.100) m: 0.003 m farther out of
the palm (+x) and 0.040 m farther along the fingers (+z), the same y.  reach.py / reach_envelope.json / checks/reach_bench.py were
computed with GRASP and have not been recomputed: read their reach numbers as those of a point 0.040 m nearer the wrist."""
import os
import struct
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.path.normpath(os.path.join(HERE, "..", "..", "_vendor", "unitree_ros", "robots", "h2_plus", "H2_Plus.urdf"))


def stl_vertices(path):
    with open(path, "rb") as f:
        f.seek(80)
        n = struct.unpack("<I", f.read(4))[0]
        a = np.frombuffer(f.read(n * 50), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
    return a["v"].reshape(-1, 3).astype(float)


def rot(axis, q):
    """Rotation matrices about `axis` for an array of angles q (any shape) -> q.shape + (3, 3)."""
    q = np.asarray(q, float)
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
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


def _f(s, d="0 0 0"):
    return np.array([float(x) for x in (s or d).split()])


class Model:
    def __init__(self, urdf=URDF):
        self.urdf = urdf
        self.dir = os.path.dirname(urdf)
        root = ET.parse(urdf).getroot()
        self.links = [l.get("name") for l in root.findall("link")]
        self.joint_of = {}        # child link -> joint record
        self.limits, self.effort, self.velocity = {}, {}, {}
        self.movable = []
        for j in root.findall("joint"):
            o = j.find("origin")
            rec = dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                       xyz=_f(o.get("xyz") if o is not None else None), R=rpy(*_f(o.get("rpy") if o is not None else None)))
            if rec["type"] != "fixed":
                rec["axis"] = _f(j.find("axis").get("xyz"))
                l = j.find("limit")
                self.limits[rec["name"]] = (float(l.get("lower")), float(l.get("upper")))
                self.effort[rec["name"]] = float(l.get("effort"))
                self.velocity[rec["name"]] = float(l.get("velocity"))
                self.movable.append(rec["name"])
            self.joint_of[rec["child"]] = rec
        self.root = [l for l in self.links if l not in self.joint_of][0]
        self.mass, self.com, self.col, self.vis = {}, {}, {}, {}
        for l in root.findall("link"):
            i = l.find("inertial")
            self.mass[l.get("name")] = float(i.find("mass").get("value")) if i is not None else 0.0
            self.com[l.get("name")] = _f(i.find("origin").get("xyz") if i is not None and i.find("origin") is not None else None)
            for tag, store in (("collision", self.col), ("visual", self.vis)):
                out = []
                for c in l.findall(tag):
                    o, g = c.find("origin"), c.find("geometry")[0]
                    out.append(dict(xyz=_f(o.get("xyz") if o is not None else None), R=rpy(*_f(o.get("rpy") if o is not None else None)),
                                    kind=g.tag, attrib=dict(g.attrib)))
                store[l.get("name")] = out
        # topological order (parents first)
        self.order = []
        todo = [self.root]
        kids = {}
        for c, rec in self.joint_of.items():
            kids.setdefault(rec["parent"], []).append(c)
        while todo:
            l = todo.pop()
            self.order.append(l)
            todo.extend(kids.get(l, []))

    def chain(self, link):
        out = []
        while link in self.joint_of:
            out.append(link)
            link = self.joint_of[link]["parent"]
        return out[::-1]

    def fk(self, q, links=None, n=None, root_R=None, root_p=None):
        """q: {joint name: angle or array (n)}; missing joints are 0.  Returns {link: (R (n,3,3), p (n,3))} in the root (pelvis) frame,
        or in the world frame if root_R / root_p are given."""
        if n is None:
            n = max([np.size(v) for v in q.values()] + [1])
        need = self.order if links is None else [l for l in self.order if any(l in ([self.root] + self.chain(t)) for t in links)]
        R0 = np.broadcast_to(np.eye(3) if root_R is None else root_R, (n, 3, 3))
        p0 = np.broadcast_to(np.zeros(3) if root_p is None else root_p, (n, 3))
        T = {self.root: (R0, p0)}
        for l in need:
            if l == self.root:
                continue
            j = self.joint_of[l]
            Rp, pp = T[j["parent"]]
            p = pp + Rp @ j["xyz"]
            R = Rp @ j["R"]
            if j["type"] != "fixed":
                R = R @ rot(j["axis"], np.broadcast_to(np.asarray(q.get(j["name"], 0.0), float), (n,)))
            T[l] = (R, p)
        return T

    def com_of(self, T):
        """Whole-body centre of mass (n, 3) from an fk() result holding every link."""
        tot = sum(self.mass.values())
        return sum(self.mass[l] * (T[l][1] + T[l][0] @ self.com[l]) for l in self.links) / tot

    def mesh_vertices(self, link, which="collision"):
        """Vertices (link frame) of the link's collision (or visual) geometry; primitives are sampled on their surface."""
        out = []
        for c in (self.col if which == "collision" else self.vis)[link]:
            if c["kind"] == "mesh":
                fn = c["attrib"]["filename"]
                if fn.lower().endswith(".dae"):
                    fn = fn[:-4] + ".stl"
                v = stl_vertices(os.path.join(self.dir, fn)) * _f(c["attrib"].get("scale"), "1 1 1")
            elif c["kind"] == "sphere":
                r = float(c["attrib"]["radius"])
                u = np.random.default_rng(0).normal(size=(400, 3))
                v = r * u / np.linalg.norm(u, axis=1, keepdims=True)
            elif c["kind"] == "cylinder":
                r, h = float(c["attrib"]["radius"]), float(c["attrib"]["length"])
                a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                v = np.array([[r * np.cos(t), r * np.sin(t), z] for t in a for z in np.linspace(-h / 2, h / 2, 9)])
            elif c["kind"] == "box":
                s = _f(c["attrib"]["size"]) / 2
                v = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
            else:
                continue
            out.append(v @ c["R"].T + c["xyz"])
        return np.concatenate(out) if out else np.zeros((0, 3))


# ---------------------------------------------------------------- body constants and leg IK (feet flat on the floor)
LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_roll", "ankle_pitch"]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
# Grasp point, in the palm link frame (<side>_hand_C_MC: z along the fingers, +x out of the palm face, y towards the thumb on the right
# hand / away from it on the left).  Where the axis of a 70 mm bottle sits when the bottle rests against the palm:
#   x = palm face (collision mesh max x = 0.0253) + 0.035 = 0.060
#   y = the middle finger's line (middle_MCP_FE joint y = +0.010 right hand, -0.010 left hand)
#   z = halfway between the thumb base joint (thumb_CMC_FE z = 0.0214) and the knuckle row (middle_MCP_FE z = 0.0989) = 0.060
# not the session's grasp point (spec.GRASP_POINT = (0.063, +-0.010, 0.100)): see the note at the top of this file
GRASP = {"right": np.array([0.060, 0.010, 0.060]), "left": np.array([0.060, -0.010, 0.060])}


def body_constants(m):
    """Numbers of the straight standing pose (all joints 0), from the URDF + foot / head meshes."""
    T = m.fk({})
    foot = "right_ankle_pitch_link"
    v = m.mesh_vertices(foot) @ T[foot][0][0].T + T[foot][1][0]
    vh = m.mesh_vertices("head_yaw_link") @ T["head_yaw_link"][0][0].T + T["head_yaw_link"][1][0]
    return dict(pelvis_height_standing=float(-v[:, 2].min()), toes_x=float(v[:, 0].max()), heel_x=float(v[:, 0].min()),
                head_top_above_pelvis=float(vh[:, 2].max()), foot_frame={s: T[f"{s}_ankle_pitch_link"][1][0].copy() for s in ("left", "right")},
                shoulder_above_pelvis=float(T["right_shoulder_pitch_link"][1][0][2]))


def _log_so3(R):
    """Rotation vectors (n,3) of rotation matrices (n,3,3) (small-angle safe enough for IK residuals)."""
    w = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1) / 2
    s = np.linalg.norm(w, axis=1)
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    ang = np.arctan2(s, c)
    return w * np.where(s > 1e-9, ang / np.maximum(s, 1e-9), 1.0)[:, None]


def leg_ik(m, side, pelvis_x, pelvis_z, pelvis_pitch=0.0, const=None, iters=60, q0=None):
    """Leg joint angles (n,6) that keep the foot of `side` flat on the floor at its standing place while the pelvis is at
    (pelvis_x, 0, pelvis_z) in the world (x relative to the standing place, z above the floor) pitched by pelvis_pitch.
    Returns q, residual (m / rad, max norm), inside-limits flag.  Damped Gauss-Newton with a numerical Jacobian."""
    const = const or body_constants(m)
    px, pz, th = np.broadcast_arrays(np.atleast_1d(np.asarray(pelvis_x, float)), np.atleast_1d(np.asarray(pelvis_z, float)),
                                     np.atleast_1d(np.asarray(pelvis_pitch, float)))
    n = px.size
    foot = f"{side}_ankle_pitch_link"
    names = [f"{side}_{j}_joint" for j in LEG]
    fw = const["foot_frame"][side] + np.array([0.0, 0.0, const["pelvis_height_standing"]])          # foot frame origin in the world
    Rp = rot([0, 1, 0], th)
    Rt = np.transpose(Rp, (0, 2, 1))                                                                # foot orientation in the pelvis frame
    pt = np.einsum("nij,nj->ni", Rt, fw[None] - np.stack([px, np.zeros(n), pz], 1))                 # foot position in the pelvis frame
    if q0 is None:                                                                                  # planar two-link guess
        L1 = np.linalg.norm(m.joint_of[f"{side}_knee_link"]["xyz"][[0, 2]])
        L2 = np.linalg.norm(m.joint_of[f"{side}_ankle_roll_link"]["xyz"][[0, 2]])
        hip = m.fk({})[f"{side}_hip_yaw_link"][1][0]
        d = np.clip(np.linalg.norm((pt - hip)[:, [0, 2]], axis=1), abs(L1 - L2) + 1e-3, L1 + L2 - 1e-4)
        knee = np.pi - np.arccos(np.clip((L1 * L1 + L2 * L2 - d * d) / (2 * L1 * L2), -1, 1))
        q = np.zeros((n, 6))
        q[:, 3] = knee
        q[:, 0] = -knee * L2 / (L1 + L2) - th
        q[:, 5] = -(knee + q[:, 0] + th)
    else:
        q = np.array(q0, float).reshape(n, 6).copy()

    def res(q):
        R, p = m.fk({nm: q[:, i] for i, nm in enumerate(names)}, links=[foot], n=len(q))[foot]
        k = len(q) // n
        return np.concatenate([p - np.tile(pt, (k, 1)), _log_so3(np.transpose(np.tile(Rt, (k, 1, 1)), (0, 2, 1)) @ R)], 1)

    eps = 1e-6
    for _ in range(iters):
        r = res(q)
        Jq = np.concatenate([q + eps * np.eye(6)[i] for i in range(6)], 0)
        J = ((res(Jq) - np.tile(r, (6, 1))) / eps).reshape(6, n, 6).transpose(1, 2, 0)
        lam = 1e-6 + 1e-2 * np.linalg.norm(r, axis=1)[:, None, None]
        dq = np.linalg.solve(np.transpose(J, (0, 2, 1)) @ J + lam * np.eye(6), -np.einsum("nji,nj->ni", J, r)[..., None])[..., 0]
        q = q + np.clip(dq, -0.3, 0.3)
    r = np.abs(res(q)).max(1)
    lim = np.array([m.limits[nm] for nm in names])
    return q, r, (r < 1e-5) & np.all((q >= lim[:, 0] - 1e-9) & (q <= lim[:, 1] + 1e-9), 1)
