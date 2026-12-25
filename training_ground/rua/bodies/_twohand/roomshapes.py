"""What stands in the room, for the arm's way finder (around.py): the collision shapes of the live stage and where they are now.

Runs INSIDE the simulator.  RoomShapes(stage, robot_root) walks the stage once (about 6 s, kept for the process) and notes every collider
that is on: its rigid body (the nearest ancestor with a rigid-body schema; none = the room itself), its kind and its box in the body's
frame.  The geometry itself is built when the collider is first near an arm, and kept: a box, cylinder, ball or capsule as such, a
"convexHull" mesh (what the lab's things are made of) as the planes of its hull = the shape PhysX uses, a static "none" mesh as its
triangles.  A "convexDecomposition" mesh (feet, buttons) counts as its hull.  Poses come fresh from PhysX at every call (poses()), as the
pictures' own reader takes them (rua/host2/vision/poses.py).  Nothing is written.  near() and pieces() are plain numpy: a test gives them
rows of its own (RoomShapes.of_rows).  Triangulation: the picture export's helper (rua/host2/vision/export.py)."""
from __future__ import annotations

import time

import numpy as np

JOINTS = ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint", "PhysicsFixedJoint")
KINDS = ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Plane")
HULL, ROD, BALL, PILL, BOX, MESH = 0, 1, 2, 3, 4, 5         # what a piece is (around.py's distance function)
# a vial's outer face written once more as whole shapes that ONLY the finger ends meet (rua/host2/one_wall.py MARK, HOST2_ONE_WALL): solid from side to side, they close the
# mouth.  Taken as part of the room, the way finder saw a full block of glass where the vial is open, called a pipette's tip over it or in it "inside the vial" and led it round the vial (12 of 12 moves on
# an earlier version, 6 vials knocked over; 0 of 10 before the setting).  The vial's own staves, which everything meets, stand at the same face and stay, so no wall gets lost, for the fingers either.
FINGERS_ONLY = "host2:one_wall_shape"


def _basis(m):
    """USD row-vector matrix (4 x 4) -> (R column convention without scale, t, scale 3)."""
    s = np.linalg.norm(m[:3, :3], axis=1)
    s = np.where(s < 1e-12, 1.0, s)
    r = (m[:3, :3] / s[:, None]).T
    if np.linalg.det(r) < 0:                                 # mirrored: the mirror goes into the scale
        s = s * np.array([1.0, 1.0, -1.0])
        r = r * np.array([1.0, 1.0, -1.0])[None, :]
    return r, m[3, :3].copy(), s


def hull_planes(pts):
    """Outward planes (k, 4) [n, d: n . x <= d inside] of the convex hull of points; a flat set gets 1 mm of thickness."""
    from scipy.spatial import ConvexHull

    pts = np.asarray(pts, float)
    try:
        e = ConvexHull(pts).equations
    except Exception:  # noqa: BLE001 - flat or a line: its box
        lo, hi = pts.min(0), pts.max(0)
        c, h = 0.5 * (lo + hi), np.maximum(0.5 * (hi - lo), 5e-4)
        return np.concatenate([np.concatenate([np.eye(3), (c + h)[:, None]], 1), np.concatenate([-np.eye(3), (h - c)[:, None]], 1)])
    e = e[np.unique(np.round(e, 4), axis=0, return_index=True)[1]]
    return np.concatenate([e[:, :3], -e[:, 3:4]], 1)


class RoomShapes:
    def __init__(self, stage, robot_root="/World/Robot", skip=()):
        from pxr import Usd, UsdGeom, UsdPhysics

        t0 = time.perf_counter()
        self.stage, self.joints, self.fingers_only = stage, [], 0
        xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        bodies, frames, body_of = [], [], {}
        rows, lo, hi = [], [], []
        skip = tuple(s.rstrip("/") for s in (robot_root, *skip))

        def body_index(prim):
            chain, p = [], prim
            while p and str(p.GetPath()) != "/":
                k = str(p.GetPath())
                if k in body_of:
                    b = body_of[k]
                    break
                chain.append(k)
                if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False:
                    r, t, _s = _basis(np.array(xc.GetLocalToWorldTransform(p), float))
                    b = len(bodies)
                    bodies.append(k)
                    frames.append((r, t))
                    break
                p = p.GetParent()
            else:
                b = -1
            for k in chain:
                body_of[k] = b
            return b

        it = iter(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)))
        for prim in it:
            path = str(prim.GetPath())
            if path in skip:
                it.PruneChildren()
                continue
            kind = prim.GetTypeName()
            if kind in JOINTS:
                self._joint(prim, kind, UsdPhysics)
                continue
            if kind not in KINDS or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False or "PhysxTriggerAPI" in prim.GetAppliedSchemas():
                continue
            if prim.GetAttribute(FINGERS_ONLY).IsValid():
                self.fingers_only += 1
                continue
            b = body_index(prim)
            m = np.array(xc.GetLocalToWorldTransform(prim), float)
            if b >= 0:                                       # the collider in its body's frame (no scale in the frame, the scale in the points)
                rb, tb = frames[b]
                m[:3, :3] = m[:3, :3] @ rb
                m[3, :3] = rb.T @ (m[3, :3] - tb)
            if kind == "Mesh":
                approx = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or "none") if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else "none"
                pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if pts is None or len(pts) == 0:
                    continue
                w = np.asarray(pts, float) @ m[:3, :3] + m[3, :3]
                data = {"mesh": prim, "tri": approx == "none" and b < 0}
            else:
                g = lambda k, d: float(prim.GetAttribute(k).Get() or d)  # noqa: E731
                ax = {"X": 0, "Y": 1, "Z": 2}[(prim.GetAttribute("axis").Get() or "Z") if kind not in ("Cube", "Sphere") else "Z"]
                data = {"axis": ax, "r": g("radius", 1.0) if kind not in ("Cube", "Plane") else 0.0, "h": g("height", 2.0) / 2 if kind in ("Cylinder", "Capsule", "Cone") else 0.0,
                        "a": g("size", 2.0) / 2 if kind == "Cube" else 0.0}
                w = self._corners(kind, data) @ m[:3, :3] + m[3, :3]
            lo.append(w.min(0))
            hi.append(w.max(0))
            rows.append((path, b, kind, data, m))
        self._set(rows, bodies, frames, np.array(lo).reshape(-1, 3), np.array(hi).reshape(-1, 3))
        self.info["fingers_only"] = self.fingers_only          # left out, see above
        self.info["read_s"] = round(time.perf_counter() - t0, 2)

    def _set(self, rows, bodies, frames, lo, hi):
        self.rows, self.bodies, self.nb = rows, bodies, len(bodies)
        self.body = np.array([r[1] for r in rows], int)
        self.centre, self.half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self.R0 = np.array([r for r, _t in frames] + [np.eye(3)]).reshape(-1, 3, 3)         # the last row = the room itself
        self.t0 = np.array([t for _r, t in frames] + [np.zeros(3)]).reshape(-1, 3)
        self.geo, self._px, self._free, self._loose = {}, None, None, None
        self.info = {"colliders": len(rows), "bodies": self.nb, "static": int((self.body < 0).sum())}

    @classmethod
    def of_rows(cls, rows, bodies=(), frames=(), joints=()):
        """From plain rows, no simulator: (name, body index, kind, data, 4 x 4 row-vector matrix in the body's frame); a mesh row's data = {"pts"} or {"pts", "tris"}."""
        o = cls.__new__(cls)
        o.stage, o.joints = None, list(joints)
        lo, hi = [], []
        for path, _b, kind, d, m in rows:
            w = (d["pts"] if kind == "Mesh" else cls._corners(kind, d)) @ m[:3, :3] + m[3, :3]
            lo.append(w.min(0))
            hi.append(w.max(0))
        o._set(list(rows), list(bodies), list(frames), np.array(lo).reshape(-1, 3), np.array(hi).reshape(-1, 3))
        o._px = False
        return o

    def _joint(self, prim, kind, UsdPhysics):
        """One joint of the stage: (kind, body 0, body 1, axis, frame in body 0 (R, p), frame in body 1, lower, upper) [rad / m]."""
        j = UsdPhysics.Joint(prim)
        a, b = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b or j.GetJointEnabledAttr().Get() is False:
            return
        fr = []
        for pos, rot in ((j.GetLocalPos0Attr(), j.GetLocalRot0Attr()), (j.GetLocalPos1Attr(), j.GetLocalRot1Attr())):
            q, v = rot.Get(), pos.Get()
            w, (x, y, z) = (q.GetReal(), q.GetImaginary()) if q is not None else (1.0, (0.0, 0.0, 0.0))
            fr.append((np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]), np.array(v if v is not None else (0, 0, 0), float)))
        lo, hi, ax = -np.inf, np.inf, 0
        if kind != "PhysicsFixedJoint":
            ax = "XYZ".index(prim.GetAttribute("physics:axis").Get() or "X")
            lo, hi = prim.GetAttribute("physics:lowerLimit").Get(), prim.GetAttribute("physics:upperLimit").Get()
            lo, hi = -np.inf if lo is None else float(lo), np.inf if hi is None else float(hi)
            if kind == "PhysicsRevoluteJoint":
                lo, hi = np.radians(lo), np.radians(hi)
        self.joints.append((kind, str(a[0]) if a else "", str(b[0]), ax, fr[0], fr[1], lo, hi))

    def gives(self, i, R, t, p, v, sense=0):
        """Can the rigid body i give way when its point p (world) is pushed along v?  True for a door, drawer, lid or button that its joint
        lets go that way from where it stands now (within 60 deg of v, more than 1 deg / 1 mm of travel left).  sense: only while its joint's value grows (+1) / falls (-1)."""
        if self._free is None:                               # bodies joined rigidly move together: every one of them has the joints of all
            up = {}

            def top(x):
                while up.get(x, x) != x:
                    x = up[x]
                return x
            for kind, a, b, *_r in self.joints:
                if kind == "PhysicsFixedJoint" and a:
                    up[top(b)] = top(a)
            by = {}
            for j in self.joints:
                if j[0] != "PhysicsFixedJoint":
                    by.setdefault(top(j[2]), []).append(j)
            self._ix = {b: k for k, b in enumerate(self.bodies)}
            self._free = [by.get(top(b), []) for b in self.bodies]
        n = float(np.linalg.norm(v))
        if i < 0 or n < 1e-9:
            return False
        for kind, a, b, ax, (R0, p0), (R1, p1), lo, hi in self._free[i]:
            ka, kb = self._ix.get(a, -1), self._ix.get(b)
            if kb is None or (a and a not in self._ix):
                continue
            Ja, oa = R[ka] @ R0, t[ka] + R[ka] @ p0
            Jb, ob = R[kb] @ R1, t[kb] + R[kb] @ p1
            z = Ja[:, ax]
            if kind == "PhysicsPrismaticJoint":
                m, now, eps = z, float((ob - oa) @ z), 0.001
            else:
                m, D = np.cross(z, np.asarray(p) - oa), Ja.T @ Jb
                k1, k2 = (ax + 1) % 3, (ax + 2) % 3
                now, eps = float(np.arctan2(D[k2, k1], D[k1, k1])), 0.017
            c = float(m @ v) / (n * max(1e-9, float(np.linalg.norm(m))))
            if (c > 0.5 and now < hi - eps and sense >= 0) or (c < -0.5 and now > lo + eps and sense <= 0):
                return True
        return False

    def loose(self):
        """Per rigid body: does it stand free and is it small - no joint of it, or of what it is joined to, leads to the room, and every side of all
        of it is under 0.4 m: a bottle with its cap, a vial, a tool.  (The last entry stands for the room itself: False.)"""
        if self._loose is None:
            up = {b: b for b in self.bodies}

            def top(x):
                while up[x] != x:
                    x = up[x]
                return x
            held = set()
            for _k, a, b, *_r in self.joints:
                if b in up and a in up:
                    up[top(b)] = top(a)
                elif b in up or a in up:                     # joined to the room or to a part of it that is no body
                    held.add(b if b in up else a)
            held = {top(x) for x in held}
            size = np.zeros(self.nb)
            for i in range(self.nb):
                k = self.body == i
                if k.any():
                    size[i] = float(((self.centre + self.half)[k].max(0) - (self.centre - self.half)[k].min(0)).max())
            big = {top(b) for i, b in enumerate(self.bodies) if size[i] >= 0.4}
            self._loose = np.array([top(b) not in held and top(b) not in big for b in self.bodies] + [False], bool)
        return self._loose

    @staticmethod
    def _corners(kind, d):
        h = np.full(3, d["a"] if kind == "Cube" else d["r"])
        if kind == "Plane":
            h = np.full(3, 60.0)
            h[d["axis"]] = 0.0
        elif kind in ("Cylinder", "Capsule", "Cone"):
            h[d["axis"]] = d["h"] + (d["r"] if kind == "Capsule" else 0.0)
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * h

    def poses(self):
        """(R [nb + 1, 3, 3], t [nb + 1, 3]) of every rigid body now, PhysX's own pose; the last row is the room itself (identity)."""
        R, t = self.R0.copy(), self.t0.copy()
        if self._px is False or not self.nb:
            return R, t
        if self._px is None:
            import omni.physx

            self._px = omni.physx.get_physx_interface()
        q, have = np.zeros((self.nb, 4)), np.zeros(self.nb, bool)
        for i, p in enumerate(self.bodies):
            r = self._px.get_rigidbody_transformation(p)
            if r and r.get("ret_val"):
                a, c = r["position"], r["rotation"]
                t[i] = a[0], a[1], a[2]
                q[i] = c[0], c[1], c[2], c[3]
                have[i] = True
        x, y, z, w = q[have].T
        R[:self.nb][have] = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                                      2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
        return R, t

    def near(self, R, t, lo, hi):
        """Rows whose box, with the bodies at the poses R, t, meets the world box lo .. hi."""
        c = np.einsum("nij,nj->ni", R[self.body], self.centre) + t[self.body]        # body -1 -> the last row
        h = np.einsum("nij,nj->ni", np.abs(R[self.body]), self.half)
        return np.nonzero(np.all((c + h >= np.asarray(lo)) & (c - h <= np.asarray(hi)), 1))[0]

    def points(self, k):
        """The corner points of row k in its body's frame (a hull of them is the row's shape, a ball's box excepted)."""
        _p, _b, kind, d, m = self.rows[k]
        if kind == "Mesh":
            if "pts" not in d:
                from pxr import UsdGeom

                d["pts"] = np.asarray(UsdGeom.Mesh(d["mesh"]).GetPointsAttr().Get(), float)
            p = d["pts"]
        elif kind in ("Cylinder", "Cone", "Capsule"):
            a = np.linspace(0, 2 * np.pi, 17)[:-1]
            i, L = d["axis"], d["h"] + (d["r"] if kind == "Capsule" else 0.0)
            p = np.zeros((32, 3))
            p[:, (i + 1) % 3], p[:, (i + 2) % 3] = np.tile(np.cos(a), 2) * d["r"], np.tile(np.sin(a), 2) * d["r"]
            p[:, i] = np.repeat([-L, L], 16)
            if kind == "Cone":
                p[16:, [(i + 1) % 3, (i + 2) % 3]] = 0.0
        else:
            p = self._corners(kind, d)
        return p @ m[:3, :3] + m[3, :3]

    def shape(self, k):
        """Row k in its body's frame: (what, planes (n, 4), centre, axis, radius, half length) - see around.py; a MESH: (MESH, points, triangles)."""
        g = self.geo.get(k)
        if g is not None:
            return g
        _p, _b, kind, d, m = self.rows[k]
        no = np.zeros((0, 4))
        r, t, s = _basis(m)
        s = np.abs(s)
        if kind == "Mesh" and d.get("tri", "tris" in d):
            if "tris" not in d:
                from pxr import UsdGeom

                from rua.host2.vision.export import tri_fan

                me = UsdGeom.Mesh(d["mesh"])
                d["tris"] = tri_fan(me.GetFaceVertexCountsAttr().Get() or [], me.GetFaceVertexIndicesAttr().Get() or [])[0]
            g = (MESH, self.points(k), np.asarray(d["tris"], np.int32))
        elif kind == "Cube":
            g = (BOX, np.concatenate([r.T, (d["a"] * s)[:, None]], 1), t, np.zeros(3), 0.0, 0.0)
        elif kind == "Plane":
            n = r[:, d["axis"]]
            g = (HULL, np.array([[*n, float(n @ t)]]), t, n, 0.0, 0.0)
        elif kind == "Sphere":
            g = (BALL, no, t, np.zeros(3), d["r"] * float(s.max()), 0.0)
        elif kind in ("Cylinder", "Capsule"):
            i = d["axis"]
            g = (ROD if kind == "Cylinder" else PILL, no, t, r[:, i], d["r"] * float(np.delete(s, i).max()), d["h"] * float(s[i]))
        else:
            g = (HULL, hull_planes(self.points(k)), t, np.zeros(3), 0.0, 0.0)
        self.geo[k] = g
        return g

    def name(self, k):
        """The prim the contact report would name for row k: its rigid body, else the collider itself."""
        return self.bodies[self.body[k]] if self.body[k] >= 0 else self.rows[k][0]
