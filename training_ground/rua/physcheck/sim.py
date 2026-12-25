"""In-host measurements of the model-free physics check (rua/physcheck).  Imported ONLY inside the Isaac host process by
rua/isaac/host_phys.py; every function takes the bound IntegratedExecutor ``inner`` and runs on the main thread (the route wraps it in
RH.Q.submit).  Raw numbers only: the pass / fail thresholds live in rua/physcheck/verdict.py (client side, stdlib).

What is touched: the tests write joint positions / velocities and rigid-body poses / velocities of the scene's own objects through the
IsaacLab asset API (the same write_*_to_sim_index calls the scene code uses) and step the scene through ``inner.hold`` (the executor's own
hold: arm latched, every semantics / bridge / clamp writer runs as in an episode).  Each test puts back what it moved (joint value,
body pose) and the episode is closed afterwards (the next reset rebuilds the scene).  No robot motion, no model.

Sampling: a wrapper on ``env.scene.update`` (called by the env after every physics substep, the hook physics_audit uses) samples the
watched bodies / joints at substep resolution; writers (any write_* call on a watched asset during a test) are counted with their caller.
"""
from __future__ import annotations

import math
import os
import time
import traceback

ROBOT = "robot"
_SKIP_FR = (os.sep + "isaaclab" + os.sep, os.sep + "isaaclab_physx" + os.sep, "physcheck" + os.sep + "sim.py",
            os.sep + "matterix_assets" + os.sep, "physics_audit.py")
_WRITE_NAMES = ("write_root_link_pose_to_sim_index", "write_root_link_velocity_to_sim_index", "write_root_pose_to_sim",
                "write_root_pose_to_sim_index", "write_root_velocity_to_sim_index", "write_root_state_to_sim",
                "write_joint_position_to_sim_index", "write_joint_velocity_to_sim_index", "write_joint_state_to_sim",
                "write_joint_position_to_sim", "write_joint_velocity_to_sim", "set_joint_position_target",
                "set_joint_position_target_index", "set_joint_velocity_target", "set_joint_velocity_target_index")


# ------------------------------------------------------------------------------------------------ small helpers
def _t(v):
    return v.torch if hasattr(v, "torch") else v


def _row(v, k=0):
    x = _t(v)
    return [float(c) for c in x[k]]


def _r(v, n=5):
    return None if v is None else round(float(v), n)


def _tilt_deg(q):
    x, y, z, w = (float(c) for c in q)
    zz = 1.0 - 2.0 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def _qrot(q, v):
    """Rotate v by unit quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def _angle_between(q0, q1):
    d = abs(sum(a * b for a, b in zip(q0, q1)))
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, d))))


_OWN = {"on": False}


class own_writes:
    """Writes made by the harness itself are not counted as scene writers."""

    def __enter__(self):
        _OWN["on"] = True

    def __exit__(self, *exc):
        _OWN["on"] = False


def _caller():
    for fr in reversed(traceback.extract_stack()[:-2]):
        if not any(p in fr.filename for p in _SKIP_FR):
            return f"{os.path.basename(fr.filename)}:{fr.name}"
    return "?"


def env_origin(inner):
    o = _t(inner.env.scene.env_origins)[0]
    return [float(c) for c in o]


def rigid_objects(inner) -> dict:
    sc = inner.env.scene
    return dict(getattr(sc, "rigid_objects", {}) or {})


def articulations(inner) -> dict:
    sc = inner.env.scene
    return {k: v for k, v in (getattr(sc, "articulations", {}) or {}).items() if k != ROBOT}


def body_pose(obj, o0):
    p = _row(obj.data.root_link_pos_w)
    q = _row(obj.data.root_link_quat_w)
    return [p[0] - o0[0], p[1] - o0[1], p[2] - o0[2]], q


def body_vel(obj):
    try:
        v = _row(obj.data.root_link_lin_vel_w)
        w = _row(obj.data.root_link_ang_vel_w)
    except Exception:  # noqa: BLE001
        v = _row(obj.data.root_lin_vel_w)
        w = _row(obj.data.root_ang_vel_w)
    return v, w


def joint_names(art):
    return list(getattr(art, "joint_names", None) or getattr(art.data, "joint_names", []) or [])


def joint_pos(art):
    return _row(art.data.joint_pos)


def _attr_row(data, names):
    for n in names:
        try:
            v = getattr(data, n)
        except Exception:  # noqa: BLE001
            continue
        if v is None:
            continue
        try:
            return _row(v)
        except Exception:  # noqa: BLE001
            continue
    return None


class Writers:
    """Counts every write_* / set_*_target call on the given assets while active (instance-level wrappers, removed on exit)."""

    def __init__(self, assets: dict):
        self.assets = assets
        self.calls = {}
        self._undo = []

    def __enter__(self):
        for name, a in self.assets.items():
            for m in _WRITE_NAMES:
                f = getattr(a, m, None)
                if f is None or not callable(f):
                    continue

                def wrap(*args, _f=f, _n=name, _m=m, **kw):
                    if _OWN["on"]:
                        return _f(*args, **kw)
                    k = (_n, _m, _caller())
                    self.calls[k] = self.calls.get(k, 0) + 1
                    return _f(*args, **kw)

                try:
                    self._undo.append((a, m, a.__dict__.get(m)))
                    a.__dict__[m] = wrap
                except Exception:  # noqa: BLE001 - slotted class: not watched
                    pass
        return self

    def __exit__(self, *exc):
        for a, m, prev in reversed(self._undo):
            if prev is None:
                a.__dict__.pop(m, None)
            else:
                a.__dict__[m] = prev
        self._undo = []

    def rows(self):
        return [{"asset": n, "method": m, "caller": c, "n": k} for (n, m, c), k in sorted(self.calls.items())]


class Substeps:
    """Calls fn() after every physics substep (wrapper on env.scene.update) while active."""

    def __init__(self, inner, fn):
        self.sc, self.fn, self.n = inner.env.scene, fn, 0

    def __enter__(self):
        self.prev = self.sc.__dict__.get("update")
        orig = self.sc.update

        def upd(*a, **kw):
            r = orig(*a, **kw)
            self.n += 1
            try:
                self.fn()
            except Exception:  # noqa: BLE001 - a sample never breaks the stepping
                pass
            return r

        self.sc.__dict__["update"] = upd
        return self

    def __exit__(self, *exc):
        if self.prev is None:
            self.sc.__dict__.pop("update", None)
        else:
            self.sc.__dict__["update"] = self.prev


def hold_steps(inner, n: int):
    """n env steps of the executor's own hold (arm latched, all scene writers on)."""
    for _ in range(max(0, int(n))):
        inner.hold(inner.dt)


def steps_for(inner, seconds: float) -> int:
    return max(1, int(round(float(seconds) / float(inner.dt))))


# ------------------------------------------------------------------------------------------------ USD geometry (visible surfaces)
class Geo:
    """Render-mesh and collider geometry of the stage at build time (USD is not updated by the simulation: static parts only, plus the
    local bounds of the movable bodies, taken relative to their own body prim)."""

    def __init__(self, inner):
        import omni.usd
        from pxr import Usd, UsdGeom

        self.stage = omni.usd.get_context().get_stage()
        self.xc = UsdGeom.XformCache(Usd.TimeCode.Default())
        self.bc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
        self.inner = inner
        self.o0 = env_origin(inner)
        self._meshes = None
        self._tri = {}
        self._grid = None
        self._big = None

    _CACHE: dict = {}
    CELL = 0.25

    @classmethod
    def get(cls, inner, fresh: bool = False):
        """One Geo per built scene (USD is static after the build, so the mesh list, bounds and triangles stay valid).  `fresh`
        drops the cache (inventory, the first call on every scene, asks for it)."""
        import omni.usd

        key = (id(omni.usd.get_context().get_stage()), id(getattr(inner, "scene", None)))
        g = cls._CACHE.get("geo")
        if fresh or g is None or cls._CACHE.get("key") != key:
            g = cls(inner)
            cls._CACHE.clear()
            cls._CACHE.update(key=key, geo=g)
        return g

    def candidates(self, x, y):
        """Meshes whose xy bound may contain (x, y): the grid cell's list plus the very large meshes."""
        import math

        if self._grid is None:
            grid, big = {}, []
            c = self.CELL
            for m in self.meshes():
                bb = m[1]
                i0, i1 = math.floor(bb[0] / c), math.floor(bb[3] / c)
                j0, j1 = math.floor(bb[1] / c), math.floor(bb[4] / c)
                if (i1 - i0 + 1) * (j1 - j0 + 1) > 400:
                    big.append(m)
                    continue
                for i in range(i0, i1 + 1):
                    for j in range(j0, j1 + 1):
                        grid.setdefault((i, j), []).append(m)
            self._grid, self._big = grid, big
        c = self.CELL
        return self._grid.get((math.floor(x / c), math.floor(y / c)), []) + self._big

    def prim_of(self, asset):
        path = getattr(asset.cfg, "prim_path", "") or ""
        path = path.replace("env_.*", "env_0").replace(".*", "0")
        p = self.stage.GetPrimAtPath(path)
        return p if p and p.IsValid() else None

    def meshes(self):
        """[(path, (xmin, ymin, zmin, xmax, ymax, zmax), prim)] of every visible render mesh (robot excluded)."""
        if self._meshes is not None:
            return self._meshes
        from pxr import Usd, UsdGeom

        out = []
        it = iter(Usd.PrimRange(self.stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
        for p in it:
            path = str(p.GetPath())
            if "/" + ROBOT in path.lower() or "/robot" in path.lower():
                it.PruneChildren()
                continue
            img = UsdGeom.Imageable(p)
            if img:
                try:
                    if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                        it.PruneChildren()
                        continue
                    pur = img.ComputePurpose()
                    if pur in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                        it.PruneChildren()
                        continue
                except Exception:  # noqa: BLE001
                    pass
            if not (p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Cube) or p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule)
                    or p.IsA(UsdGeom.Sphere) or p.IsA(UsdGeom.Cone)):
                continue
            try:
                r = self.bc.ComputeWorldBound(p).ComputeAlignedRange()
                if r.IsEmpty():
                    continue
                a, b = r.GetMin(), r.GetMax()
                out.append((path, (a[0], a[1], a[2], b[0], b[1], b[2]), p))
            except Exception:  # noqa: BLE001
                continue
        self._meshes = out
        return out

    def _tris(self, path, prim):
        import numpy as np
        from pxr import UsdGeom

        if path in self._tri:
            return self._tri[path]
        m = UsdGeom.Mesh(prim)
        pts = m.GetPointsAttr().Get()
        cnt = m.GetFaceVertexCountsAttr().Get()
        idx = m.GetFaceVertexIndicesAttr().Get()
        if not pts or not cnt or not idx:
            self._tri[path] = None
            return None
        P = np.asarray(pts, dtype=np.float64)
        M = np.asarray(self.xc.GetLocalToWorldTransform(prim), dtype=np.float64)    # row-vector convention
        W = np.c_[P, np.ones(len(P))] @ M
        W = W[:, :3]
        idx = np.asarray(idx, dtype=np.int64)
        cnt = np.asarray(cnt, dtype=np.int64)
        T = None
        nt = np.clip(cnt - 2, 0, None)              # fan triangulation, vectorised
        if nt.sum() > 0 and cnt.sum() == len(idx):
            starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
            face = np.repeat(np.arange(len(cnt)), nt)
            k = np.arange(int(nt.sum())) - np.repeat(np.cumsum(nt) - nt, nt) + 1
            i0 = starts[face]
            tris = np.stack([idx[i0], idx[i0 + k], idx[i0 + k + 1]], axis=1)
            T = W[tris]
        self._tri[path] = T
        return T

    def visible_top(self, x, y, z_from, exclude=()):
        """Highest render-mesh surface point straight below (x, y, z_from), world frame (env origin added by the caller), or None.
        -> (z, mesh path)."""
        import numpy as np
        from pxr import UsdGeom

        best = (None, None)
        ex = tuple(e for e in exclude if e)
        for path, bb, prim in self.candidates(x, y):
            if ex and any(path.startswith(e) for e in ex):
                continue
            if not (bb[0] - 1e-6 <= x <= bb[3] + 1e-6 and bb[1] - 1e-6 <= y <= bb[4] + 1e-6) or bb[2] > z_from:
                continue
            if best[0] is not None and bb[5] <= best[0]:
                continue
            if not prim.IsA(UsdGeom.Mesh):        # analytic shape: its world bound's top (exact for an axis-aligned box)
                if best[0] is None or bb[5] > best[0]:
                    if bb[5] <= z_from + 1e-9:
                        best = (float(bb[5]), path + " (bound)")
                continue
            T = self._tris(path, prim)
            if T is None:
                continue
            a, b, c = T[:, 0], T[:, 1], T[:, 2]
            d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
            ok = np.abs(d) > 1e-14
            if not ok.any():
                continue
            a, b, c, d = a[ok], b[ok], c[ok], d[ok]
            l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
            l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
            if not inside.any():
                continue
            z = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2])[inside]
            z = z[z <= z_from + 1e-9]
            if z.size and (best[0] is None or float(z.max()) > best[0]):
                best = (float(z.max()), path)
        return best

    def local_bounds(self, asset):
        """Corners of the asset's render bound in its body frame (8 x 3), from the spawn-time USD (body prim = the asset prim)."""
        import numpy as np

        p = self.prim_of(asset)
        if p is None:
            return None
        r = self.bc.ComputeWorldBound(p).ComputeAlignedRange()
        if r.IsEmpty():
            return None
        a, b = r.GetMin(), r.GetMax()
        C = np.array([[x, y, z, 1.0] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
        M = np.asarray(self.xc.GetLocalToWorldTransform(p), dtype=np.float64)
        Mi = np.linalg.inv(M)
        L = (C @ Mi)[:, :3]
        return [[float(v) for v in row] for row in L]


def collider_top(x, y, z_from, exclude=(), dist=1.5):
    """Highest collider hit straight below (x, y, z_from) (PhysX scene query, world frame), excluding paths with the given prefixes.
    -> (z, collider path) or (None, None); ('n/a', reason) when the query is not available."""
    try:
        from omni.physx import get_physx_scene_query_interface

        sq = get_physx_scene_query_interface()
    except Exception as exc:  # noqa: BLE001
        return ("n/a", f"{type(exc).__name__}: {exc}"[:120])
    hits = []

    def cb(h):
        try:
            hits.append((float(h.position[2]), str(h.collision)))
        except Exception:  # noqa: BLE001
            pass
        return True

    try:
        sq.raycast_all((float(x), float(y), float(z_from)), (0.0, 0.0, -1.0), float(dist), cb)
    except Exception as exc:  # noqa: BLE001
        return ("n/a", f"{type(exc).__name__}: {exc}"[:120])
    ex = tuple(e for e in exclude if e)
    hits = [h for h in hits if not (ex and any(h[1].startswith(e) for e in ex)) and "/robot" not in h[1].lower()]
    if not hits:
        return (None, None)
    return max(hits)


def bottom_z(L, p, q):
    """Lowest world z of the 8 local bound corners L at pose (p, q)."""
    return min(p[2] + _qrot(q, c)[2] for c in L)


# ------------------------------------------------------------------------------------------------ inventory
def inventory(inner) -> dict:
    """Bodies, joints, places and timing facts of the loaded scene."""
    env = inner.env
    o0 = env_origin(inner)
    out = {"physics_dt_s": None, "step_dt_s": _r(getattr(inner, "dt", None), 6), "env_origin": o0}
    for k in ("physics_dt",):
        try:
            out["physics_dt_s"] = _r(getattr(env, k), 6)
        except Exception:  # noqa: BLE001
            pass
    if out["physics_dt_s"] is None:
        try:
            out["physics_dt_s"] = _r(env.cfg.sim.dt, 6)
        except Exception:  # noqa: BLE001
            pass
    try:
        out["decimation"] = int(env.cfg.decimation)
    except Exception:  # noqa: BLE001
        out["decimation"] = None
    sc = inner.scene
    cid_of = dict(getattr(sc, "cid_of", {}) or {})
    geo = None
    try:
        geo = Geo.get(inner, fresh=True)
    except Exception as exc:  # noqa: BLE001
        out["geo_error"] = f"{type(exc).__name__}: {exc}"[:200]
    seat = attached_slots(inner)
    bodies = []
    for n, o in sorted(rigid_objects(inner).items()):
        p, q = body_pose(o, o0)
        b = {"name": n, "container": cid_of.get(n), "pos": [_r(c) for c in p], "tilt_deg": _r(_tilt_deg(q), 2), "seat": seat.get(n)}
        try:
            b["mass_kg"] = _r(float(_t(o.data.body_mass)[0].reshape(-1)[0]), 5)
        except Exception:  # noqa: BLE001
            b["mass_kg"] = None
        if geo is not None:
            try:
                L = geo.local_bounds(o)
                if L:
                    zs = [c[2] for c in L]
                    xs = [c[0] for c in L]
                    ys = [c[1] for c in L]
                    b["size_m"] = [_r(max(xs) - min(xs), 4), _r(max(ys) - min(ys), 4), _r(max(zs) - min(zs), 4)]
                    b["bottom_off_m"] = _r(min(zs), 4)
            except Exception:  # noqa: BLE001
                pass
            pr = geo.prim_of(o)
            b["prim"] = str(pr.GetPath()) if pr is not None else None
            try:                                    # USD keeps the spawn-time pose (the simulation does not write it back)
                if pr is not None:
                    M = geo.xc.GetLocalToWorldTransform(pr)
                    t = M.ExtractTranslation()
                    b["spawn_pos"] = [_r(t[0] - o0[0]), _r(t[1] - o0[1]), _r(t[2] - o0[2])]
                    zc = M.TransformDir((0.0, 0.0, 1.0))
                    n = (zc[0] ** 2 + zc[1] ** 2 + zc[2] ** 2) ** 0.5 or 1.0
                    b["spawn_tilt_deg"] = _r(math.degrees(math.acos(max(-1.0, min(1.0, zc[2] / n)))), 2)
            except Exception:  # noqa: BLE001
                pass
        for key, attr in (("com_b", "body_com_pose_b"), ("com_b", "body_com_pos_b"), ("inertia", "body_inertia")):
            if key in b:
                continue
            try:
                v = _t(getattr(o.data, attr))[0].reshape(-1)
                b[key] = [_r(float(x), 6) for x in v[: (3 if key == "com_b" else 9)]]
            except Exception:  # noqa: BLE001
                pass
        bodies.append(b)
    out["bodies"] = bodies
    arts = []
    for n, a in sorted(articulations(inner).items()):
        names = joint_names(a)
        q = joint_pos(a) if names else []
        lim = None
        try:
            L = _t(a.data.joint_pos_limits)[0]
            lim = [[float(L[i][0]), float(L[i][1])] for i in range(len(names))]
        except Exception:  # noqa: BLE001
            pass
        st = _attr_row(a.data, ("joint_stiffness",))
        dp = _attr_row(a.data, ("joint_damping",))
        fr = _attr_row(a.data, ("joint_friction_coeff", "joint_friction", "joint_static_friction"))
        tg = _attr_row(a.data, ("joint_pos_target",))
        jtype = {}
        if geo is not None:
            try:
                from pxr import Usd, UsdPhysics

                root = geo.prim_of(a)
                if root is not None:
                    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                        if p.IsA(UsdPhysics.PrismaticJoint):
                            jtype[p.GetName()] = "prismatic"
                        elif p.IsA(UsdPhysics.RevoluteJoint):
                            jtype[p.GetName()] = "revolute"
            except Exception:  # noqa: BLE001
                pass
        js = []
        for i, j in enumerate(names):
            js.append({"joint": j, "q": _r(q[i]), "lo": _r(lim[i][0]) if lim else None, "hi": _r(lim[i][1]) if lim else None,
                       "stiffness": _r(st[i], 4) if st else None, "damping": _r(dp[i], 4) if dp else None,
                       "friction": _r(fr[i], 5) if fr else None, "target": _r(tg[i]) if tg else None,
                       "type": jtype.get(j)})
        links = []
        try:
            bn = list(getattr(a, "body_names", []) or [])
            bm = _t(a.data.body_mass)[0].reshape(len(bn), -1) if bn else None
            bp = _t(a.data.body_link_pos_w)[0] if bn else None
            bq = _t(a.data.body_link_quat_w)[0] if bn else None
            try:
                bc = _t(a.data.body_com_pos_b)[0]
            except Exception:  # noqa: BLE001
                try:
                    bc = _t(a.data.body_com_pose_b)[0]
                except Exception:  # noqa: BLE001
                    bc = None
            try:
                bi = _t(a.data.body_inertia)[0].reshape(len(bn), -1)
            except Exception:  # noqa: BLE001
                bi = None
            for k, name in enumerate(bn):
                links.append({"body": name, "mass_kg": _r(float(bm[k][0]), 5) if bm is not None else None,
                              "pos": [_r(float(bp[k][c]) - o0[c]) for c in range(3)] if bp is not None else None,
                              "quat_xyzw": [_r(float(x), 5) for x in bq[k]] if bq is not None else None,
                              "com_b": [_r(float(x), 5) for x in bc[k][:3]] if bc is not None else None,
                              "inertia": [_r(float(x), 7) for x in bi[k][:9]] if bi is not None else None})
        except Exception as exc:  # noqa: BLE001
            links = [{"error": f"{type(exc).__name__}: {exc}"[:160]}]
        arts.append({"name": n, "joints": js, "fixed_base": bool(getattr(a, "is_fixed_base", True)), "links": links})
    out["articulations"] = arts
    places = []
    seen = set()
    probe = next(iter(getattr(inner, "handled", []) or []), None)
    if probe is not None:
        try:
            cands = list(inner._candidate_targets(probe))
            _PLACES_MEMO.clear()
            _PLACES_MEMO.update(key=(id(inner.scene), "places"), val=cands)
        except Exception as exc:  # noqa: BLE001
            cands = []
            out["places_error"] = f"{type(exc).__name__}: {exc}"[:200]
        for t in cands:
            try:
                if t is None or t.key in seen:
                    continue
                seen.add(t.key)
                places.append({"key": t.key, "kind": t.kind, "station": t.station, "scene_obj": t.scene_obj, "frame": t.frame,
                               "rest_w": [_r(c) for c in t.rest_w], "world_loc": dict(t.world_loc or {}),
                               "item_rot": t.item_rot_w is not None})
            except Exception:  # noqa: BLE001
                continue
    out["places"] = places
    out["containers"] = sorted(cid_of.values()) if cid_of else []
    try:
        out["instruments"] = sorted(getattr(sc, "instruments", {}) or {})
    except Exception:  # noqa: BLE001
        out["instruments"] = []
    return out


# ------------------------------------------------------------------------------------------------ settle
def _joint_snapshot(inner):
    out = {}
    for n, a in articulations(inner).items():
        names = joint_names(a)
        if names:
            q = joint_pos(a)
            out[n] = {j: q[i] for i, j in enumerate(names)}
    return out


def _ties(inner, objs) -> dict:
    """{body: [articulation, link]} for free bodies held by an enabled fixed joint to an articulation link (the mount's eb_mount_joint_*):
    such a body moves with its link by design."""
    out = {}
    try:
        from pxr import Usd, UsdPhysics

        arts = articulations(inner)
        roots = {str(a.cfg.prim_path).replace("env_.*", "env_0"): n for n, a in arts.items()}
        for n, o in objs.items():
            bp = str(o.cfg.prim_path).replace("env_.*", "env_0")
            prim = o.cfg and None
            import isaaclab.sim as sim_utils

            stage = sim_utils.get_current_stage()
            for p in Usd.PrimRange(stage.GetPrimAtPath(bp)):
                if p.GetTypeName() != "PhysicsFixedJoint":
                    continue
                j = UsdPhysics.Joint(p)
                if j.GetJointEnabledAttr() and j.GetJointEnabledAttr().Get() is False:
                    continue
                for t in [str(x) for x in j.GetBody0Rel().GetTargets()]:
                    r = next((r for r in roots if t.startswith(r + "/")), None)
                    if r:
                        out[n] = [roots[r], t.rsplit("/", 1)[-1]]
    except Exception:  # noqa: BLE001
        pass
    return out


def settle(inner, seconds: float = 5.0, sink_probe: bool = True) -> dict:
    """Hold the start scene `seconds` without touching anything.  Per body: displacement, tilt change, peak displacement during the
    hold, final speeds, writers (scene code that set its pose); per joint: drift and peak drift; per container at rest: bottom vs the
    visible surface and the collider straight below it."""
    o0 = env_origin(inner)
    objs = rigid_objects(inner)
    arts = articulations(inner)
    pre = {n: body_pose(o, o0) for n, o in objs.items()}
    jpre = _joint_snapshot(inner)
    peak = {n: 0.0 for n in objs}
    jpeak = {}

    def sample():
        for n, o in objs.items():
            p, _ = body_pose(o, o0)
            d = math.dist(p, pre[n][0])
            if d > peak[n]:
                peak[n] = d
        for n, a in arts.items():
            names = joint_names(a)
            q = joint_pos(a)
            for i, j in enumerate(names):
                d = abs(q[i] - jpre[n][j])
                if d > jpeak.get((n, j), 0.0):
                    jpeak[(n, j)] = d

    n_steps = steps_for(inner, seconds)
    t0 = time.time()
    assets = dict(objs)
    assets.update(arts)
    with Writers(assets) as W, Substeps(inner, sample) as S:
        hold_steps(inner, n_steps)
    wall = time.time() - t0
    jnow = _joint_snapshot(inner)
    bodies = []
    geo = None
    if sink_probe:
        try:
            geo = Geo.get(inner)
        except Exception:  # noqa: BLE001
            geo = None
    cid_of = dict(getattr(inner.scene, "cid_of", {}) or {})
    tied = _ties(inner, objs)
    wrote = {}
    for r in W.rows():
        wrote.setdefault(r["asset"], []).append(r)
    for n, o in sorted(objs.items()):
        p, q = body_pose(o, o0)
        v, w = body_vel(o)
        row = {"body": n, "container": cid_of.get(n), "pos0": [_r(c, 4) for c in pre[n][0]], "pos": [_r(c, 4) for c in p],
               "disp_mm": _r(1e3 * math.dist(p, pre[n][0]), 2), "peak_disp_mm": _r(1e3 * peak[n], 2),
               "dz_mm": _r(1e3 * (p[2] - pre[n][0][2]), 2), "tilt0_deg": _r(_tilt_deg(pre[n][1]), 2), "tilt_deg": _r(_tilt_deg(q), 2),
               "rot_deg": _r(_angle_between(pre[n][1], q), 2), "v_mm_s": _r(1e3 * math.hypot(*v), 2),
               "w_deg_s": _r(math.degrees(math.hypot(*w)), 2), "writers": wrote.get(n, []), "tied_to": tied.get(n),
               "quat": [_r(c, 6) for c in q]}
        if geo is not None:
            try:
                L = geo.local_bounds(o)
                pr = geo.prim_of(o)
                if L:
                    pw = [p[0] + o0[0], p[1] + o0[1], p[2] + o0[2]]
                    bz = bottom_z(L, pw, q)
                    zc = pw[2] + 0.5 * (max(c[2] for c in L) + min(c[2] for c in L))
                    ex = (str(pr.GetPath()),) if pr is not None else ()
                    vt, vpath = geo.visible_top(pw[0], pw[1], zc, exclude=ex)
                    ct, cpath = collider_top(pw[0], pw[1], zc, exclude=ex)
                    row.update(bottom_z=_r(bz - o0[2], 4), visible_top_z=None if vt is None else _r(vt - o0[2], 4), visible_under=vpath,
                               collider_top_z=(None if ct is None or ct == "n/a" else _r(ct - o0[2], 4)), collider_under=cpath,
                               sink_visible_mm=None if vt is None else _r(1e3 * (vt - bz), 2),
                               sink_collider_mm=None if ct in (None, "n/a") else _r(1e3 * (ct - bz), 2))
            except Exception as exc:  # noqa: BLE001
                row["sink_error"] = f"{type(exc).__name__}: {exc}"[:160]
        bodies.append(row)
    joints = []
    rt = {}
    try:
        from rua.isaac import checks as CK

        rt = CK.joint_state(inner, getattr(inner, "world", None))
    except Exception:  # noqa: BLE001
        rt = {}
    vt = {}
    for n, a in arts.items():                       # 12-15: a joint turning at its drive's velocity target (RV 10 spindle at 120 rpm)
        try:
            names, row = joint_names(a), _row(a.data.joint_vel_target)
            vt[n] = {names[k]: float(row[k]) for k in range(len(names))}
        except Exception:  # noqa: BLE001
            vt[n] = {}
    for n, js in sorted(jnow.items()):
        for j, q in js.items():
            e = (rt.get(n) or {}).get(j) or {}
            joints.append({"vel_target": _r((vt.get(n) or {}).get(j, 0.0), 5),
                           "articulation": n, "joint": j, "q0": _r(jpre[n][j]), "q": _r(q), "drift": _r(q - jpre[n][j]),
                           "peak_drift": _r(jpeak.get((n, j), 0.0)), "runtime": e.get("runtime"), "state": e.get("state"),
                           "writers": [r for r in wrote.get(n, []) if "joint" in r["method"]]})
    return {"seconds": seconds, "env_steps": n_steps, "substeps": S.n, "wall_s": _r(wall, 2), "bodies": bodies, "joints": joints}


# ------------------------------------------------------------------------------------------------ record
def record(inner, full: bool = False) -> dict:
    """Each container: where the text record has it vs where the scene reads it (executor.where), plus the physical state
    (checks.body_state); every part joint vs the value its runtime state asks for."""
    from rua.isaac import checks as CK

    world = getattr(inner, "world", None)
    rows = []
    # checks._nearest_places asks the executor for every candidate target of each misplaced body (an arm-reach evaluation per place:
    # minutes per body in a whole-store scene).  For the read-out only the place keys / rest points matter: reuse ONE list per scene
    # (instance attribute, removed in the finally; the executor's own method is untouched).  The list is NOT the same for every body
    # (rest heights by type, the start place, 'on <carrier>', a needle box's live seat): a body whose reading from the shared list does
    # not agree with the record is read again with its OWN list, and that second reading counts (row key "own_list").  Found 12-15 on
    # pt1214_c08: needle boxes and tubes riding on flasks were failed by the shared list alone.  full: every body with its own list.
    had = "_candidate_targets" in vars(inner)
    real = inner._candidate_targets
    memo = _PLACES_MEMO

    def cached(n, *a, **k):
        key = (id(inner.scene), "places")
        if memo.get("key") != key:
            probe = next(iter(getattr(inner, "handled", []) or []), n)
            memo.clear()
            memo.update(key=key, val=list(real(probe)))
        return memo["val"]

    def own(n):
        mine = {}

        def one(m, *a, **k):
            if m not in mine:
                mine[m] = list(real(m, *a, **k))
            return mine[m]

        inner._candidate_targets = one
        try:
            return CK.body_state(inner, n)
        finally:
            inner._candidate_targets = cached

    inner._candidate_targets = cached
    try:
        return _record(inner, CK, world, rows, own, full)
    finally:
        if had:
            inner._candidate_targets = real
        else:
            del inner._candidate_targets


_PLACES_MEMO: dict = {}


def _same_place(a, b) -> bool:
    return bool(a) and bool(b) and all(str(a.get(k)) == str(v) for k, v in b.items())


def _record(inner, CK, world, rows, own=None, full=False):
    for cid, n in sorted((getattr(inner.scene, "containers", {}) or {}).items()):
        rec = None
        try:
            c = world.containers.get(cid) if world is not None else None
            rec = dict(c.location) if c is not None and getattr(c, "location", None) is not None else None
        except Exception:  # noqa: BLE001
            rec = None
        again = False
        try:
            bs = CK.body_state(inner, n) if not (full and own) else own(n)
            if own and not full and rec and not bs.get("held") and not _same_place(bs.get("loc"), rec):
                first, again = bs.get("text"), True
                bs = dict(own(n), shared=first)
        except Exception as exc:  # noqa: BLE001
            bs = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        rows.append({"container": cid, "body": n, "record": rec, "scene": bs.get("loc"), "scene_text": bs.get("text"),
                     "pos": bs.get("pos"), "tilt_deg": bs.get("tilt_deg"), "lying": bs.get("lying"), "on_floor": bs.get("on_floor"),
                     "near": bs.get("near"), "error": bs.get("error"), "own_list": bool(full or again),
                     "shared_list_text": bs.get("shared")})
    js = {}
    try:
        js = CK.joint_state(inner, world)
    except Exception:  # noqa: BLE001
        js = {}
    off = CK.joints_off_runtime(js)
    return {"containers": rows, "joints_off_runtime": off, "part_joints": js}


# ------------------------------------------------------------------------------------------------ joint hold / nudge
def _jid(art, joint):
    names = joint_names(art)
    return names.index(joint) if joint in names else None


def _write_joint(art, i, q=None, v=0.0):
    import torch

    dev = _t(art.data.joint_pos).device
    with torch.inference_mode(), own_writes():
        ids = torch.arange(1, device=dev)
        if q is not None:
            art.write_joint_position_to_sim_index(position=torch.tensor([[float(q)]], device=dev), joint_ids=[i], env_ids=ids)
        art.write_joint_velocity_to_sim_index(velocity=torch.tensor([[float(v)]], device=dev), joint_ids=[i], env_ids=ids)


def _joint_prims(inner, art) -> dict:
    """{joint name: joint prim} of the articulation in the stage."""
    from pxr import Usd, UsdPhysics

    root = Geo.get(inner).prim_of(art)
    if root is None:
        return {}
    return {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)}


def mimic_rows(inner, art) -> list:
    """[(joint, reference joint, gearing, offset)] of the mimic joints in the stage: q + gearing * q_ref + offset = 0 (the schema's
    equation)."""
    out = []
    for n, p in _joint_prims(inner, art).items():
        for sch in p.GetAppliedSchemas():
            if not sch.startswith("PhysxMimicJointAPI"):
                continue
            ax = sch.split(":")[-1]
            g = p.GetAttribute(f"physxMimicJoint:{ax}:gearing")
            o = p.GetAttribute(f"physxMimicJoint:{ax}:offset")
            r = p.GetRelationship(f"physxMimicJoint:{ax}:referenceJoint")
            ref = [str(t).rsplit("/", 1)[-1] for t in (r.GetTargets() if r else [])]
            if ref and g:
                out.append((n, ref[0], float(g.Get() or 0.0), float((o.Get() if o else 0.0) or 0.0)))
        r = p.GetRelationship("newton:mimicJoint")           # the URDF importer's form: q = coef0 + coef1 * q_ref
        ref = [str(t).rsplit("/", 1)[-1] for t in (r.GetTargets() if r else [])]
        if ref:
            c0, c1 = (p.GetAttribute("newton:mimicCoef0").Get() if p.GetAttribute("newton:mimicCoef0") else 0.0), p.GetAttribute("newton:mimicCoef1").Get()
            if not any(x[0] == n for x in out):
                out.append((n, ref[0], -float(1.0 if c1 is None else c1), -float(c0 or 0.0)))
    return out


def geared(rows: list, joint: str, q: float) -> dict:
    """{joint: q} of every joint geared to `joint` standing at q, through any chain of mimic rows (offsets are in the joint's own unit
    for a prismatic joint and degrees for a revolute one in USD; a non-zero offset is refused by the caller)."""
    out, todo = {joint: float(q)}, [joint]
    while todo:
        j = todo.pop()
        for a, ref, g, _o in rows:
            if a == j and ref not in out and g:
                out[ref] = -out[a] / g
                todo.append(ref)
            elif ref == j and a not in out:
                out[a] = -g * out[ref]
                todo.append(a)
    return out


def _motor_held(art, i) -> bool:
    if i in set(getattr(art, "matterix_motor_hold", None) or ()):
        return True
    names = joint_names(art)
    for sem in list(getattr(art, "semantic_list", None) or []):      # part 'drives': its own table of motor-held joints
        sets = getattr(sem, "_phys1214_sets", None)
        if sets and len(sets) > 1 and names[i] in sets[1]:
            return True
    return False


def _retarget(art, i, q):
    """A motor-held joint (the scene's own list on the articulation) is parked by moving its drive target with it, as the scene's
    write_joint does; any other drive target is left alone, so a spring or a stale target still shows as a fail."""
    import torch

    with torch.inference_mode(), own_writes():
        dev = _t(art.data.joint_pos).device
        art.set_joint_position_target_index(target=torch.tensor([[float(q)]], device=dev), joint_ids=[i], env_ids=torch.arange(1, device=dev))


def _trace_joint(inner, art, i, seconds, every=1):
    """Hold `seconds`; -> (samples [(t, q)], final q, final dq) sampled per substep (every k-th)."""
    tr = []
    t = [0]
    dt_sub = [None]

    def sample():
        t[0] += 1
        if t[0] % every == 0:
            tr.append(joint_pos(art)[i])

    with Substeps(inner, sample):
        hold_steps(inner, steps_for(inner, seconds))
    q = joint_pos(art)[i]
    try:
        dq = _row(art.data.joint_vel)[i]
    except Exception:  # noqa: BLE001
        dq = None
    return tr, q, dq, t[0], dt_sub[0]


def joint_hold(inner, articulation: str, joint: str, frac: float, hold_s: float = 3.0, nudge_v: float | None = None,
               nudge_s: float = 2.0) -> dict:
    """Write the joint to lo + frac * (hi - lo) (velocity 0), release, hold `hold_s`; then give it the initial speed nudge_v (toward
    the middle of its range) and hold `nudge_s`.  Writers on the articulation during both phases are counted.  The joint is put back
    to its start value at the end."""
    art = articulations(inner).get(articulation)
    if art is None:
        return {"error": f"no articulation {articulation}"}
    i = _jid(art, joint)
    if i is None:
        return {"error": f"no joint {joint} in {articulation}"}
    L = _t(art.data.joint_pos_limits)[0]
    lo, hi = float(L[i][0]), float(L[i][1])
    q0 = joint_pos(art)[i]
    rng = hi - lo
    if not math.isfinite(rng) or rng <= 0:
        return {"error": f"joint range {lo}..{hi}"}
    tgt0 = _attr_row(art.data, ("joint_pos_target",))
    q_set = lo + float(frac) * rng
    if rng > 1e6:                    # an endless joint (no limits): a quarter turn stands for its travel
        lo, hi, rng = 0.0, 1.5708, 1.5708
        q_set = lo + float(frac) * rng
    out = {"articulation": articulation, "joint": joint, "lo": _r(lo), "hi": _r(hi), "q_start": _r(q0), "frac": frac, "q_set": _r(q_set),
           "drive_target": _r(tgt0[i]) if tgt0 else None,
           "stiffness": _r((_attr_row(art.data, ("joint_stiffness",)) or [None] * (i + 1))[i], 4),
           "damping": _r((_attr_row(art.data, ("joint_damping",)) or [None] * (i + 1))[i], 4),
           "friction": _r((_attr_row(art.data, ("joint_friction_coeff", "joint_friction")) or [None] * (i + 1))[i], 5)}
    try:
        mim = mimic_rows(inner, art)
    except Exception as exc:  # noqa: BLE001
        mim, out["mimic_error"] = [], f"{type(exc).__name__}: {exc}"[:160]
    grp = {j: q for j, q in geared(mim, joint, q_set).items() if j != joint and _jid(art, j) is not None}
    all0 = joint_pos(art)
    back = {i: q0, **{_jid(art, j): all0[_jid(art, j)] for j in grp}}
    if grp:
        out["geared_with"] = {j: _r(q) for j, q in grp.items()}
        if any(abs(o) > 1e-6 for a, r_, _g, o in mim if {a, r_} <= set(grp) | {joint}):
            return {"error": f"geared joint with an offset: {mim}", "articulation": articulation, "joint": joint}
    motor = [k for k in back if _motor_held(art, k)]
    tg = {k: (tgt0[k] if tgt0 else q) for k, q in back.items()}
    if motor:
        out["motor_held"] = [joint_names(art)[k] for k in motor]

    def place(qmap):
        for k, q in qmap.items():
            _write_joint(art, k, q, 0.0)
            if k in motor:
                _retarget(art, k, q)

    try:
        with Writers({articulation: art}) as W:
            place({i: q_set, **{_jid(art, j): q for j, q in grp.items()}})
            tr, q1, dq1, nsub, _ = _trace_joint(inner, art, i, hold_s)
        out.update(q_after_hold=_r(q1), hold_drift=_r(q1 - q_set), hold_peak=_r(max([abs(x - q_set) for x in tr] or [0.0])),
                   hold_v_end=_r(dq1), hold_substeps=nsub, hold_writers=W.rows(), hold_s=hold_s)
        if nudge_v:
            mid = 0.5 * (lo + hi)
            v = abs(float(nudge_v)) * (1.0 if q1 <= mid else -1.0)
            with Writers({articulation: art}) as W2:
                _write_joint(art, i, None, v)
                tr2, q2, dq2, nsub2, _ = _trace_joint(inner, art, i, nudge_s)
            room = (hi - q1) if v > 0 else (q1 - lo)
            out.update(nudge_v=_r(v), nudge_s=nudge_s, q_after_nudge=_r(q2), nudge_travel=_r(abs(q2 - q1)), nudge_room=_r(room),
                       nudge_v_end=_r(dq2), nudge_free_travel=_r(abs(v) * nudge_s), nudge_writers=W2.rows(),
                       at_stop=bool(min(abs(q2 - lo), abs(q2 - hi)) < 0.02 * rng))
            try:     # moving mass: the joint's child link (body named after the joint's link when the articulation reports it)
                ms = _t(art.data.body_mass)[0].reshape(-1)
                bn = list(getattr(art, "body_names", []) or [])
                child = None
                for k, b in enumerate(bn):
                    if b and (b in joint or joint.replace("_joint", "") == b):
                        child = k
                if child is not None:
                    out["link_mass_kg"] = _r(float(ms[child]), 4)
                    out["impulse_Ns_or_Nms"] = _r(float(ms[child]) * abs(v), 5)
            except Exception:  # noqa: BLE001
                pass
    finally:
        place(back)
        for k in motor:
            _retarget(art, k, tg[k])
        hold_steps(inner, steps_for(inner, 0.3))
        out["q_restored"] = _r(joint_pos(art)[i])
    return out


# ------------------------------------------------------------------------------------------------ drop
def drop(inner, body: str, x: float, y: float, height_m: float = 0.03, seconds: float = 1.5, support_hint: str | None = None,
         z_rest: float | None = None, from_rest: bool = False) -> dict:
    """Put `body` (upright as it is now) with its lowest point `height_m` over the visible surface under (x, y) (env frame), velocity
    0, and let it fall for `seconds`.  Deepest bottom during the fall, final bottom vs the visible surface and the collider, rest speed,
    writers on the body.  The body is put back where it was."""
    import torch

    o0 = env_origin(inner)
    obj = rigid_objects(inner).get(body)
    if obj is None:
        return {"error": f"no rigid body {body}"}
    geo = Geo.get(inner)
    L = geo.local_bounds(obj)
    if not L:
        return {"error": f"no render bound for {body}"}
    pr = geo.prim_of(obj)
    ex = (str(pr.GetPath()),) if pr is not None else ()
    xw, yw = x + o0[0], y + o0[1]
    p0, q0 = body_pose(obj, o0)
    ex = ex + tuple(container_prims(inner, geo))
    vt, vpath = geo.visible_top(xw, yw, o0[2] + (z_rest + 0.05 if z_rest is not None else 3.0), exclude=ex)
    if vt is None:
        return {"error": "no visible surface under the point", "x": x, "y": y}
    if "GroundPlane" in str(vpath) or (z_rest is not None and vt - o0[2] < z_rest - 0.10):
        return {"error": f"no structure at the place (station not built in this scene): ray hit {vpath}", "x": x, "y": y}
    ct, cpath = collider_top(xw, yw, vt + 0.25, exclude=ex)
    z_bot_local = min(_qrot(q0, c)[2] for c in L)
    z_set = ((z_rest + o0[2]) if (from_rest and z_rest is not None) else vt) + height_m - z_bot_local
    dev = _t(obj.data.root_link_pos_w).device
    ids = torch.arange(1, device=dev)
    trace = []

    def sample():
        p = _row(obj.data.root_link_pos_w)
        q = _row(obj.data.root_link_quat_w)
        trace.append((bottom_z(L, p, q), p, q))

    held_slots = slot_detach(inner, body)
    if held_slots:
        hold_steps(inner, 1)                      # the predicate releases it at its next step
    out = {"body": body, "x": _r(x, 4), "y": _r(y, 4), "support_hint": support_hint, "visible_top_z": _r(vt - o0[2], 4),
           "detached_from": [str(pr.slot_names[k]) for pr, _i, k in held_slots],
           "visible_under": vpath, "collider_top_z": None if ct in (None, "n/a") else _r(ct - o0[2], 4), "collider_under": cpath,
           "height_m": height_m, "seconds": seconds}
    try:
        with Writers({body: obj}) as W:
            with torch.inference_mode(), own_writes():
                obj.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[xw, yw, z_set, *q0]], device=dev), env_ids=ids)
                obj.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev), env_ids=ids)
            with Substeps(inner, sample):
                hold_steps(inner, steps_for(inner, seconds))
        bz = [t[0] for t in trace]
        p, q = body_pose(obj, o0)
        v, w = body_vel(obj)
        pw = [p[0] + o0[0], p[1] + o0[1], p[2] + o0[2]]
        bf = bottom_z(L, pw, q)
        wr = W.rows()
        out.update(min_bottom_z=_r(min(bz) - o0[2], 4) if bz else None, final_bottom_z=_r(bf - o0[2], 4),
                   max_pen_visible_mm=_r(1e3 * (vt - min(bz)), 2) if bz else None, final_pen_visible_mm=_r(1e3 * (vt - bf), 2),
                   final_pen_collider_mm=None if ct in (None, "n/a") else _r(1e3 * (ct - bf), 2),
                   slab_offset_mm=None if ct in (None, "n/a") else _r(1e3 * (vt - ct), 2),
                   final_xy_shift_mm=_r(1e3 * math.hypot(pw[0] - xw, pw[1] - yw), 1), tilt_deg=_r(_tilt_deg(q), 2),
                   v_mm_s=_r(1e3 * math.hypot(*v), 2), w_deg_s=_r(math.degrees(math.hypot(*w)), 2), substeps=len(trace),
                   writers=wr, top_z=_r(max(pw[2] + _qrot(q, c)[2] for c in L) - o0[2], 4), from_rest=from_rest,
                   z_rest=z_rest, rest_dz_mm=None if z_rest is None else _r(1e3 * (bf - o0[2] - z_rest), 2),
                   final_pos=[_r(c, 4) for c in p])
    finally:
        caught = slot_detach(inner, body)          # a slot / pad that captured it on landing lets it go first
        if caught:
            out["captured_by"] = [str(pr.slot_names[k]) for pr, _i, k in caught]
            hold_steps(inner, 1)
        with torch.inference_mode(), own_writes():
            obj.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[p0[0] + o0[0], p0[1] + o0[1], p0[2] + o0[2], *q0]], device=dev),
                                                  env_ids=ids)
            obj.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev), env_ids=ids)
        slot_reattach(held_slots)
        hold_steps(inner, steps_for(inner, 0.2))
    return out


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def _wake(obj):
    """True = it was asleep (woken now), False = awake, None = not readable (the scene's own helper)."""
    try:
        from matterix.managers.semantics.primitive_semantics.chemsim import stand_geom as SG

        return SG.wake_if_asleep(obj, 0)
    except Exception:  # noqa: BLE001
        return None


def _latch_seat(inner, n: str, names, near, o0):
    """The seat a SlotAttach itself writes body `n` to (slot_pose_w + _anchor_offset along the slot axis, so inclined outlets are right):
    the slot named like the place, else the fitting slot nearest to `near` within 30 mm -> (pos env frame, quat, slot name) or None."""
    best = None
    slot0 = str(names[0] or "").lower()                         # the place's own slot name: trusted up to 150 mm (inclined outlets); ...
    want = {str(x).lower() for x in names if x}                 # ... a frame name ("sample", "cell") only close by: dma80 pos_0 took one 150 mm away
    for key, pr in dict(getattr(inner.env.semantic_manager, "full_semantic_predicates", {}) or {}).items():
        if not key.endswith("/SlotAttach") or n not in list(getattr(pr, "object_names", []) or []):
            continue
        spec = pr.cfg.objects[n]
        for k, sn in enumerate(pr.slot_names):
            if spec.get("fits") is not None and sn not in spec["fits"]:
                continue
            p, q = pr.slot_pose_w(k)
            p, q = [float(c) for c in p[0].tolist()], tuple(float(c) for c in q[0].tolist())
            u, bo = _qrot(q, (0.0, 0.0, 1.0)), float(pr._anchor_offset(k, spec))
            pos = [p[c] - o0[c] + u[c] * bo for c in range(3)]
            d = math.dist(pos, near)
            named = str(sn).lower() in want
            if d < (0.15 if str(sn).lower() == slot0 else 0.05 if named else 0.03):
                cand = (not named, d, pos, q, str(sn), str(pr.cfg.slots[k].get("kind", "surface")))
                best = cand if best is None or cand[:2] < best[:2] else best
    return None if best is None else best[2:]


_KEPT: list = []      # undo closures of items seat_place(keep=True) left on their seats (instrument_cycle loads); unplace() runs them


def unplace(inner) -> int:
    n = 0
    while _KEPT:
        _KEPT.pop()()
        n += 1
    return n


def seat_place(inner, cid: str, loc: dict, seconds: float = 1.5, lift_m: float = 0.002, keep: bool = False) -> dict:
    """Set container `cid` down at the scene's OWN seat pose for `loc` (scene.target + the recipe of god_assist._seat_pose: item_rot_w or
    rest_yaw, origin base_offset_m along the item's axis), lift_m over it, with its cap if it has one, and let go.  It starts with 10 mm/s
    downwards so that it is awake.  Everything is put back.  target None = the scene's own fit rule refuses this container there."""
    import torch
    from matterix_tasks.chemlab_embodied import crosswalk as X

    sc = inner.scene
    n = (getattr(sc, "containers", {}) or {}).get(cid)
    ro = rigid_objects(inner)
    if n not in ro:
        return {"error": f"container {cid} has no rigid body"}
    t = sc.target(dict(loc), cid)
    if t is None:
        return {"error": f"the scene's fit rule refuses {cid} at {loc}", "refused": True}
    o0 = env_origin(inner)
    if getattr(t, "item_rot_w", None) is not None:
        q = tuple(float(c) for c in t.item_rot_w)
    else:
        yaw = float(sc.rest_yaw(cid, t))
        q = (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
    bo = float(X.asset_spec(sc.assets[n]).get("base_offset_m", 0.0))
    ax = _qrot(q, (0.0, 0.0, 1.0))
    seat = [float(t.rest_w[k]) + ax[k] * bo for k in range(3)]
    fr = str(getattr(t, "frame", "") or "")
    latch = _latch_seat(inner, n, (loc.get("slot"), fr, fr.removeprefix("place_"), fr.removeprefix("slot_")), seat, o0)
    if latch is not None:
        seat, q, _sn, kind = latch
        if kind == "joint":
            return {"error": f"clip mount ({_sn}): held by a ground joint + clip (skills_mount), not testable by setting down", "mount": True}
        ax = _qrot(q, (0.0, 0.0, 1.0))
    if _tilt_deg(body_pose(ro[n], o0)[1]) > 25.0 and not attached_slots(inner).get(n):
        return {"error": f"{n} hangs tilted without a latch: held by a clip joint that would pull it back", "mount": True}
    names = [n] + [c for c in (f"{n}_cap",) if c in ro]
    start = {m: body_pose(ro[m], o0) for m in names}
    dev = _t(ro[n].data.root_link_pos_w).device
    ids = torch.arange(1, device=dev)

    def put(m, p, qq, vz=0.0):
        with torch.inference_mode(), own_writes():
            ro[m].write_root_link_pose_to_sim_index(root_pose=torch.tensor([[p[0] + o0[0], p[1] + o0[1], p[2] + o0[2], *qq]], device=dev), env_ids=ids)
            ro[m].write_root_link_velocity_to_sim_index(root_velocity=torch.tensor([[0.0, 0.0, vz, 0.0, 0.0, 0.0]], device=dev), env_ids=ids)

    held = [h for m in names[:1] for h in slot_detach(inner, m)]
    if held:
        hold_steps(inner, 1)
        for pr, i, _k in held:
            pr._blocked[0, i] = -1                # a hand has carried it away: its own seat may take it again
    out = {"body": n, "cid": cid, "seat_from": f"latch {latch[2]}" if latch is not None else "scene.target", "with_cap": len(names) > 1, "seat_pos": [_r(c, 4) for c in seat], "seat_tilt_deg": _r(_tilt_deg(q), 2),
           "lift_mm": 1e3 * lift_m, "detached_from": [str(pr.slot_names[k]) for pr, _i, k in held], "target_kind": t.kind}
    peak, ztr = {"v": 0.0}, []

    def sample():
        peak["v"] = max(peak["v"], math.hypot(*body_vel(ro[n])[0]))
        ztr.append(_r(1e3 * (_row(ro[n].data.root_link_pos_w)[2] - o0[2] - seat[2]), 2))

    try:
        pn, qn = start[n]
        qi = (-qn[0], -qn[1], -qn[2], qn[3])
        dq = _qmul(q, qi)
        tgt = [seat[k] + ax[k] * lift_m for k in range(3)]       # along the seat axis
        with Writers({n: ro[n]}) as W:
            for m in names:
                pm, qm = start[m]
                r = _qrot(dq, tuple(pm[k] - pn[k] for k in range(3)))
                put(m, [tgt[k] + r[k] for k in range(3)], _qmul(dq, qm), -0.01)
            hold_steps(inner, 1)
            out["woken"] = [_wake(ro[m]) for m in names]      # a pose write can leave PhysX holding the body asleep in the air
            with Substeps(inner, sample):
                hold_steps(inner, steps_for(inner, seconds))
        p1, q1 = body_pose(ro[n], o0)
        v, w = body_vel(ro[n])
        dot = min(1.0, abs(sum(a * b for a, b in zip(q, q1))))
        a1 = _qrot(q1, (0.0, 0.0, 1.0))
        out.update(off_mm=[_r(1e3 * (p1[k] - seat[k]), 2) for k in range(3)], off_norm_mm=_r(1e3 * math.dist(p1, seat), 2),
                   axis_off_deg=_r(math.degrees(math.acos(max(-1.0, min(1.0, sum(a * b for a, b in zip(ax, a1)))))), 2),
                   rot_off_deg=_r(math.degrees(2 * math.acos(dot)), 2), v_mm_s=_r(1e3 * math.hypot(*v), 2),
                   w_deg_s=_r(math.degrees(math.hypot(*w)), 2), peak_v_mm_s=_r(1e3 * peak["v"], 1), writers=W.rows(), z_trace_mm=ztr[:12] + ztr[-2:],
                   latched_now=attached_slots(inner).get(n))
    finally:
        def undo():
            got = slot_detach(inner, n)
            if got:
                out["captured_by"] = [str(pr.slot_names[k]) for pr, _i, k in got]
                hold_steps(inner, 1)
            for m in names:
                put(m, *start[m])
            slot_reattach(held)
            hold_steps(inner, steps_for(inner, 0.2))

        if keep and "off_norm_mm" in out:
            _KEPT.append(undo)
        else:
            undo()
    return out


# ------------------------------------------------------------------------------------------------ parts moved by the instrument itself
def _syncs(inner) -> dict:
    """{articulation name: its BridgedJointSync} (the scene code that moves a part when the instrument's runtime says so)."""
    out = {}
    for n, a in articulations(inner).items():
        for sem in list(getattr(a, "semantic_list", None) or []):
            if type(sem).__name__ == "BridgedJointSync" and getattr(sem, "_resolved", None):
                out[n] = sem
    return out


def _moving_links(inner, art, joints) -> set:
    """Names of the links that move when `joints` move (the joint's child and everything behind it)."""
    kids = {}
    start = []
    for n, p in _joint_prims(inner, art).items():
        b = [str(t) for r in ("physics:body0", "physics:body1") for t in ((p.GetRelationship(r).GetTargets() if p.GetRelationship(r) else []) or [None])]
        if len(b) == 2 and b[1]:
            kids.setdefault(b[0], []).append(b[1])
            if n in joints:
                start.append(b[1])
    seen = set()
    while start:
        x = start.pop()
        if x not in seen:
            seen.add(x)
            start += kids.get(x, [])
    return seen


def _seat_gaps(inner) -> dict:
    """{body: (seat key, offset of the body from its seat's current pose in mm, 3-vector in the seat frame)} for every latched body."""
    out = {}
    preds = dict(getattr(inner.env.semantic_manager, "full_semantic_predicates", {}) or {})
    ro = rigid_objects(inner)
    for key, pr in preds.items():
        if not key.endswith("/SlotAttach"):
            continue
        for i, n in enumerate(list(pr.object_names)):
            k = int(pr.attached[0, i])
            if k >= 0 and n in ro:
                out[n] = (pr, k)
    return out


def _gap(ro, n, prk):
    pr, k = prk
    sp, sq = pr.slot_pose_w(k)
    sp, sq = [float(c) for c in sp[0].tolist()], [float(c) for c in sq[0].tolist()]
    p, q = _row(ro[n].data.root_link_pos_w), _row(ro[n].data.root_link_quat_w)
    qi = (-sq[0], -sq[1], -sq[2], sq[3])
    return _qrot(qi, [p[c] - sp[c] for c in range(3)]), _qmul(qi, tuple(q))


def _overlaps(colliders, own_root: str) -> set:
    """Prims of other things whose colliders overlap the given colliders NOW.  12-15 (cavities 10:56): overlap_shape takes the query
    shape's pose from USD, and the running simulation does not write poses back to USD, so a body or link that moved since spawn was
    queried at its spawn pose.  Now: a collider under a rigid body (free body or articulation link) is queried as its oriented bounding
    box at the body's LIVE pose (PhysX get_rigidbody_transformation; collider-in-body offset from USD, which does not change); only
    colliders with no rigid body above them (static) keep overlap_shape.  A box is a little larger than a hull: hits are 'touching or
    within the box', reported as such."""
    from omni.physx import get_physx_interface, get_physx_scene_query_interface
    from pxr import Gf, PhysicsSchemaTools, Usd, UsdGeom, UsdPhysics
    import isaaclab.sim as sim_utils
    import carb

    stage = sim_utils.get_current_stage()
    qi, px, out = get_physx_scene_query_interface(), get_physx_interface(), set()
    bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide], useExtentsHint=False)
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    body_of, live = {}, {}
    for c in colliders:
        def cb(hit, _c=c):
            o = str(getattr(hit, "collision", "") or "")
            if o and not o.startswith(own_root + "/"):
                out.add((_c.rsplit(own_root, 1)[-1], o))
            return True

        prim = stage.GetPrimAtPath(c)
        b = prim
        while b and b.IsValid() and not b.HasAPI(UsdPhysics.RigidBodyAPI):
            b = b.GetParent()
        bp = str(b.GetPath()) if b and b.IsValid() and b.HasAPI(UsdPhysics.RigidBodyAPI) else None
        if bp is not None and bp not in live:
            t = px.get_rigidbody_transformation(bp)
            live[bp] = t if t and t.get("ret_val") else None
        if bp is None or live.get(bp) is None:
            a, bb = PhysicsSchemaTools.encodeSdfPath(c)
            qi.overlap_shape(a, bb, cb, False)
            continue
        t = live[bp]
        rng = bbc.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if rng.IsEmpty():
            continue
        Mc, Mb = xc.GetLocalToWorldTransform(prim), xc.GetLocalToWorldTransform(b)
        rel = Mc * Mb.GetInverse()                                       # collider in its body (row-vector convention)
        q = t["rotation"]
        Ml = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
        Ml.SetTranslateOnly(Gf.Vec3d(*(float(v) for v in t["position"])))
        M = rel * Ml
        tr = Gf.Transform(M)
        sc = tr.GetScale()
        ctr = M.Transform(rng.GetMidpoint())
        half = [0.5 * abs(float(rng.GetSize()[k]) * float(sc[k])) for k in range(3)]
        rq = tr.GetRotation().GetQuat()
        im = rq.GetImaginary()
        qi.overlap_box(carb.Float3(*half), carb.Float3(float(ctr[0]), float(ctr[1]), float(ctr[2])),
                       carb.Float4(float(im[0]), float(im[1]), float(im[2]), float(rq.GetReal())), cb, False)
    return out


def part_rows(inner) -> list:
    """Every part the instruments' own state moves in this scene: joint, kind, limits, value now, ramp speed, and the seats that ride on
    it (SlotAttach slots whose link is behind the joint)."""
    out = []
    arts = articulations(inner)
    preds = dict(getattr(inner.env.semantic_manager, "full_semantic_predicates", {}) or {})
    for n, sy in _syncs(inner).items():
        art = arts[n]
        L, q = _t(art.data.joint_pos_limits)[0], joint_pos(art)
        mim = mimic_rows(inner, art)
        for r in sy._resolved:
            links = {x.rsplit("/", 1)[-1] for x in _moving_links(inner, art, [r["joint"]])}
            seats = []
            for key, pr in preds.items():
                if key.endswith("/SlotAttach") and key.split("/")[0] == n:
                    for k, sn in enumerate(pr.slot_names):
                        sl = pr.cfg.slots[k]
                        ln = str(sl.get("body") or sl.get("link") or sl.get("parent") or "").rsplit("/", 1)[-1]
                        if ln in links:
                            seats.append(str(sn))
            i = r["idx"]
            out.append({"articulation": n, "joint": r["joint"], "state": r.get("state"), "kind": r["kind"], "scale": r["scale"], "offset": r["offset"],
                        "values": r.get("values"), "lo": _r(float(L[i][0])), "hi": _r(float(L[i][1])), "q": _r(q[i]), "ramp_speed": r.get("ramp_speed"),
                        "geared": {j: _r(v) for j, v in geared(mim, r["joint"], 1.0).items() if j != r["joint"]}, "motor_hold": _motor_held(art, i), "sequence_rank": r.get("seq_rank"), "mode": r.get("mode"), "seats": seats, "links": sorted(links)})
    return out


def instrument_cycle(inner, articulation: str, moves: dict, loads=(), dwell_s: float = 1.0, max_s: float = 20.0, spin_s: float = 4.0) -> dict:
    """One start-to-stop cycle of parts the instrument itself moves.  moves {joint: position (m | rad) or, for a velocity row, speed}: the
    scene's own BridgedJointSync is told that the runtime asks for these values (its value look-up answers them; nothing is written to the
    runtime and the sync's own command channel is cut for the cycle), so ramps, the instrument's order and motor holds act as they do
    after a real command; then the runtime's true values again.  loads [{cid, loc}] are set on their seats first (seat_place) and taken
    away at the end.  Every rigid body is followed every physics substep."""
    art = articulations(inner).get(articulation)
    sy = _syncs(inner).get(articulation)
    if art is None or sy is None:
        return {"error": f"{articulation}: " + ("no articulation" if art is None else "no part moved by its runtime (no BridgedJointSync)")}
    rows = {r["joint"]: r for r in sy._resolved if r["joint"] in moves}
    miss = sorted(set(moves) - set(rows))
    if miss:
        return {"error": f"{articulation}: {miss} not driven by the runtime"}
    o0, ro = env_origin(inner), rigid_objects(inner)
    out = {"articulation": articulation, "moves": {j: _r(float(v)) for j, v in moves.items()}, "kinds": {j: r["kind"] for j, r in rows.items()},
           "ramp_speed": {j: r.get("ramp_speed") for j, r in rows.items()}, "loads": []}
    for ld in loads or []:
        out["loads"].append({k: v for k, v in seat_place(inner, str(ld["cid"]), dict(ld["loc"]), lift_m=0.0, keep=True).items()
                             if k in ("error", "cid", "body", "off_norm_mm", "axis_off_deg", "latched_now")})
    geo = Geo.get(inner)
    root = geo.prim_of(art)
    own = str(root.GetPath()) if root is not None else ""
    cols = []
    try:
        from pxr import Usd, UsdPhysics

        for lk in _moving_links(inner, art, set(moves)):
            cols += [str(p.GetPath()) for p in Usd.PrimRange(geo.stage.GetPrimAtPath(lk)) if p.HasAPI(UsdPhysics.CollisionAPI)]
    except Exception as exc:  # noqa: BLE001
        out["collider_error"] = f"{type(exc).__name__}: {exc}"[:160]
    out["moving_colliders"] = len(cols)

    linkpos = []
    for lk in _moving_links(inner, art, set(moves)):
        nm = lk.rsplit("/", 1)[-1]
        bn = list(getattr(art, "body_names", []) or [])
        if nm in bn:
            lp = _t(art.data.body_link_pos_w)[0][bn.index(nm)]
            linkpos.append([float(lp[c]) - o0[c] for c in range(3)])

    def touching():
        try:
            return _overlaps(cols, own)
        except Exception as exc:  # noqa: BLE001
            out["overlap_error"] = f"{type(exc).__name__}: {exc}"[:160]
            return set()

    # one second with nothing moving: what moves now is not the part's doing (a spinning cap, a body its latch lets drop between writes)
    p_idle = {n: body_pose(o, o0) for n, o in ro.items()}
    lat0 = _seat_gaps(inner)
    g_idle = {n: _gap(ro, n, v) for n, v in lat0.items()}
    idle_v, idle_d, idle_g = dict.fromkeys(ro, 0.0), dict.fromkeys(ro, 0.0), dict.fromkeys(lat0, 0.0)

    def idle():
        for n, o in ro.items():
            idle_d[n] = max(idle_d[n], math.dist(body_pose(o, o0)[0], p_idle[n][0]))
            idle_v[n] = max(idle_v[n], math.hypot(*body_vel(o)[0]))
        for n, v in lat0.items():
            idle_g[n] = max(idle_g[n], math.dist(_gap(ro, n, v)[0], g_idle[n][0]))

    with Substeps(inner, idle):
        hold_steps(inner, steps_for(inner, 1.0))
    pre = {n: body_pose(o, o0) for n, o in ro.items()}
    idle_r = {n: _angle_between(p_idle[n][1], pre[n][1]) for n in ro}
    vpk, dpk = {n: 0.0 for n in ro}, {n: 0.0 for n in ro}
    latched = _seat_gaps(inner)
    gap0 = {n: _gap(ro, n, v) for n, v in latched.items()}
    gpk = {n: 0.0 for n in latched}
    idx = {j: r["idx"] for j, r in rows.items()}
    qmin, qmax = dict.fromkeys(idx, math.inf), dict.fromkeys(idx, -math.inf)

    def sample():
        q = joint_pos(art)
        for j, i in idx.items():
            qmin[j], qmax[j] = min(qmin[j], q[i]), max(qmax[j], q[i])
        for n, o in ro.items():
            dpk[n] = max(dpk[n], math.dist(body_pose(o, o0)[0], pre[n][0]))
            vpk[n] = max(vpk[n], math.hypot(*body_vel(o)[0]))
        for n, v in latched.items():
            gpk[n] = max(gpk[n], math.dist(_gap(ro, n, v)[0], gap0[n][0]))

    q_start = {j: joint_pos(art)[i] for j, i in idx.items()}
    over = {}
    to_joint, send = sy._to_joint, sy._send
    blocked = []

    def value(r, v, lower, upper):
        return over[r["joint"]] if r["joint"] in over else to_joint(r, v, lower, upper)

    rt_value = sy._runtime_value
    spin = {r["state"]: float(moves[j]) / (r["scale"] or 1.0) for j, r in rows.items() if r["kind"] == "velocity"}
    sy._to_joint, sy._send = value, (lambda r, e, q, lo, hi: blocked.append(r["joint"]))
    spinning = [False]
    sy._runtime_value = lambda e, key: (spin[key] if (spinning[0] and key in spin) else rt_value(e, key))
    L = _t(art.data.joint_pos_limits)[0]
    over.update({j: q_start[j] for j, r in rows.items() if r["kind"] != "velocity"})
    ov0 = touching()

    def phase(name, target):
        over.update({j: v for j, v in target.items() if rows[j]["kind"] != "velocity"})
        spinning[0] = name == "out"
        used = 0.0
        n1 = steps_for(inner, 0.25)
        lim = {j: max(0.002, 0.02 * min(6.3, float(L[i][1]) - float(L[i][0]))) for j, i in idx.items()}
        while used < max_s:
            hold_steps(inner, n1)
            used += 0.25
            q = joint_pos(art)
            posok = all(abs(q[idx[j]] - v) <= lim[j] for j, v in target.items() if rows[j]["kind"] != "velocity")
            if posok and used >= (spin_s if spin else 0.5):
                break
        hold_steps(inner, steps_for(inner, dwell_s))
        q = joint_pos(art)
        dq = _row(art.data.joint_vel)
        ov = touching()
        return {"seconds": _r(used, 2), "q": {j: _r(q[i]) for j, i in idx.items()}, "dq": {j: _r(dq[i], 3) for j, i in idx.items()},
                "new_overlaps": sorted([list(x) for x in ov - ov0])[:20], "n_new_overlaps": len(ov - ov0),
                "bodies": {n: _r(1e3 * math.dist(body_pose(o, o0)[0], pre[n][0]), 2) for n, o in ro.items()
                           if math.dist(body_pose(o, o0)[0], pre[n][0]) > 5e-4}}

    assets = {articulation: art}
    try:
        with Writers(assets) as W, Substeps(inner, sample):
            out["out"] = phase("out", {j: float(v) for j, v in moves.items()})
            out["back"] = phase("back", q_start)
        out["writers"] = W.rows()[:6]
        bodies = []
        for n, o in sorted(ro.items()):
            p, q = body_pose(o, o0)
            row = {"body": n, "peak_disp_mm": _r(1e3 * dpk[n], 2), "end_disp_mm": _r(1e3 * math.dist(p, pre[n][0]), 2),
                   "end_rot_deg": _r(_angle_between(pre[n][1], q), 2), "peak_v_mm_s": _r(1e3 * vpk[n], 1), "v_end_mm_s": _r(1e3 * math.hypot(*body_vel(o)[0]), 2)}
            row.update(idle_disp_mm=_r(1e3 * idle_d[n], 2), idle_rot_deg=_r(idle_r[n], 2), idle_v_mm_s=_r(1e3 * idle_v[n], 1),
                       dist_m=_r(min([math.dist(pre[n][0], x) for x in linkpos] or [0.0]), 3))
            if n in idle_g:
                row["idle_off_seat_mm"] = _r(1e3 * idle_g[n], 2)
            if n in latched:
                pr, k = latched[n]
                g, _q = _gap(ro, n, latched[n])
                row.update(seat=str(pr.slot_names[k]), off_seat_peak_mm=_r(1e3 * gpk[n], 2), off_seat_end_mm=_r(1e3 * math.dist(g, gap0[n][0]), 2),
                           latched_end=attached_slots(inner).get(n))
            if row["peak_disp_mm"] > 1.0 or row["peak_v_mm_s"] > 20.0 or row["end_rot_deg"] > 1.0 or n in latched and row["off_seat_peak_mm"] > 1.0 \
                    or n in {x.get("body") for x in out["loads"]}:
                bodies.append(row)
        out["bodies"], out["n_bodies"] = bodies, len(ro)
        out.update(q_start={j: _r(v) for j, v in q_start.items()}, q_min={j: _r(v) for j, v in qmin.items()}, q_max={j: _r(v) for j, v in qmax.items()},
                   own_commands_cut=sorted(set(blocked)))
    finally:
        for k in ("_to_joint", "_send", "_runtime_value"):
            sy.__dict__.pop(k, None)
        hold_steps(inner, steps_for(inner, 0.3))
        out["unplaced"] = unplace(inner)
    return out


def slide(inner, body: str, v0: float = 0.3, seconds: float = 2.0, direction=(1.0, 0.0)) -> dict:
    """Kinetic friction of `body` on whatever it stands on: release it from any slot, let it rest 0.3 s, give it a horizontal speed v0
    along `direction` (no spin), step until it stops (< 1 mm/s) or `seconds` pass.  mu_k = v0^2 / (2 g d) from the stop distance d
    (valid only if it slid without toppling: peak tilt is reported).  The body is put back where it was."""
    import torch

    o0 = env_origin(inner)
    obj = rigid_objects(inner).get(body)
    if obj is None:
        return {"error": f"no rigid body {body}"}
    p0, q0 = body_pose(obj, o0)
    dev = _t(obj.data.root_link_pos_w).device
    ids = torch.arange(1, device=dev)
    held = slot_detach(inner, body)
    out = {"body": body, "v0": v0, "direction": list(direction), "detached_from": [str(pr.slot_names[k]) for pr, _i, k in held],
           "start_tilt_deg": _r(_tilt_deg(q0), 2)}
    try:
        hold_steps(inner, steps_for(inner, 0.3))
        pa, qa = body_pose(obj, o0)
        out["rest_shift_mm"] = _r(1e3 * math.dist(pa, p0), 2)
        n = math.hypot(*direction) or 1.0
        dx, dy = direction[0] / n, direction[1] / n
        trace = []

        def sample():
            v = _row(obj.data.root_link_lin_vel_w)
            q = _row(obj.data.root_link_quat_w)
            trace.append((math.hypot(v[0], v[1]), _tilt_deg(q)))

        with Writers({body: obj}) as W:
            with torch.inference_mode(), own_writes():
                obj.write_root_link_velocity_to_sim_index(
                    root_velocity=torch.tensor([[v0 * dx, v0 * dy, 0.0, 0.0, 0.0, 0.0]], device=dev), env_ids=ids)
            t_stop, k = None, 0
            with Substeps(inner, sample):
                for k in range(steps_for(inner, seconds)):
                    hold_steps(inner, 1)
                    if trace and trace[-1][0] < 1e-3:
                        t_stop = (k + 1) * inner.dt
                        break
        pb, qb = body_pose(obj, o0)
        d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        along = (pb[0] - pa[0]) * dx + (pb[1] - pa[1]) * dy
        peak_tilt = max((t for _v, t in trace), default=None)
        # deceleration fit on the per-substep speed while it slides (0.9 v0 .. 0.1 v0): mu_k = a / g; independent of the first-contact
        # transient and of the env-step resolution of the stop distance
        pdt = float(getattr(inner.env.cfg.sim, "dt", 1.0 / 60.0))
        vs = [v for v, _t in trace]
        idx = [k for k, v in enumerate(vs) if 0.1 * v0 <= v <= 0.9 * v0]
        mu_fit = None
        if len(idx) >= 2:
            k0, k1 = idx[0], idx[-1]
            if k1 > k0:
                mu_fit = (vs[k0] - vs[k1]) / ((k1 - k0) * pdt) / 9.81
        out.update(mu_k_decel=_r(mu_fit, 3) if mu_fit is not None else None, n_slide_samples=len(idx), speed_trace=[_r(v, 4) for v in vs[:40]])
        out.update(stop_mm=_r(1e3 * d, 2), along_mm=_r(1e3 * along, 2), stopped=t_stop is not None, stop_s=_r(t_stop, 3) if t_stop else None,
                   end_v_mm_s=_r(1e3 * trace[-1][0], 2) if trace else None, peak_tilt_deg=_r(peak_tilt, 2) if peak_tilt is not None else None,
                   toppled=bool(peak_tilt is not None and peak_tilt > (_tilt_deg(qa) + 10.0)),
                   mu_k=_r(v0 * v0 / (2 * 9.81 * d), 3) if d > 1e-4 else None, writers=W.rows(), substeps=len(trace))
    finally:
        with torch.inference_mode(), own_writes():
            obj.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[p0[0] + o0[0], p0[1] + o0[1], p0[2] + o0[2], *q0]], device=dev),
                                                  env_ids=ids)
            obj.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev), env_ids=ids)
        slot_reattach(held)
        hold_steps(inner, steps_for(inner, 0.2))
    return out


def breakaway(inner, articulation: str, joint: str, frac: float = 0.5, efforts=(1, 2, 4, 8, 16), seconds: float = 0.5,
              move_tol: float = 0.001) -> dict:
    """Joint breakaway: for each effort level (N or N.m, sign = direction) put the joint at lo + frac * range, velocity 0, apply that
    constant joint effort for `seconds`, read how far it moved.  breakaway = first level that moves it more than move_tol (m / rad).
    Also the solver's friction read-back (root_view.get_dof_friction_properties).  The joint is put back."""
    import torch

    art = articulations(inner).get(articulation)
    if art is None:
        return {"error": f"no articulation {articulation}"}
    i = _jid(art, joint)
    if i is None:
        return {"error": f"no joint {joint} in {articulation}"}
    L = _t(art.data.joint_pos_limits)[0]
    lo, hi = float(L[i][0]), float(L[i][1])
    q0 = joint_pos(art)[i]
    q_set = lo + float(frac) * (hi - lo)
    dev = _t(art.data.joint_pos).device
    ids = torch.arange(1, device=dev)
    out = {"articulation": articulation, "joint": joint, "lo": lo, "hi": hi, "q_start": q0, "q_set": q_set, "seconds": seconds,
           "move_tol": move_tol, "rows": [], "breakaway": None}
    try:
        fp = art.root_view.get_dof_friction_properties()
        fp = fp.numpy() if hasattr(fp, "numpy") else fp
        out["solver_friction_static_dynamic_viscous"] = [float(x) for x in fp[0][i]]
    except Exception as exc:  # noqa: BLE001
        out["solver_friction_error"] = f"{type(exc).__name__}: {exc}"[:160]
    for k in ("joint_stiffness", "joint_damping", "joint_armature"):
        try:
            out[k] = float(_row(getattr(art.data, k))[i])
        except Exception:  # noqa: BLE001
            pass

    def effort(f):
        with torch.inference_mode(), own_writes():
            art.set_joint_effort_target_index(target=torch.tensor([[float(f)]], device=dev), joint_ids=[i], env_ids=ids)

    try:
        for f in efforts:
            with own_writes():
                _write_joint(art, i, q_set, 0.0)
            hold_steps(inner, 2)
            qa = joint_pos(art)[i]
            effort(f)
            hold_steps(inner, steps_for(inner, seconds))
            qb = joint_pos(art)[i]
            effort(0.0)
            row = {"effort": float(f), "moved": _r(qb - qa, 6)}
            out["rows"].append(row)
            if out["breakaway"] is None and abs(qb - qa) > move_tol:
                out["breakaway"] = float(f)
                out["held_up_to"] = out["rows"][-2]["effort"] if len(out["rows"]) > 1 else None
                break
    finally:
        effort(0.0)
        with own_writes():
            _write_joint(art, i, q0, 0.0)
        hold_steps(inner, 2)
    return out


def handset_verb(inner, articulation=None, joint=None, q=None, body=None, pos=None, quat=None, verb="goto", station=None,
                 wait_s=1.0) -> dict:
    """'Hand-set, then one verb': leave a joint at q (or a free body at pos / quat, env frame, velocity 0) as a hand would, then run
    ONE executor verb model-free (verb 'goto' = a base move to `station`, default the station the robot stands at; 'wait' = hold
    wait_s), then read back: the joint (solver), checks.joint_state entry + untracked_facts, the body's checks.body_state, the verb's
    result, and every writer that touched the asset during the verb (scene code teleporting it back shows here)."""
    import torch

    from rua.isaac import checks as CK

    world = getattr(inner, "world", None)
    o0 = env_origin(inner)
    out = {"verb": verb, "station_before": getattr(inner, "station", None)}
    assets = {}
    i = None
    if articulation:
        art = articulations(inner).get(articulation)
        if art is None:
            return {"error": f"no articulation {articulation}"}
        i = _jid(art, joint)
        if i is None:
            return {"error": f"no joint {joint} in {articulation}"}
        assets[articulation] = art
        out.update(articulation=articulation, joint=joint, q_start=_r(joint_pos(art)[i], 5), q_set=q)
        with own_writes():
            _write_joint(art, i, float(q), 0.0)
    if body:
        obj = rigid_objects(inner).get(body)
        if obj is None:
            return {"error": f"no rigid body {body}"}
        assets[body] = obj
        p0, q0 = body_pose(obj, o0)
        dev = _t(obj.data.root_link_pos_w).device
        ids = torch.arange(1, device=dev)
        p = pos or p0
        qq = quat or q0
        out.update(body=body, pos_start=[_r(c) for c in p0], pos_set=[_r(c) for c in p])
        with torch.inference_mode(), own_writes():
            obj.write_root_link_pose_to_sim_index(root_pose=torch.tensor([[p[0] + o0[0], p[1] + o0[1], p[2] + o0[2], *qq]], device=dev),
                                                  env_ids=ids)
            obj.write_root_link_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device=dev), env_ids=ids)
    hold_steps(inner, 2 if not body else steps_for(inner, 0.5))      # a body lands first; the verb is judged from there
    pb = None
    if body:
        pb, qb = body_pose(assets[body], o0)
        out.update(pos_before_verb=[_r(c) for c in pb], tilt_before_verb=_r(_tilt_deg(qb), 2))
    if i is not None:
        out["q_before_verb"] = _r(joint_pos(assets[articulation])[i], 5)
    t0 = time.time()
    with Writers(assets) as W:
        try:
            if verb == "goto":
                st = station or getattr(inner, "station", None)
                r = inner.goto(world, st)
                out["verb_args"] = [st]
            else:
                hold_steps(inner, steps_for(inner, wait_s))
                r = None
                out["verb_args"] = [wait_s]
            out.update(verb_ok=None if r is None else bool(getattr(r, "ok", True)), verb_code=getattr(r, "code", None),
                       verb_message=str(getattr(r, "message", "") or "")[:300], verb_raw=repr(r)[:300])
        except Exception as exc:  # noqa: BLE001
            out["verb_error"] = f"{type(exc).__name__}: {exc}"[:300]
    out["verb_wall_s"] = _r(time.time() - t0, 1)
    out["writers"] = W.rows()
    if i is not None:
        out["q_after"] = _r(joint_pos(assets[articulation])[i], 5)
        out["moved_by_verb"] = _r(out["q_after"] - out["q_before_verb"], 5)
        try:
            js = CK.joint_state(inner, world)
            iid = next((k for k, v in js.items() if isinstance(v, dict) and joint in v
                        and (articulation in str(k) or str(k) in articulation)), None)
            out["joint_state"] = (js.get(iid) or {}).get(joint) if iid else None
            out["joint_state_key"] = iid
            out["joint_state_iids"] = sorted(map(str, js))[:20]
            facts = CK.untracked_facts({iid: js[iid]}) if iid and hasattr(CK, "untracked_facts") else []
            out["facts"] = [str(f)[:300] for f in facts]
            if out["joint_state"] is None:          # storage furniture (freezer, cabinet) is not an instrument: read the joint directly
                art = assets[articulation]
                try:
                    lim = _t(art.data.joint_pos_limits)[0, i].tolist()
                except Exception:  # noqa: BLE001
                    lim = [None, None]
                lo, hi = lim
                frac = None if lo is None or hi is None or hi == lo else (out["q_after"] - lo) / (hi - lo)
                out["joint_state"] = {"value": out["q_after"], "lo": _r(lo, 5) if lo is not None else None, "hi": _r(hi, 5) if hi is not None else None,
                                      "open_frac": _r(frac, 3) if frac is not None else None,
                                      "state": None if frac is None else ("closed" if frac < 0.02 else "open"), "source": "direct (not in checks.joint_state)"}
        except Exception as exc:  # noqa: BLE001
            out["joint_state_error"] = f"{type(exc).__name__}: {exc}"[:200]
    if body:
        pa, qa = body_pose(assets[body], o0)
        out["tilt_after"] = _r(_tilt_deg(qa), 2)
        out["pos_after"] = [_r(c) for c in pa]
        out["moved_by_verb_mm"] = _r(1e3 * math.dist(pa, pb), 2)
        try:
            out["body_state"] = CK.body_state(inner, body)
        except Exception as exc:  # noqa: BLE001
            out["body_state_error"] = f"{type(exc).__name__}: {exc}"[:200]
    out["station_after"] = getattr(inner, "station", None)
    return out


def container_prims(inner, geo) -> list:
    """USD paths of the movable containers and their caps (never a support surface of a place)."""
    out = []
    names = set(getattr(inner, "handled", []) or [])
    cid_of = dict(getattr(inner.scene, "cid_of", {}) or {})
    for n, o in rigid_objects(inner).items():
        p = geo.prim_of(o)
        if p is None:
            continue
        # handled containers and caps only: holder racks / trays (also Labware prims) are supports and must stay visible to the rays
        support = any(k in n for k in ("holder", "rack", "tray", "stand"))
        if n in names or n.endswith("_cap") or n[:-4] in names or ((n in cid_of or "Labware" in str(p.GetPath())) and not support):
            out.append(str(p.GetPath()))
    return out


def attached_slots(inner) -> dict:
    """{body: 'predicate_key:slot'} for every body a SlotAttach holds now (the slot writes the body at the seat's own pose, so a held
    body's attitude IS the seat axis, e.g. an inclined outlet)."""
    out = {}
    try:
        preds = dict(getattr(inner.env.semantic_manager, "full_semantic_predicates", {}) or {})
    except Exception:  # noqa: BLE001
        return out
    for key, pr in preds.items():
        if not key.endswith("/SlotAttach"):
            continue
        try:
            names = list(pr.object_names)
            for i, n in enumerate(names):
                k = int(pr.attached[0, i])
                if k >= 0:
                    out[n] = f"{key.rsplit('/', 1)[0]}:{pr.slot_names[k]}"
        except Exception:  # noqa: BLE001
            continue
    return out


def slot_detach(inner, name: str) -> list:
    """Release `name` from every SlotAttach predicate that holds it (the predicate's own API path: _api_detach, as set_value
    'detach' does) -> [(predicate, slot index)] to re-attach afterwards."""
    out = []
    preds = dict(getattr(inner.env.semantic_manager, "full_semantic_predicates", {}) or {})
    for key, pr in preds.items():
        if not key.endswith("/SlotAttach") or name not in list(getattr(pr, "object_names", []) or []):
            continue
        i = list(pr.object_names).index(name)
        k = int(pr.attached[0, i])
        if k >= 0:
            pr._api_detach.add((0, name))
            out.append((pr, i, k))
    return out


def slot_reattach(held: list) -> None:
    for pr, i, k in held:
        try:
            pr._api_detach.discard((0, pr.object_names[i]))
            pr._blocked[0, i] = -1
            pr.attached[0, i] = k
            pr.occupant[0, k] = i
        except Exception:  # noqa: BLE001
            pass


def surface_probe(inner, points: list) -> list:
    """Static: for each (key, x, y, z_hint) the visible surface and the collider top straight below (no motion)."""
    o0 = env_origin(inner)
    geo = Geo.get(inner)
    ex = tuple(container_prims(inner, geo))
    out = []
    for key, x, y, zh in points:
        xw, yw = x + o0[0], y + o0[1]
        z_from = (zh + o0[2] + 0.05) if zh is not None else o0[2] + 3.0
        vt, vpath = geo.visible_top(xw, yw, z_from, exclude=ex)
        ct, cpath = collider_top(xw, yw, z_from, exclude=ex)
        out.append({"key": key, "x": _r(x, 4), "y": _r(y, 4), "z_rest": _r(zh, 4), "visible_top_z": None if vt is None else _r(vt - o0[2], 4),
                    "visible_under": vpath, "collider_top_z": None if ct in (None, "n/a") else _r(ct - o0[2], 4), "collider_under": cpath,
                    "slab_offset_mm": None if (vt is None or ct in (None, "n/a")) else _r(1e3 * (vt - ct), 2),
                    "rest_vs_visible_mm": None if (vt is None or zh is None) else _r(1e3 * (vt - o0[2] - zh), 2)})
    return out


# ------------------------------------------------------------------------------------------------ grip hold
def _hand_pose(inner):
    rob = inner.env.scene[ROBOT]
    names = list(getattr(rob, "body_names", []) or [])
    i = names.index("panda_hand") if "panda_hand" in names else None
    if i is None:
        return None, None
    p = [float(c) for c in _t(rob.data.body_link_pos_w)[0, i]]
    q = [float(c) for c in _t(rob.data.body_link_quat_w)[0, i]]
    return p, q


def _rel(ph, qh, po):
    x, y, z, w = qh
    return _qrot((-x, -y, -z, w), (po[0] - ph[0], po[1] - ph[1], po[2] - ph[2]))


def grip_hold(inner, cid: str, hold_s: float = 2.0) -> dict:
    """The scene's own pick of container `cid` (executor.execute 'pick', the scripted skill, from the station it stands at), then a
    base move to another built station (the executor's goto: a teleport that carries the held item) and a still hold of `hold_s`.
    Measured: object pose in the hand frame before / after (slip), peak object speed during the move and hold (fling), held flag and
    finger opening at the end (squeeze-through).  Leaves the item in the hand: run it last in a scene."""
    world = getattr(inner, "world", None)
    sc = inner.scene
    n = (getattr(sc, "containers", {}) or {}).get(cid)
    if world is None or n is None:
        return {"error": f"container {cid} not in the scene / no world", "container": cid}
    obj = rigid_objects(inner).get(n)
    out = {"container": cid, "body": n, "hold_s": hold_s}
    try:
        loc = dict(world.containers[cid].location)
        t = sc.target(loc, cid)
        st = getattr(t, "station", None)
    except Exception as exc:  # noqa: BLE001
        return dict(out, error=f"no target for its location: {type(exc).__name__}: {exc}"[:200])
    t0 = time.time()
    if st and st != getattr(inner, "station", None):
        g = inner.goto(world, st)
        out["goto_pick_ok"] = bool(getattr(g, "ok", True))
    r = inner.execute(world, "pick", [cid], {}, {})
    ok_ = getattr(r, "ok", None)
    if ok_ is None and isinstance(r, dict):
        ok_, code_, msg_ = r.get("ok"), r.get("code"), r.get("message")
    else:
        code_, msg_ = getattr(r, "code", None), getattr(r, "message", "")
    out.update(pick_ok=bool(ok_), pick_code=code_, pick_message=str(msg_)[:300], pick_raw=repr(r)[:300],
               pick_station=st, pick_wall_s=_r(time.time() - t0, 1))
    if not out["pick_ok"] or not inner.held(n):
        out["held_after_pick"] = bool(inner.held(n))
        return out
    o0 = env_origin(inner)
    ph, qh = _hand_pose(inner)
    p0 = _row(obj.data.root_link_pos_w)
    q0 = _row(obj.data.root_link_quat_w)
    rel0 = _rel(ph, qh, p0)
    try:
        w0 = inner._finger_width()
    except Exception:  # noqa: BLE001
        w0 = None
    peak = {"v": 0.0, "w": 0.0, "slip": 0.0}

    def sample():
        v, w = body_vel(obj)
        peak["v"] = max(peak["v"], math.hypot(*v))
        peak["w"] = max(peak["w"], math.hypot(*w))
        a, b = _hand_pose(inner)
        if a is not None:
            peak["slip"] = max(peak["slip"], math.dist(_rel(a, b, _row(obj.data.root_link_pos_w)), rel0))

    others = [s_ for s_ in (getattr(sc, "lays", {}) or {}) if s_ != st]
    dest = others[0] if others else None
    with Writers({n: obj}) as W, Substeps(inner, sample):
        if dest:
            g = inner.goto(world, dest)
            out.update(goto_to=dest, goto_ok=bool(getattr(g, "ok", True)), goto_code=getattr(g, "code", None))
        hold_steps(inner, steps_for(inner, hold_s))
    ph1, qh1 = _hand_pose(inner)
    p1 = _row(obj.data.root_link_pos_w)
    q1 = _row(obj.data.root_link_quat_w)
    rel1 = _rel(ph1, qh1, p1)
    try:
        w1 = inner._finger_width()
    except Exception:  # noqa: BLE001
        w1 = None
    out.update(slip_mm=_r(1e3 * math.dist(rel0, rel1), 2), peak_slip_mm=_r(1e3 * peak["slip"], 2),
               rot_in_hand_deg=_r(_angle_between(q0, q1) - _angle_between(qh, qh1), 2) if qh1 else None,
               peak_v_mm_s=_r(1e3 * peak["v"], 1), peak_w_deg_s=_r(math.degrees(peak["w"]), 1), held_end=bool(inner.held(n)),
               finger_w0_mm=None if w0 is None else _r(1e3 * w0, 2), finger_w1_mm=None if w1 is None else _r(1e3 * w1, 2),
               obj_z_end=_r(p1[2] - o0[2], 4), writers=W.rows(), wall_s=_r(time.time() - t0, 1))
    return out


# ------------------------------------------------------------------------------------------------ what turns a free joint (diagnosis)
def spin_probe(inner, articulation: str, joint: str, body: str, seconds: float = 3.0, variant: str = "as_is") -> dict:
    """Diagnosis of a joint that turns by itself with a body on its link (rv10 rotation_joint + crude_108).  Reports the joint's
    drive (stiffness, damping, friction, targets), the fixed joints that tie `body` to anything (prim, body0, body1, enabled), the body's
    centre of mass off the joint axis and the gravity torque about the axis, the colliders of other things overlapping the body's
    colliders now, and a per-substep trace (q, dq, the body's spin).  variant: 'as_is'; 'hold' = the joint's velocity target 0 with
    damping 1e3 for the trace (a stopped motor that holds); 'no_gravity_torque' is not offered (read-out only).  Test-only: the
    damping is put back after the trace."""
    import torch
    from pxr import Gf, Usd, UsdPhysics

    arts, ro = articulations(inner), rigid_objects(inner)
    art, obj = arts[articulation], ro.get(body)
    i = _jid(art, joint)
    if i is None or obj is None:
        return {"error": f"no joint {joint} on {articulation} or no body {body}"}
    o0 = env_origin(inner)
    out = {"articulation": articulation, "joint": joint, "body": body, "variant": variant}
    d = art.data
    for k, names in (("stiffness", ("joint_stiffness",)), ("damping", ("joint_damping",)), ("friction", ("joint_friction_coeff", "joint_friction")),
                     ("armature", ("joint_armature",)), ("pos_target", ("joint_pos_target",)), ("vel_target", ("joint_vel_target",)),
                     ("effort_limit", ("joint_effort_limits", "joint_effort_limit")), ("vel_limit", ("joint_vel_limits", "joint_velocity_limits"))):
        for nm in names:
            v = getattr(d, nm, None)
            if v is not None:
                try:
                    out[k] = _r(_row(v)[i], 6)
                    break
                except Exception:  # noqa: BLE001
                    pass
    jp = _joint_prims(inner, art).get(joint)
    stage = jp.GetStage() if jp is not None else None
    if jp is not None:
        rj = UsdPhysics.RevoluteJoint(jp)
        ax = str(rj.GetAxisAttr().Get() or "X") if rj else "X"
        b1 = [str(t) for t in UsdPhysics.Joint(jp).GetBody1Rel().GetTargets()]
        b0 = [str(t) for t in UsdPhysics.Joint(jp).GetBody0Rel().GetTargets()]
        lp1 = UsdPhysics.Joint(jp).GetLocalPos1Attr().Get() or Gf.Vec3f(0, 0, 0)
        lr1 = UsdPhysics.Joint(jp).GetLocalRot1Attr().Get() or Gf.Quatf(1, 0, 0, 0)
        out.update(joint_prim=str(jp.GetPath()), body0=b0, body1=b1, axis=ax)
        child = b1[0].rsplit("/", 1)[-1] if b1 else None
        names = list(art.body_names)
        if child in names:
            bi = names.index(child)
            pl = [float(c) for c in _t(d.body_link_pos_w)[0, bi]]
            ql = [float(c) for c in _t(d.body_link_quat_w)[0, bi]]
            im = lr1.GetImaginary()
            qj = (float(im[0]), float(im[1]), float(im[2]), float(lr1.GetReal()))
            u = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}[ax]
            a_w = _qrot(ql, _qrot(qj, u))
            p_axis = [pl[k] + _qrot(ql, tuple(float(c) for c in lp1))[k] for k in range(3)]
            pb = _row(obj.data.root_link_pos_w)
            qb = _row(obj.data.root_link_quat_w)
            try:
                com_b = _row(obj.data.body_com_pos_b) if getattr(obj.data, "body_com_pos_b", None) is not None else (0.0, 0.0, 0.0)
                com_b = com_b[:3] if len(com_b) >= 3 else (0.0, 0.0, 0.0)
            except Exception:  # noqa: BLE001
                com_b = (0.0, 0.0, 0.0)
            com = [pb[k] + _qrot(qb, tuple(float(c) for c in com_b))[k] for k in range(3)]
            r = [com[k] - p_axis[k] for k in range(3)]
            along = sum(r[k] * a_w[k] for k in range(3))
            perp = [r[k] - along * a_w[k] for k in range(3)]
            try:
                m = float(_row(obj.data.default_mass)[0]) if getattr(obj.data, "default_mass", None) is not None else None
            except Exception:  # noqa: BLE001
                m = None
            tau = None
            if m:
                F = (0.0, 0.0, -9.81 * m)
                cr = (perp[1] * F[2] - perp[2] * F[1], perp[2] * F[0] - perp[0] * F[2], perp[0] * F[1] - perp[1] * F[0])
                tau = sum(cr[k] * a_w[k] for k in range(3))
            out.update(child_link=child, axis_w=[_r(c, 4) for c in a_w], com_off_axis_mm=_r(1e3 * math.sqrt(sum(c * c for c in perp)), 2),
                       body_mass_kg=m, gravity_torque_Nm=None if tau is None else _r(tau, 5))
    # fixed joints that tie the body to anything
    ties = []
    bprim = str(obj.cfg.prim_path).replace("env_.*", "env_0")
    if stage is not None:
        for p in stage.Traverse():
            if not p.IsA(UsdPhysics.Joint) or p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint):
                continue
            j = UsdPhysics.Joint(p)
            t0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            t1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            if any(t.startswith(bprim) for t in t0 + t1):
                ties.append({"prim": str(p.GetPath()), "type": p.GetTypeName(), "body0": t0, "body1": t1,
                             "enabled": bool(j.GetJointEnabledAttr().Get()) if j.GetJointEnabledAttr() else None,
                             "excl_art": bool(j.GetExcludeFromArticulationAttr().Get()) if j.GetExcludeFromArticulationAttr() else None})
    out["ties"] = ties
    # other colliders overlapping the body's colliders now
    try:
        geo = Geo.get(inner)
        cols = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(bprim)) if p.HasAPI(UsdPhysics.CollisionAPI)]
        out["overlaps"] = sorted({o for _c, o in _overlaps(cols, bprim)})[:40]
        del geo
    except Exception as exc:  # noqa: BLE001
        out["overlaps_error"] = f"{type(exc).__name__}: {exc}"[:200]
    # trace
    dev = _t(d.joint_pos).device
    ids = torch.arange(1, device=dev)
    damp0 = None
    if variant == "hold":
        try:
            damp0 = float(_row(d.joint_damping)[i])
            with torch.inference_mode(), own_writes():
                art.write_joint_damping_to_sim(torch.tensor([[1000.0]], device=dev), joint_ids=[i], env_ids=ids)
                art.set_joint_velocity_target(torch.tensor([[0.0]], device=dev), joint_ids=[i], env_ids=ids)
        except Exception as exc:  # noqa: BLE001
            out["hold_error"] = f"{type(exc).__name__}: {exc}"[:200]
    tr = []

    def sample():
        try:
            vt = _row(d.joint_vel_target)[i]
        except Exception:  # noqa: BLE001
            vt = None
        w = body_vel(obj)[1]
        tr.append((_r(joint_pos(art)[i], 5), _r(_row(d.joint_vel)[i], 4), None if vt is None else _r(vt, 4), _r(math.degrees(math.hypot(*w)), 1)))

    q_0 = joint_pos(art)[i]
    _p0, qb0 = body_pose(obj, o0)
    with Substeps(inner, sample):
        hold_steps(inner, steps_for(inner, seconds))
    _p1, qb1 = body_pose(obj, o0)
    if damp0 is not None:
        with torch.inference_mode(), own_writes():
            art.write_joint_damping_to_sim(torch.tensor([[damp0]], device=dev), joint_ids=[i], env_ids=ids)
    qs = [t[0] for t in tr]
    out.update(q0=_r(q_0, 5), q_end=_r(joint_pos(art)[i], 5), q_min=min(qs) if qs else None, q_max=max(qs) if qs else None,
               body_turned_deg=_r(_angle_between(qb0, qb1), 2), max_body_w_deg_s=max((t[3] for t in tr), default=None),
               vel_targets=sorted({t[2] for t in tr if t[2] is not None})[:8], trace_every_10=tr[::10][:40], substeps=len(tr))
    return out
