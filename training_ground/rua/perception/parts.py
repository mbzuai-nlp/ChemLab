"""B4 (door / press round 1206_2200): eyes for FIXED INSTRUMENT PARTS in detector mode - door / drawer / lid / sash / cover
handles and panel keys - the way a person finds them: the instrument is a known PRODUCT standing at a known place, so where its handle
or a key sits on it is product geometry; how far a door is open now is LOOKED AT (depth image), never read from the simulator.

  vision.part_xyz("<instrument>:<part>", T_world_base, at=None)
        product geometry of a moving part placed by the instrument's pose: handle centre (at the given travel value, and at both
        ends of the travel), handle size, joint kind (slide / hinge), travel range, the axis (slide: direction the part moves as the
        value grows; hinge: hinge axis + a point on it), the handle's motion direction there, the leaf's outward face normal.
  vision.part_state("<instrument>:<part>", camera, T_world_base)
        the part's CURRENT travel value read from the camera's depth image: the part's known boxes are swept through its travel and
        each candidate value is scored against the depth pixels (support = depth inside the predicted leaf's boxes and not on
        the instrument's fixed body; contradiction = depth
        seen BEHIND where the leaf would be, i.e. free space where the leaf would stand).  -> value, the range of values the depth
        does not contradict, confidence (high / low / unseen), pixel counts, the handle at the read value.
  vision.key_xyz("<instrument>:<key>", T_world_base, camera=None)
        a panel key's face centre, press axis (into the panel) = - face normal, footprint size, travel, kind, nearest other key.

Instrument pose: the place map's layout pose (static, the prior) or, when a camera with depth is given (part_state; key_xyz /
part_xyz with camera=...), refined in position by fitting the instrument's never-moving body boxes to the depth points
(point-to-plane least squares, translation only, axes the view does not constrain kept at the prior; refused when < 150 points,
shift > 50 mm or the residual not clearly lower than with the map pose).  Every reply names `pose_source` ('static_map' | 'depth_fit').

Inputs, and ONLY these (checked by rua/perception/tests/test_parts.py): the place map's `instruments` section (built offline by
place_map_build.py from the frozen product models + the stage's layout pose of the instrument), the camera dict the caller passes
(depth, K, T_w2c) and proprioception (T_world_base).  Imports: json-free numpy only.  Never: simulator link poses, joint values,
held flags, checker fields, the pose packet.
"""
from __future__ import annotations

import math

import numpy as np

CATEGORY = "parts"
SUPPORT_TOL_M = 0.015          # a depth point inside the predicted leaf's boxes (+- this) supports that travel value
SEE_THROUGH_M = 0.030          # a depth point this far BEHIND the predicted leaf's boxes contradicts it
MAX_PX = 9000
BODY_TOL_M = 0.005             # a depth point this close to / inside the instrument's fixed body boxes is the body's
MIN_SUPPORT_PX = 25
FIT_MIN_PX = 150
FIT_BAND_M = 0.03
FIT_MAX_SHIFT_M = 0.05
FIT_GAIN = 0.75               # a refit is kept only when it lowers the depth residual RMS to <= 75 % of the map pose's


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def _Rz(yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot(axis, ang):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _split(name):
    s = str(name)
    if ":" not in s:
        raise ValueError("name must be '<instrument>:<part or key>', got %r" % s)
    i, p = s.split(":", 1)
    return i, p


class PartLocator:
    def __init__(self, place_map, vision=None):
        self.inst = {k: v for k, v in ((place_map or {}).get("instruments") or {}).items()
                     if isinstance(v, dict) and not k.startswith("_") and "error" not in v}
        self.vision = vision
        self.refined = {}                 # iid -> {"shift_w": [3], ...} of the last accepted depth fit

    # ---- poses -----------------------------------------------------------------------------------------------------------
    def _inst(self, iid):
        e = self.inst.get(iid)
        if e is None:
            raise KeyError("no instrument %r in this scene's map (instruments: %s)" % (iid, sorted(self.inst)))
        return e

    def _pose_w(self, iid):
        """(origin_w, R_w, source) - the layout pose, shifted by the last accepted depth fit of this episode."""
        e = self._inst(iid)
        o = np.asarray(e["origin_xyz"], float)
        f = self.refined.get(iid)
        if f is not None:
            return o + np.asarray(f["shift_w"], float), _Rz(e["yaw_deg"]), "depth_fit"
        return o, _Rz(e["yaw_deg"]), "static_map"

    @staticmethod
    def _boxes(rows, M=np.eye(3), t=np.zeros(3), pivot=None):
        """asset boxes -> arrays (c (n,3), R (n,3,3), h (n,3)) after p -> pivot + M (p - pivot) + t (pivot None: M p + t)."""
        c = np.array([b["c"] for b in rows], float)
        R = np.array([b["R"] for b in rows], float)
        h = np.array([b["h"] for b in rows], float)
        if pivot is not None:
            c = (c - pivot) @ M.T + pivot + t
        else:
            c = c @ M.T + t
        return c, np.einsum("ij,njk->nik", M, R), h

    def _part_motion(self, part_row, v):
        """(M, t, pivot) of the part at travel value v (asset frame)."""
        a = np.asarray(part_row["axis"], float)
        if part_row["type"] == "prismatic":
            return np.eye(3), a * float(v), None
        return _rot(a, float(v)), np.zeros(3), np.asarray(part_row["axis_point"], float)

    def _to_base(self, T_world_base):
        T = np.asarray(T_world_base, float).reshape(4, 4)
        Ti = np.linalg.inv(T)
        return Ti[:3, :3], Ti[:3, 3]

    def _asset_to_base(self, iid, T_world_base):
        o, Rw, src = self._pose_w(iid)
        Rb, tb = self._to_base(T_world_base)
        return Rb @ Rw, Rb @ o + tb, src          # p_base = A p_asset + b

    # ---- camera -----------------------------------------------------------------------------------------------------------
    @staticmethod
    def _rays(camera, roi_pts_base, max_px=MAX_PX):
        """Depth pixels inside the image box of roi_pts_base (action frame) -> (C (3), d (M,3) with cam-z = 1, z (M)) or None."""
        depth = camera.get("depth")
        if depth is None:
            return None
        D = np.asarray(depth)
        H, W = D.shape[:2]
        K = np.asarray(camera["K"], float)
        T = np.asarray(camera["T_w2c"], float).reshape(4, 4)
        Rc, tc = T[:3, :3], T[:3, 3]
        pc = roi_pts_base @ Rc.T + tc
        front = pc[:, 2] > 0.05
        if not front.any():
            return None
        uv = pc[front, :2] / pc[front, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
        u0, v0 = np.floor(uv.min(0)).astype(int) - 8
        u1, v1 = np.ceil(uv.max(0)).astype(int) + 8
        if not front.all():                       # some corners behind the camera: the box may span the whole image
            u0, v0, u1, v1 = 0, 0, W - 1, H - 1
        u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, W - 1), min(v1, H - 1)
        if u1 <= u0 or v1 <= v0:
            return None
        vv, uu = np.mgrid[v0:v1 + 1, u0:u1 + 1]
        z = D[v0:v1 + 1, u0:u1 + 1].astype(float) / 1000.0
        ok = z > 0.05
        uu, vv, z = uu[ok], vv[ok], z[ok]
        if z.size == 0:
            return None
        if z.size > max_px:
            k = np.linspace(0, z.size - 1, max_px).astype(int)
            uu, vv, z = uu[k], vv[k], z[k]
        dc = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(z)], 1)
        C = -Rc.T @ tc
        return C, dc @ Rc, z                      # d_base = Rc^T d_cam (rows)

    @staticmethod
    def _corners(c, R, h):
        """(n, 8, 3) corners of n boxes."""
        sg = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        return c[:, None, :] + np.einsum("nij,nkj->nki", R, sg[None, :, :] * h[:, None, :])

    @staticmethod
    def _hits(C, d, c, R, h, z, tol):
        """Rays C + t d (t in cam-z units) against the boxes, observed depth z: -> (hit_any, inside, far) where inside = the observed
        surface lies inside some box's entry..exit interval (+- tol: a thick catalogue box holds a thinner real surface) and far =
        the exit of the first box the ray enters."""
        first = np.full(d.shape[0], np.inf)
        far = np.full(d.shape[0], np.inf)
        inside = np.zeros(d.shape[0], bool)
        for i in range(c.shape[0]):
            o = R[i].T @ (C - c[i])
            dl = d @ R[i]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-h[i] - o) / dl
                t2 = (h[i] - o) / dl
            tmin = np.nanmax(np.minimum(t1, t2), 1)
            tmax = np.nanmin(np.maximum(t1, t2), 1)
            hit = (tmax >= tmin) & (tmax > 0.05)
            te = np.where(hit, np.maximum(tmin, 0.05), np.inf)
            inside |= hit & (z >= te - tol) & (z <= tmax + tol)
            nearer = te < first
            far = np.where(nearer, tmax, far)
            first = np.minimum(first, te)
        return np.isfinite(first), inside, far

    # ---- instrument pose from depth -----------------------------------------------------------------------------------------
    def refine_pose(self, iid, camera, T_world_base):
        """Fit the instrument's never-moving body boxes to the depth points (translation only).  Accepted fits are kept for this
        episode (later replies say pose_source 'depth_fit').  -> {accepted, shift_m, n_points, rms_before_m, rms_after_m, why}"""
        e = self._inst(iid)
        self.refined.pop(iid, None)
        A, b, _ = self._asset_to_base(iid, T_world_base)
        c, R, h = self._boxes(e["body_boxes"], A, b)
        corners = self._corners(c, R, h).reshape(-1, 3)
        rays = self._rays(camera, corners, max_px=6000)
        if rays is None:
            return {"accepted": False, "why": "instrument not in this camera's view (or no depth)"}
        C, d, z = rays
        P = C + d * z[:, None]
        t = np.zeros(3)
        rms0 = None
        info = None
        for it in range(4):
            dist, nrm = self._sdf(P, c + t, R, h)
            keep = np.abs(dist) < FIT_BAND_M
            n = int(keep.sum())
            if n < FIT_MIN_PX:
                return {"accepted": False, "why": "only %d depth points near the instrument's body" % n, "n_points": n}
            r = dist[keep]
            rms = float(np.sqrt(np.mean(r ** 2)))
            if rms0 is None:
                rms0 = rms
            N = nrm[keep]
            w = np.minimum(1.0, 0.01 / np.maximum(np.abs(r), 1e-6))
            H_ = (N * w[:, None]).T @ N
            g = (N * w[:, None]).T @ r
            ev, V = np.linalg.eigh(H_)
            step = np.zeros(3)
            for k in range(3):                      # only along directions the view constrains (else the prior stays)
                if ev[k] > 0.05 * ev[-1] and ev[k] > 5.0:
                    step += V[:, k] * (V[:, k] @ g) / ev[k]
            t = t + step
            info = ev
        dist, _ = self._sdf(P, c + t, R, h)
        keep = np.abs(dist) < FIT_BAND_M
        rms1 = float(np.sqrt(np.mean(dist[keep] ** 2))) if keep.any() else None
        shift = float(np.linalg.norm(t))
        out = {"n_points": int(keep.sum()), "shift_m": round(shift, 4), "rms_before_m": round(rms0, 4),
               "rms_after_m": None if rms1 is None else round(rms1, 4),
               "constrained_axes": int(sum(1 for k in range(3) if info[k] > 0.05 * info[-1] and info[k] > 5.0))}
        if shift > FIT_MAX_SHIFT_M or rms1 is None or rms1 > FIT_GAIN * rms0 or keep.sum() < FIT_MIN_PX:
            out.update(accepted=False, why="fit refused (shift > %.0f mm, too few points, or the residual not below %.0f %% of the map "
                                           "pose's): the map pose is kept" % (FIT_MAX_SHIFT_M * 1e3, FIT_GAIN * 100))
            return out
        Rb, _ = self._to_base(T_world_base)
        self.refined[iid] = {"shift_w": (Rb.T @ t).tolist()}
        out.update(accepted=True, shift_world=_r(Rb.T @ t))
        return out

    @staticmethod
    def _sdf(P, c, R, h):
        """Signed distance of points to the nearest box (n boxes) and the outward normal of that box's nearest face (base frame)."""
        best = np.full(P.shape[0], np.inf)
        nb = np.zeros_like(P)
        for i in range(c.shape[0]):
            pl = (P - c[i]) @ R[i]
            q = np.abs(pl) - h[i]
            out = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            ins = np.minimum(q.max(1), 0.0)
            sd = out + ins
            k = np.argmax(q, 1)                      # the face nearest to / most outside along
            nl = np.zeros_like(pl)
            nl[np.arange(len(k)), k] = np.sign(pl[np.arange(len(k)), k])
            better = np.abs(sd) < np.abs(best)
            best = np.where(better, sd, best)
            nb = np.where(better[:, None], nl @ R[i].T, nb)
        return best, nb

    # ---- tools ------------------------------------------------------------------------------------------------------------
    def _part(self, part):
        iid, p = _split(part)
        e = self._inst(iid)
        row = (e.get("parts") or {}).get(p)
        if row is None:
            raise KeyError("instrument %s has no moving part %r in the catalogue model (parts: %s)" % (iid, p, sorted(e.get("parts") or {})))
        return iid, p, e, row

    def _handle_at(self, row, v, A, b):
        M, t, piv = self._part_motion(row, v)
        hb = row.get("handle") or row["leaf_boxes"][0]
        c, R, h = self._boxes([hb], M, t, piv)
        return A @ c[0] + b, A @ R[0], h[0]

    def part_xyz(self, part, T_world_base, at=None, camera=None):
        """Product geometry of a moving part (module doc).  at = a travel value (default: both ends only)."""
        iid, p, e, row = self._part(part)
        fit = self.refine_pose(iid, camera, T_world_base) if camera is not None else None
        A, b, src = self._asset_to_base(iid, T_world_base)
        lo, hi = float(row.get("lower") or 0.0), float(row.get("upper") or 0.0)
        hinge = row["type"] != "prismatic"
        ax = A @ np.asarray(row["axis"], float)
        out = {"part": str(part), "kind": "hinge" if hinge else "slide", "unit": "rad" if hinge else "m", "travel": [round(lo, 4), round(hi, 4)],
               "axis": _r(ax / (np.linalg.norm(ax) or 1.0)),
               "handle_size_m": _r(2 * np.asarray((row.get("handle") or row["leaf_boxes"][0])["h"])),
               "handle_found_as": (row.get("handle") or {}).get("how", "the part's first box (no handle box)"),
               "handle_at_lower": _r(self._handle_at(row, lo, A, b)[0]), "handle_at_upper": _r(self._handle_at(row, hi, A, b)[0]),
               "pose_source": src, "source": "product geometry (catalogue model of %s) placed at the instrument's %s pose"
                                             % (iid, "depth-fitted" if src == "depth_fit" else "layout (map)")}
        if hinge:
            out["hinge_point"] = _r(A @ np.asarray(row["axis_point"], float) + b)
        if fit is not None:
            out["pose_fit"] = fit
        if at is not None:
            v = float(at)
            hc, HR, hh = self._handle_at(row, v, A, b)
            out["at"] = round(v, 4)
            out["handle_xyz"] = _r(hc)
            eps = 1e-3 if not hinge else 1e-2
            h2 = self._handle_at(row, v + eps, A, b)[0]
            md = (h2 - hc) / eps
            out["handle_motion_dir"] = _r(md / (np.linalg.norm(md) or 1.0))
            out["handle_motion_per_unit_m"] = round(float(np.linalg.norm(md)), 4)
            M, t, piv = self._part_motion(row, v)
            lc, LR, lh = self._boxes([max(row["leaf_boxes"], key=lambda q: q["h"][0] * q["h"][1] * q["h"][2])], M, t, piv)
            k = int(np.argmin(lh[0]))
            n = A @ LR[0][:, k]
            if n @ (A @ lc[0] + b - (A @ np.asarray(e.get("centre_asset") or [0.0, 0.0, 0.5], float) + b)) < 0:
                n = -n
            out["leaf_outward_normal"] = _r(n)
        return out

    def part_state(self, part, camera, T_world_base, n_coarse=41):
        """The part's travel value now, from the depth image of `camera` (module doc)."""
        iid, p, e, row = self._part(part)
        fit = self.refine_pose(iid, camera, T_world_base)
        A, b, src = self._asset_to_base(iid, T_world_base)
        lo, hi = float(row.get("lower") or 0.0), float(row.get("upper") or 0.0)
        grid = np.linspace(lo, hi, n_coarse)
        sweep = []
        for v in grid[:: max(1, n_coarse // 8)].tolist() + [hi]:
            M, t, piv = self._part_motion(row, v)
            c, R, h = self._boxes(row["leaf_boxes"], M, t, piv)
            c = c @ A.T + b
            R = np.einsum("ij,njk->nik", A, R)
            sweep.append(self._corners(c, R, h))
        rays = self._rays(camera, np.concatenate([s.reshape(-1, 3) for s in sweep]))
        base = {"part": str(part), "camera": camera.get("name"), "unit": "rad" if row["type"] != "prismatic" else "m",
                "travel": [round(lo, 4), round(hi, 4)], "pose_source": src, "pose_fit": fit,
                "source": "depth image: the part's catalogue boxes swept through its travel, scored against the depth pixels"}
        if rays is None:
            return dict(base, value=None, confidence="unseen", reason="the part's travel volume is not in this camera's view (or no depth)")
        C, d, z = rays
        cb, Rb, hb = self._boxes(e["body_boxes"], A, b)       # pixels the fixed body explains are no evidence for the part
        body = self._sdf(C + d * z[:, None], cb, Rb, hb)[0] < BODY_TOL_M

        def score(vals):
            out = []
            for v in vals:
                M, t, piv = self._part_motion(row, v)
                c, R, h = self._boxes(row["leaf_boxes"], M, t, piv)
                c = c @ A.T + b
                R = np.einsum("ij,njk->nik", A, R)
                hit, inside, far = self._hits(C, d, c, R, h, z, SUPPORT_TOL_M)
                sup = int((inside & ~body).sum())
                con = int((hit & ~inside & (z > far + SEE_THROUGH_M)).sum())
                out.append((sup - con, sup, con))
            return out

        s = score(grid)
        k = int(np.argmax([q[0] for q in s]))
        step = (hi - lo) / (n_coarse - 1) if n_coarse > 1 else 0.0
        fine = np.clip(np.linspace(grid[k] - step, grid[k] + step, 11), lo, hi)
        sf = score(fine)
        kf = int(np.argmax([q[0] for q in sf]))
        best, sup, con = sf[kf]
        v = float(fine[kf])
        tol = max(5, 0.03 * max(best, 0))
        ok = [g for g, q in zip(list(grid) + list(fine), s + sf) if q[0] >= best - tol]
        clean = [g for g, q in zip(grid, s) if q[2] <= max(3, 0.02 * q[1])]
        rng = [round(float(min(ok)), 4), round(float(max(ok)), 4)] if ok else None
        width = (rng[1] - rng[0]) if rng else hi - lo
        conf = "unseen" if sup < MIN_SUPPORT_PX else ("high" if width <= 0.1 * (hi - lo) + 1e-9 and sup >= 60 else "low")
        hc = self._handle_at(row, v, A, b)[0]
        return dict(base, value=None if conf == "unseen" else round(v, 4), best_guess=round(v, 4), confidence=conf,
                    near_best_range=rng, not_contradicted_range=[round(float(min(clean)), 4), round(float(max(clean)), 4)] if clean else None,
                    n_support_px=sup, n_contradict_px=con, n_px=int(z.size),
                    handle_xyz=_r(hc) if conf != "unseen" else None)

    def key_xyz(self, key, T_world_base, camera=None):
        """A panel key's face centre and press axis (module doc)."""
        iid, k = _split(key)
        e = self._inst(iid)
        t = (e.get("keys") or {}).get(k)
        if t is None:
            raise KeyError("instrument %s has no panel key %r in its panel map (keys: %s)" % (iid, k, sorted(e.get("keys") or {})))
        fit = self.refine_pose(iid, camera, T_world_base) if camera is not None else None
        A, b, src = self._asset_to_base(iid, T_world_base)
        p = A @ np.asarray(t["point"], float) + b
        ax = A @ np.asarray(t["axis"], float)
        ax = ax / (np.linalg.norm(ax) or 1.0)
        fp = None
        if t.get("lo") is not None:
            ext = np.abs(np.asarray(t["hi"], float) - np.asarray(t["lo"], float))
            i = int(np.argmax(np.abs(t["axis"])))
            fp = _r([ext[j] for j in range(3) if j != i])
        near = None
        for k2, t2 in (e.get("keys") or {}).items():
            if k2 == k or k2.split("@")[0] == k.split("@")[0]:
                continue
            dd = float(np.linalg.norm(np.asarray(t2["point"], float) - np.asarray(t["point"], float)))
            if near is None or dd < near[1]:
                near = (k2, dd)
        out = {"key": str(key), "xyz": _r(p), "press_axis": _r(ax), "face_normal": _r(-ax), "footprint_m": fp,
               "travel_m": t.get("travel_m"), "kind": {"joint": "key (moves along the press axis)", "rocker": "one half of a rocker switch",
                                                       "zone": "touch zone (does not move)"}.get(t.get("kind"), t.get("kind")),
               "nearest_other_key": None if near is None else {"key": "%s:%s" % (iid, near[0]), "dist_m": round(near[1], 4)},
               "pose_source": src, "source": "panel map of the product (face centre, press axis, footprint) placed at the instrument's %s pose"
                                             % ("depth-fitted" if src == "depth_fit" else "layout (map)")}
        if fit is not None:
            out["pose_fit"] = fit
        return out

    def names(self):
        return {iid: {"parts": sorted(e.get("parts") or {}), "keys": sorted(e.get("keys") or {})} for iid, e in self.inst.items()}

    def tools(self):
        return {"part_xyz": self.part_xyz, "part_state": self.part_state, "key_xyz": self.key_xyz}
