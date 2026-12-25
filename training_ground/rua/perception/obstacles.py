"""B4: OBSTACLE BOXES for move plan "joint", from what the robot may know: the lab MAP and its own EYES.

The joint planner (host primitives._move_planned -> Matterix motion_plan) avoids ONLY the boxes a move passes (<= 24, action frame).
Round 3 / real-eye / door-press failures were mostly reaches into geometry the caller never passed (hood frame, shelf boards, sash,
cabinet edges).  This tool returns those boxes, ready to paste into move.obstacles:

    vision.obstacles(obs, target_xyz=None, margin_m=0.20, keep_radius_m=0.06, max_boxes=24, cameras=("scene", "wrist"))
      -> {"boxes": [{center, size, yaw_deg, name}, ...]   (action frame; paste as move["obstacles"])
          "sources": {name: source}, "details": [...], "region": {...}, "parts": {...}, "depth": {...}, "dropped": [...], "notes": [...]}

Two sources:
  1. FIXED geometry from the static place map (`obstacles` section, built offline by place_map_build.obstacles_section from the
     lab layout's fixed prims and their collision shapes: bench blocks, cabinet carcass panels and shelf boards, hood walls / top /
     work surface / front fascia, instrument housings, stands, fixed racks).  Openings stay open because every panel is its own box.
     Moving links (doors, sash, lids, keys, knobs) are NOT in the map.
  2. MOVABLE things from the DEPTH images of the cameras in obs (both by default):
     * instrument parts with a catalogue model (place map `instruments`, rua.perception.parts) whose travel volume meets the query
       region - the fume-hood sash first of all - are placed where part_state READS them in depth (value; a slide read with low
       confidence is swept over its near-best range; an unseen part is left out and named in `notes`);
     * every other depth point inside the region that is not explained by a map box (within EXPLAINED_M), by a part box, by the
       robot itself (forward kinematics of obs['joints'] + the hand around obs['tcp']), by what the hand holds (obs['tcp']['holding'])
       or by the KEEP-OUT column around the target (the thing to be picked / the spot to place at) is clustered (VOXEL_M voxels,
       connected) into boxes: bottles, racks, open doors, anything standing near the path.  A cluster seen from one side is thickened
       away from the camera to MIN_THICK_M and grown down to the map surface under it.
Query region: the axis-aligned box around the present TCP, the target and the arm's present joint origins, + margin_m.  Map boxes are
clipped to it (a 4.5 m bench becomes the piece near the arm).  Boxes that cover the goal (a small box around target_xyz) are trimmed
so the goal stays free.  More than max_boxes: boxes inside another box are dropped, then the ones farthest from the start -> target
line and from the arm (the list says which).

Honesty (checked by rua/perception/tests/test_obstacles.py): inputs are ONLY the static place map, the camera dicts of obs (rgb unused,
depth, K, T_w2c), obs['base']['T_world_base'], obs['tcp'] and obs['joints'] (proprioception).  Imports: math, time, numpy and
rua.perception.parts (also map + depth only).  Never: simulator poses, the pose packet, joint values of instruments, truth replies.
The truth-mode twin (TruthObstacles, plumbing only) swaps source 2 for the truth scene graph the way the other truth-mode tools do.
"""
from __future__ import annotations

import math
import time

import numpy as np

CATEGORY = "obstacles"
MAX_BOXES = 24                 # rua.api.PLAN_OBSTACLES_MAX
SANITY_M = 3.0                 # rua.api.PLAN_OBSTACLE_SANITY_M
MARGIN_M = 0.20
ELBOW_RISE_M = 0.40            # the region also holds the point this far above the middle of the reach (where the elbow passes)
KEEP_RADIUS_M = 0.06           # goal keep-out half width (static boxes) / column radius (depth points)
KEEP_BELOW_M = 0.02            # the goal keep-out reaches this far below target_xyz (static boxes)
KEEP_COLUMN_M = 0.30           # depth points within keep_radius of the target's vertical line, +- this in z, are the target's
EXPLAINED_M = 0.02             # a depth point this close to a map box is the map's
PART_EXPLAINED_M = 0.03
VOXEL_M = 0.03
MIN_CLUSTER_PTS = 25
PAD_M = 0.01
MIN_THICK_M = 0.05
PART_BAND_M = 0.30
SUPPORT_GAP_M = 0.12
DEPTH_STRIDE = 2
BASE_BOX_M = ([-0.24, -0.14, -0.06], [0.12, 0.14, 0.20])   # Panda link0 + its mounting, action frame
ROBOT_R_M = 0.13               # capsule radius around the arm's joint-origin chain (Panda links ~0.06-0.09, joint housings to ~0.12)
HAND_HALF_M = (0.06, 0.13)     # hand + long fingers around the TCP: half widths across / along the finger-closing axis
HAND_UP_M, HAND_DOWN_M = 0.28, 0.03
HELD_R_M, HELD_DOWN_M = 0.08, 0.30
CONTAIN_TOL_M = 0.005
# Franka Panda (public DH, modified convention; same as the frozen reach.py) - the robot's own kinematics, proprioception only
DH_A = (0.0, 0.0, 0.0, 0.0825, -0.0825, 0.0, 0.088)
DH_D = (0.333, 0.0, 0.316, 0.0, 0.384, 0.0, 0.0)
DH_AL = (0.0, -math.pi / 2, math.pi / 2, math.pi / 2, -math.pi / 2, math.pi / 2, math.pi / 2)
FLANGE_M = 0.107


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def _Rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def arm_points(q):
    """Base-frame origins of the base, the 7 DH frames and the flange for 7 joint angles (the robot's own FK)."""
    T = np.eye(4)
    out = [T[:3, 3].copy()]
    for i in range(7):
        ct, st, ca, sa = math.cos(q[i]), math.sin(q[i]), math.cos(DH_AL[i]), math.sin(DH_AL[i])
        Ti = np.array([[ct, -st, 0, DH_A[i]], [st * ca, ct * ca, -sa, -DH_D[i] * sa], [st * sa, ct * sa, ca, DH_D[i] * ca], [0, 0, 0, 1]])
        T = T @ Ti
        out.append(T[:3, 3].copy())
    out.append((T @ np.array([0.0, 0.0, FLANGE_M, 1.0]))[:3])
    return np.array(out)


def qmat(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab[None, :]), axis=1)


class Boxes:
    """n yaw boxes in one frame: c (n,3), h half sizes (n,3), yaw (n) rad; meta: list of dicts (name, source, ...)."""

    def __init__(self, c=None, h=None, yaw=None, meta=None):
        self.c = np.zeros((0, 3)) if c is None else np.asarray(c, float).reshape(-1, 3)
        self.h = np.zeros((0, 3)) if h is None else np.asarray(h, float).reshape(-1, 3)
        self.yaw = np.zeros(0) if yaw is None else np.asarray(yaw, float).reshape(-1)
        self.meta = list(meta or [])

    def __len__(self):
        return self.c.shape[0]

    def take(self, idx):
        idx = list(idx)
        return Boxes(self.c[idx], self.h[idx], self.yaw[idx], [self.meta[i] for i in idx])

    def extend(self, o):
        return Boxes(np.r_[self.c, o.c], np.r_[self.h, o.h], np.r_[self.yaw, o.yaw], self.meta + o.meta)

    def local(self, P):
        """(n, m, 3) coordinates of m points in each box's frame."""
        d = P[None, :, :] - self.c[:, None, :]
        cs, sn = np.cos(self.yaw)[:, None], np.sin(self.yaw)[:, None]
        return np.stack([cs * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + cs * d[..., 1], d[..., 2]], -1)

    def dist(self, P):
        """(n, m) distance of m points to each box (0 inside)."""
        if not len(self) or not len(P):
            return np.zeros((len(self), len(P)))
        q = np.abs(self.local(P)) - self.h[:, None, :]
        return np.linalg.norm(np.maximum(q, 0.0), axis=2)

    def inside(self, P, tol):
        """(m) bool: point within tol of any box."""
        out = np.zeros(len(P), bool)
        for i in range(0, len(self), 64):          # chunks: memory (64 boxes x m points)
            q = np.abs(self.take(range(i, min(i + 64, len(self)))).local(P)) - self.h[i:i + 64, None, :]
            out |= (q <= tol).all(2).any(0)
        return out

    def clip(self, lo, hi):
        """Each box intersected with the axis-aligned region [lo, hi] (conservative: the region's bounds in the box frame).  -> Boxes
        of the non-empty ones, meta gains 'clipped'."""
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        L = self.local(corners)                   # (n, 8, 3)
        llo, lhi = np.maximum(-self.h, L.min(1)), np.minimum(self.h, L.max(1))
        keep = (lhi - llo > 1e-4).all(1)
        mid = (llo + lhi) / 2
        cs, sn = np.cos(self.yaw), np.sin(self.yaw)
        c = self.c + np.stack([cs * mid[:, 0] - sn * mid[:, 1], sn * mid[:, 0] + cs * mid[:, 1], mid[:, 2]], 1)
        h = (lhi - llo) / 2
        meta = [dict(m, clipped=bool((np.abs(h[i] - self.h[i]) > 1e-4).any())) for i, m in enumerate(self.meta)]
        return Boxes(c, h, self.yaw, meta).take(np.nonzero(keep)[0])

    def corners(self, i):
        R = _Rz(self.yaw[i])
        sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return self.c[i] + (sg * self.h[i]) @ R.T


def _yaw_box_of_points(P, yaw):
    R = _Rz(yaw)
    L = P @ R
    lo, hi = L.min(0), L.max(0)
    return R @ ((lo + hi) / 2), (hi - lo) / 2


def _trim(c, h, yaw, klo, khi):
    """Box (c, h, yaw) minus the axis-aligned keep-out [klo, khi]: the largest of the 6 slabs left after a cut along one box axis
    (the keep-out's bounds in the box frame).  -> (c, h) or None (nothing left), or the box itself when they do not meet."""
    R = _Rz(yaw)
    corners = np.array([[x, y, z] for x in (klo[0], khi[0]) for y in (klo[1], khi[1]) for z in (klo[2], khi[2])])
    L = (corners - c) @ R
    a, b = L.min(0), L.max(0)
    if (b <= -h).any() or (a >= h).any():
        return c, h
    best = None
    for k in range(3):
        for lo_k, hi_k in ((-h[k], min(h[k], a[k])), (max(-h[k], b[k]), h[k])):
            if hi_k - lo_k <= 1e-3:
                continue
            lo, hi = -h.copy(), h.copy()
            lo[k], hi[k] = lo_k, hi_k
            v = float(np.prod(hi - lo))
            if best is None or v > best[0]:
                best = (v, lo, hi)
    if best is None:
        return None
    _, lo, hi = best
    return c + R @ ((lo + hi) / 2), (hi - lo) / 2


def _components(keys):
    """Connected components (26-neighbour) of integer voxel keys (m, 3) -> labels (m)."""
    idx = {tuple(k): i for i, k in enumerate(map(tuple, keys))}
    lab = -np.ones(len(keys), int)
    nb = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    cur = 0
    for i, k in enumerate(map(tuple, keys)):
        if lab[i] >= 0:
            continue
        stack = [i]
        lab[i] = cur
        while stack:
            j = stack.pop()
            kj = keys[j]
            for d in nb:
                n = idx.get((kj[0] + d[0], kj[1] + d[1], kj[2] + d[2]))
                if n is not None and lab[n] < 0:
                    lab[n] = cur
                    stack.append(n)
        cur += 1
    return lab


class ObstacleLocator:
    """Per-episode obstacles tool.  place_map: the scene's place map (needs its `obstacles` section); parts: the episode's
    rua.perception.parts.PartLocator (or None: no part reading)."""

    def __init__(self, place_map, parts=None):
        sec = (place_map or {}).get("obstacles") or {}
        rows, meta = [], []
        for item, v in (sec.get("items") or {}).items():
            short = item.replace("Articulations_Equipment_", "").replace("StaticCarcass_Articulations_Storage_", "").replace(
                "Articulations_", "").replace("RigidObjects_", "").replace("SolidColliders_solid_", "")
            for k, b in enumerate(v.get("boxes") or []):
                rows.append(b)
                meta.append({"item": item, "short": short, "k": k, "kind": v.get("kind"), "source": "map", "src": v.get("source")})
        a = np.asarray(rows, float).reshape(-1, 7)
        self.world = Boxes(a[:, :3], np.abs(a[:, 3:6]) / 2, np.radians(a[:, 6]), meta)
        self.parts = parts
        self.available = len(self.world) > 0

    # ---- frames -------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _base(T_world_base):
        T = np.asarray(T_world_base, float).reshape(4, 4)
        return T, np.linalg.inv(T), math.atan2(T[1, 0], T[0, 0])

    def static_in_base(self, T_world_base):
        T, Ti, yb = self._base(T_world_base)
        c = self.world.c @ Ti[:3, :3].T + Ti[:3, 3]
        return Boxes(c, self.world.h, self.world.yaw - yb, self.world.meta)

    # ---- the robot itself -------------------------------------------------------------------------------------------------
    @staticmethod
    def robot_mask(P, q, tcp_xyz, tcp_quat, holding, opening):
        """Depth points the robot explains: capsules along its joint-origin chain (FK of q), the hand + fingers box around the
        TCP, and (holding) a column under the fingertips for the held object.  -> (robot (m), held (m))."""
        rob = np.zeros(len(P), bool)
        if q is not None:
            pts = arm_points(q)
            for a, b in zip(pts[:-1], pts[1:]):
                rob |= _seg_dist(P, a, b) < ROBOT_R_M
        lo, hi = np.asarray(BASE_BOX_M[0]), np.asarray(BASE_BOX_M[1])   # the base casting (link0 reaches back past the axis)
        rob |= ((P >= lo) & (P <= hi)).all(1)
        held = np.zeros(len(P), bool)
        if tcp_xyz is not None:
            t = np.asarray(tcp_xyz, float)
            R = qmat(tcp_quat) if tcp_quat is not None else np.diag([1.0, -1.0, -1.0])
            L = (P - t) @ R                       # TCP frame: z along the fingers (out of the hand), y the closing axis
            rob |= (np.abs(L[:, 0]) < HAND_HALF_M[0]) & (np.abs(L[:, 1]) < HAND_HALF_M[1]) & (L[:, 2] > -HAND_UP_M) & (L[:, 2] < HAND_DOWN_M)
            if holding:
                r = np.hypot(L[:, 0], L[:, 1])
                held = (r < max(HELD_R_M, 0.5 * float(opening or 0.0) + 0.03)) & (L[:, 2] > -0.05) & (L[:, 2] < HELD_DOWN_M)
                held |= (np.abs(P[:, 0] - t[0]) < HELD_R_M) & (np.abs(P[:, 1] - t[1]) < HELD_R_M) & (P[:, 2] < t[2] + 0.05) & (P[:, 2] > t[2] - HELD_DOWN_M)
        return rob, held

    # ---- depth --------------------------------------------------------------------------------------------------------------
    @staticmethod
    def points(camera, stride=DEPTH_STRIDE):
        """Depth pixels of a camera dict -> (points in the action frame (m, 3), camera centre (3))."""
        D = camera.get("depth")
        if D is None:
            return None, None
        D = np.asarray(D)[::stride, ::stride]
        H, W = D.shape[:2]
        K = np.asarray(camera["K"], float)
        T = np.asarray(camera["T_w2c"], float).reshape(4, 4)
        vv, uu = np.mgrid[0:H, 0:W]
        z = D.astype(float) / 1000.0
        ok = z > 0.05
        u, v, z = (uu[ok] * stride + 0.5), (vv[ok] * stride + 0.5), z[ok]
        pc = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
        Rc, tc = T[:3, :3], T[:3, 3]
        return (pc - tc) @ Rc, -Rc.T @ tc

    # ---- parts (sash, doors, lids) ------------------------------------------------------------------------------------------
    def part_boxes(self, T_world_base, cameras, lo, hi, notes):
        """Instrument parts whose travel volume meets the region, placed where depth reads them (module doc)."""
        out, rep = Boxes(), {}
        if self.parts is None:
            return out, rep
        for iid, e in self.parts.inst.items():
            for pname, row in (e.get("parts") or {}).items():
                name = f"{iid}:{pname}"
                A, b, _ = self.parts._asset_to_base(iid, T_world_base)
                lo_t, hi_t = float(row.get("lower") or 0.0), float(row.get("upper") or 0.0)
                P = []
                for v in (lo_t, hi_t, 0.5 * (lo_t + hi_t)):
                    M, t, piv = self.parts._part_motion(row, v)
                    c, R, h = self.parts._boxes(row["leaf_boxes"], M, t, piv)
                    P.append(self.parts._corners(c @ A.T + b, np.einsum("ij,njk->nik", A, R), h).reshape(-1, 3))
                P = np.concatenate(P)
                if (P.max(0) < lo).any() or (P.min(0) > hi).any():
                    continue
                best = None
                for cn, cam in sorted((cameras or {}).items(), key=lambda kv: kv[0] != "scene"):
                    if cam.get("depth") is None:
                        continue
                    if best is not None and best[0][0] == 2:
                        break                     # read with high confidence in the scene camera: the wrist is not asked
                    try:
                        s = self.parts.part_state(name, dict(cam, name=cn), T_world_base)
                    except (KeyError, ValueError) as exc:
                        notes.append("part %s: %s" % (name, exc))
                        continue
                    rank = {"high": 2, "low": 1}.get(s.get("confidence"), 0)
                    key = (rank, int(s.get("n_support_px") or 0))
                    if best is None or key > best[0]:
                        best = (key, cn, s)
                if best is None or best[0][0] == 0:
                    rep[name] = {"used": False, "confidence": "unseen" if best is None else best[2].get("confidence"),
                                 "why": "no camera with depth sees it" if best is None else "unseen in depth"}
                    notes.append("%s: its present position is NOT seen in depth, so it is NOT in the boxes (look with the wrist "
                                 "camera, or treat its whole travel as blocked)" % name)
                    continue
                _, cn, s = best
                prism = row["type"] == "prismatic"
                vals = [float(s["value"])]
                if s["confidence"] == "low" and prism and s.get("near_best_range"):
                    vals = [float(x) for x in s["near_best_range"]]
                P = []
                for v in vals:
                    M, t, piv = self.parts._part_motion(row, v)
                    c, R, h = self.parts._boxes(row["leaf_boxes"], M, t, piv)
                    P.append(self.parts._corners(c @ A.T + b, np.einsum("ij,njk->nik", A, R), h).reshape(-1, 3))
                P = np.concatenate(P)
                big = max(row["leaf_boxes"], key=lambda q: q["h"][0] * q["h"][1] * q["h"][2])
                ax = A @ np.asarray(big["R"], float)          # the leaf's own axes in the base frame
                k = int(np.argmax([math.hypot(ax[0, j], ax[1, j]) * (1 - abs(ax[2, j])) for j in range(3)]))
                yaw = math.atan2(ax[1, k], ax[0, k])
                zlo, zhi = float(P[:, 2].min()), float(P[:, 2].max())
                nb = 3 if zhi - zlo > PART_BAND_M else 1  # a tall leaf on a tilted track (the sash): stacked boxes, not one thick slab
                edges = np.linspace(zlo, zhi, nb + 1)
                for bi in range(nb):
                    Pb = self._band_points(row, vals, A, b, edges[bi], edges[bi + 1])
                    if Pb is None:
                        continue
                    c, h = _yaw_box_of_points(Pb, yaw)
                    if nb > 1:                    # the band's full height (the samples are a grid; no gap between bands)
                        c[2], h[2] = (edges[bi] + edges[bi + 1]) / 2, (edges[bi + 1] - edges[bi]) / 2
                    out = out.extend(Boxes([c], [h], [yaw], [{"item": name, "short": name, "kind": "part", "source": "part",
                                                             "src": "catalogue part placed at the value read from the %s camera's depth "
                                                                    "(%s, confidence %s%s)%s" % (cn, _r(vals, 3), s["confidence"],
                                                                                              ", swept over the near-best range" if len(vals) > 1 else "",
                                                                                              "" if nb == 1 else "; band %d of %d" % (bi + 1, nb))}]))
                rep[name] = {"used": True, "camera": cn, "value": s.get("value"), "confidence": s["confidence"],
                             "near_best_range": s.get("near_best_range"), "values_boxed": _r(vals, 4), "pose_source": s.get("pose_source")}
        return out, rep

    def _band_points(self, row, vals, A, b, z0, z1, n=11):
        """Surface samples of the part's leaf boxes (at the values) in the base frame whose z lies in [z0, z1]; None if none."""
        g = np.linspace(-1.0, 1.0, n)
        G = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        G = G[(np.abs(G) == 1.0).any(1)]
        out = []
        for v in vals:
            M, t, piv = self.parts._part_motion(row, v)
            c, R, h = self.parts._boxes(row["leaf_boxes"], M, t, piv)
            c, R = c @ A.T + b, np.einsum("ij,njk->nik", A, R)
            out.append((c[:, None, :] + np.einsum("nij,nmj->nmi", R, G[None, :, :] * h[:, None, :])).reshape(-1, 3))
        P = np.concatenate(out)
        P = P[(P[:, 2] >= z0 - 1e-6) & (P[:, 2] <= z1 + 1e-6)]
        return P if len(P) else None

    # ---- the tool ----------------------------------------------------------------------------------------------------------
    def obstacles(self, obs, target_xyz=None, margin_m=MARGIN_M, keep_radius_m=KEEP_RADIUS_M, max_boxes=MAX_BOXES,
                  cameras=("scene", "wrist"), use_depth=True, use_parts=True):
        """Boxes for move plan "joint" around the reach from the present TCP to target_xyz (module doc).  obs: the step's obs (uses
        cameras, tcp, base.T_world_base, joints)."""
        t0 = time.monotonic()
        notes = []
        T_wb = obs["base"]["T_world_base"]
        tcp = obs.get("tcp") or {}
        p0 = np.asarray(tcp.get("xyz"), float)
        p1 = p0 if target_xyz is None else np.asarray(target_xyz, float).reshape(3)
        jq = (obs.get("joints") or {}).get("q")
        q = None if jq is None else [float(x) for x in list(jq)[:7]]
        arm = arm_points(q) if q is not None else np.zeros((0, 3))
        # the arm's envelope on the way: its base, the shoulder, and a point ABOVE the middle of the reach (the elbow rises there)
        env = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, DH_D[0]], (p0 + p1) / 2 + [0.0, 0.0, ELBOW_RISE_M]])
        key = np.r_[p0[None], p1[None], arm, env]
        lo, hi = key.min(0) - float(margin_m), key.max(0) + float(margin_m)
        kr = float(keep_radius_m)
        klo, khi = p1 - [kr, kr, KEEP_BELOW_M], p1 + [kr, kr, kr]
        cams = {n: c for n, c in (obs.get("cameras") or {}).items() if n in tuple(cameras or ())}
        if not self.available:
            notes.append("this scene's map has no obstacles section: only depth boxes")
        stat_full = self.static_in_base(T_wb)
        near = stat_full.clip(lo - 0.05, hi + 0.05)          # map boxes near the region (unclipped copies used to explain depth)
        near_full = stat_full.take([i for i, m in enumerate(stat_full.meta) if (m["item"], m["k"]) in
                                    {(x["item"], x["k"]) for x in near.meta}])
        stat = stat_full.clip(lo, hi)
        parts_b, parts_rep = (self.part_boxes(T_wb, cams, lo, hi, notes) if (use_parts and use_depth) else (Boxes(), {}))
        depth_rep, dep = {}, Boxes()
        if use_depth:
            dep, depth_rep = self._depth_boxes(obs, cams, lo, hi, p1, kr, near_full, parts_b, q, notes)
        # goal keep-out: trim map / part / depth boxes that cover the goal
        allb = stat.extend(parts_b).extend(dep)
        cs, hs, keep, trimmed = [], [], [], 0
        for i in range(len(allb)):
            r = _trim(allb.c[i], allb.h[i], allb.yaw[i], klo, khi)
            if r is None:
                allb.meta[i]["dropped"] = "inside the goal keep-out"
                continue
            if not np.allclose(r[1], allb.h[i]):
                trimmed += 1
                allb.meta[i]["trimmed"] = True
            cs.append(r[0])
            hs.append(r[1])
            keep.append(i)
        allb = Boxes(np.array(cs).reshape(-1, 3), np.array(hs).reshape(-1, 3), allb.yaw[keep], [allb.meta[i] for i in keep])
        allb.h = np.maximum(allb.h, 0.001)
        sel, dropped = self._select(allb, p0, p1, arm, int(max_boxes))
        boxes, sources, details = [], {}, []
        used = set()
        for i in sel:
            m = allb.meta[i]
            base = {"map": "map:" + m["short"], "part": "part:" + m["short"], "depth": "seen:" + m["short"]}[m["source"]]
            nm = base[:56]
            j = 2
            while nm in used:
                nm = (base[:52] + "#%d" % j)
                j += 1
            used.add(nm)
            boxes.append({"center": _r(allb.c[i]), "size": _r(np.minimum(2 * allb.h[i], SANITY_M)),
                          "yaw_deg": round(((math.degrees(allb.yaw[i]) + 180.0) % 360.0) - 180.0, 2), "name": nm})
            sources[nm] = m["src"]
            details.append({"name": nm, "source": m["source"], "item": m["item"], "clipped": m.get("clipped", False),
                            "trimmed": m.get("trimmed", False), "dist_to_path_m": m.get("dist")})
        return {"boxes": boxes, "n": len(boxes), "sources": sources, "details": details,
                "counts": {"map": sum(1 for d in details if d["source"] == "map"), "part": sum(1 for d in details if d["source"] == "part"),
                           "depth": sum(1 for d in details if d["source"] == "depth"), "candidates": len(allb), "trimmed_at_goal": trimmed},
                "region": {"min": _r(lo), "max": _r(hi), "goal_keepout": {"min": _r(klo), "max": _r(khi)}},
                "parts": parts_rep, "depth": depth_rep, "dropped": dropped[:30], "notes": notes,
                "frame": "action frame (robot base at the time of the call)", "ms": round((time.monotonic() - t0) * 1e3, 1),
                "use": "paste result['boxes'] as move['obstacles'] with plan 'joint'"}

    def _depth_boxes(self, obs, cams, lo, hi, p1, kr, near_full, parts_b, q, notes):
        rep, P_all, C_all = {}, [], []
        tcp = obs.get("tcp") or {}
        for cn, cam in cams.items():
            P, C = self.points(cam)
            if P is None:
                rep[cn] = {"depth": None}
                continue
            r = {"n_px": int(len(P))}
            m = (P >= lo).all(1) & (P <= hi).all(1)
            P = P[m]
            r["in_region"] = int(len(P))
            ex = near_full.inside(P, EXPLAINED_M) if len(near_full) else np.zeros(len(P), bool)
            r["explained_by_map"] = int(ex.sum())
            if len(parts_b):
                pe = parts_b.inside(P, PART_EXPLAINED_M) & ~ex
                r["explained_by_parts"] = int(pe.sum())
                ex |= pe
            rob, held = self.robot_mask(P, q, tcp.get("xyz"), tcp.get("quat_xyzw"), bool(tcp.get("holding")), tcp.get("gripper_opening_m"))
            r["robot"] = int((rob & ~ex).sum())
            r["held"] = int((held & ~ex & ~rob).sum())
            ko = (np.hypot(P[:, 0] - p1[0], P[:, 1] - p1[1]) < kr) & (np.abs(P[:, 2] - p1[2]) < KEEP_COLUMN_M)
            r["target_keepout"] = int((ko & ~ex & ~rob & ~held).sum())
            left = ~(ex | rob | held | ko)
            r["unexplained"] = int(left.sum())
            P_all.append(P[left])
            C_all.append(np.repeat(C[None], int(left.sum()), 0))
            rep[cn] = r
        if not P_all or not sum(len(p) for p in P_all):
            return Boxes(), rep
        P = np.concatenate(P_all)
        C = np.concatenate(C_all)
        keys = np.floor(P / VOXEL_M).astype(int)
        uk, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        lab_v = _components(uk)
        lab = lab_v[inv]
        out = Boxes()
        tops = near_full
        k = 0
        for L in np.unique(lab):
            sel = lab == L
            if sel.sum() < MIN_CLUSTER_PTS:
                continue
            Q = P[sel]
            xy = Q[:, :2] - Q[:, :2].mean(0)
            w, V = np.linalg.eigh(xy.T @ xy / max(len(xy), 1))
            yaw = math.atan2(V[1, 1], V[0, 1])
            c, h = _yaw_box_of_points(Q, yaw)
            h = h + PAD_M
            R = _Rz(yaw)
            view = c - C[sel].mean(0)
            view[2] = 0.0
            vl = R.T @ (view / (np.linalg.norm(view) or 1.0))
            j = int(np.argmax(np.abs(vl[:2])))
            if 2 * h[j] < MIN_THICK_M:              # seen from one side: grow away from the camera
                grow = MIN_THICK_M / 2 - h[j]
                c = c + R[:, j] * np.sign(vl[j]) * grow
                h[j] = MIN_THICK_M / 2
            bot = c[2] - h[2]
            if len(tops):                          # stand it on the map surface under it (the part hidden behind its front)
                top = tops.c[:, 2] + tops.h[:, 2]
                under = (np.abs(tops.local(np.array([c]))[:, 0, :2]) <= tops.h[:, :2]).all(1) & (top <= bot + 0.005) & (top >= bot - SUPPORT_GAP_M)
                if under.any():
                    t = float(top[under].max())
                    c[2] = (t + c[2] + h[2]) / 2
                    h[2] = (c[2] - t)
            k += 1
            out = out.extend(Boxes([c], [h], [yaw], [{"item": "cluster_%d" % k, "short": "cluster_%d" % k, "kind": "depth",
                                                    "source": "depth", "n_points": int(sel.sum()),
                                                    "src": "depth points (%d) not explained by the map, the robot or the target, "
                                                           "clustered (%.0f mm voxels)" % (int(sel.sum()), VOXEL_M * 1e3)}]))
        return out, rep

    @staticmethod
    def _select(B, p0, p1, arm, nmax):
        """Order by distance to the start -> target segment and the arm; drop boxes inside another one; keep nmax."""
        if not len(B):
            return [], []
        seg = p0[None] + np.linspace(0.0, 1.0, 21)[:, None] * (p1 - p0)[None]
        ref = np.r_[seg, arm] if len(arm) else seg
        d = B.dist(ref).min(1)
        for i, m in enumerate(B.meta):
            m["dist"] = round(float(d[i]), 3)
        order = sorted(range(len(B)), key=lambda i: (B.meta[i]["source"] != "part", d[i]))
        kept, dropped = [], []
        for i in order:
            inner = False
            Ci = B.corners(i)
            for j in kept:
                if (np.abs(B.take([j]).local(Ci)[0]) <= B.h[j] + CONTAIN_TOL_M).all():
                    inner = True
                    break
            if inner:
                dropped.append({"name": B.meta[i]["short"], "why": "inside another box", "dist_m": round(float(d[i]), 3)})
                continue
            if len(kept) >= nmax:
                dropped.append({"name": B.meta[i]["short"], "why": "over the %d-box cap (farther from the path than every kept box)" % nmax,
                                "dist_m": round(float(d[i]), 3), "source": B.meta[i]["source"]})
                continue
            kept.append(i)
        return kept, dropped

    def tools(self):
        return {"obstacles": self.obstacles}


class TruthObstacles(ObstacleLocator):
    """Truth-mode twin (PLUMBING ONLY, flagged): the same map boxes; source 2 is the truth scene graph (objects queried by the
    ledger's container ids, both cameras) instead of depth clusters, and a slide part's value from its truth link point projected
    on the catalogue axis.  vision: the truth Perception; ids: container ids (text world)."""

    flagged = True

    def __init__(self, place_map, vision, ids=(), parts=None):
        super().__init__(place_map, parts=parts)
        self.vision, self.ids = vision, list(ids)

    def obstacles(self, obs, target_xyz=None, margin_m=MARGIN_M, keep_radius_m=KEEP_RADIUS_M, max_boxes=MAX_BOXES,
                  cameras=("scene", "wrist"), use_depth=False, use_parts=False):
        out = super().obstacles(obs, target_xyz, margin_m, keep_radius_m, max_boxes, cameras, use_depth=False, use_parts=False)
        out["perception_mode"], out["flagged"] = "truth", True
        out["notes"].append("truth mode: containers from the simulator's scene graph (plumbing only); moving instrument parts are "
                            "not boxed in truth mode")
        p1 = np.asarray(obs["tcp"]["xyz"] if target_xyz is None else target_xyz, float)
        objs = {}
        for cn in cameras or ():
            cam = (obs.get("cameras") or {}).get(cn)
            if cam is None or not self.ids:
                continue
            self.vision.start_window()
            g = self.vision.get_scene_graph(cam.get("rgb"), cam.get("depth"), cam["K"], cam["T_w2c"], list(self.ids))
            for o in g.get("objects") or []:
                objs.setdefault(str(o.get("id")), o)
        lo, hi = np.asarray(out["region"]["min"]), np.asarray(out["region"]["max"])
        add = []
        for oid, o in objs.items():
            c, e = np.asarray(o["xyz"], float), np.asarray(o["extent"], float)
            if not e.any() or (c + e / 2 < lo).any() or (c - e / 2 > hi).any():
                continue
            if math.hypot(c[0] - p1[0], c[1] - p1[1]) < float(keep_radius_m):
                continue                              # the target itself
            add.append((float(np.linalg.norm(c - p1)), oid, c, e))
        for _, oid, c, e in sorted(add)[: max(0, int(max_boxes) - out["n"])]:
            nm = ("truth:" + oid)[:56]
            out["boxes"].append({"center": _r(c), "size": _r(np.maximum(e, 0.002) + 2 * PAD_M), "yaw_deg": 0.0, "name": nm})
            out["sources"][nm] = "truth scene graph (simulator pose + collision extent)"
        out["n"] = len(out["boxes"])
        return out
