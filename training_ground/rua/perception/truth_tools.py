"""12-07 (part A of round 1207_1747): TRUTH-VALUED twins of the detector-mode place / holder / part tools.  PLUMBING ONLY, flagged.

Why: in truth perception the model had scene_graph only; the place tools (place_xyz / where_is / bind_object / note_picked /
note_released) and the part tools (part_xyz / part_state / key_xyz) existed only in detector mode, so a truth-eye control run of
door / press scored BELOW real eyes (round 1206_2200: 9/14 vs 12/14) purely for lack of handle / key positions.  These twins have the
SAME names, arguments and reply keys as rua.perception.places.PlaceBinder / rua.perception.parts.PartLocator; their numbers come from
the simulator:

  place_xyz / where_is / note_picked / note_released   unchanged (the lab MAP and the text world's ledger are not perception: the
                                                        detector-mode tools return exactly the same; PlaceBinder's code is reused)
  bind_object(id, camera, T_world_base, tcp_xyz=None)  the container's simulator pose from the truth scene graph of that camera
                                                        (vision.get_scene_graph, one budgeted vision call; bodies inside the camera's
                                                        view, no occlusion): detected True -> xyz = its centre as it lies (12-12 EF-1;
                                                        upright: base + half the catalogue height), dist_m from the map point;
                                                        not in view -> detected False, xyz = the map point (as the detector's fallback)
  part_xyz / key_xyz                                    the place map's product geometry (the same catalogue model the detector tools
                                                        use) placed at the instrument's SIMULATOR root position (truth scene graph,
                                                        no frustum filter) and the map's yaw; pose_source 'truth'
  part_state(part, camera, T_world_base)                value = the simulator's joint value (the host's /rua/truth oracle reply; only
                                                        joint_value / limits of that one joint are read), 'unseen' (value None) when the
                                                        part's handle is outside that camera's view - the same view rule the truth scene
                                                        graph applies; pixel counts None.  12-13 (S8): with noise on, value_sigma = the
                                                        noise's 1-sigma, near_best_range = +- 1 sigma, not_contradicted_range = +- 2 sigma,
                                                        confidence by the detector's rule on that range (noise off: sigma 0, 'high')
  part_xyz (S10)                                 + handle_box_axes (each extent with its direction), handle_proud_m and
                                                        handle_gap_behind_m (the handle's stand-off from the leaf)

Every reply carries perception_mode 'truth', flagged True.  Rows stay perception_mode 'truth' (rua.rows marks them plumbing).

Honesty: this module is made ONLY by rua.xh.env.make_vision for perception mode 'truth' with the switch on (RUA_TRUTH_TOOLS=1 or the
react / session flag --truth-tools); TruthPlaceBinder refuses a vision whose mode is not 'truth'; no detector-mode module imports it
(test rua/perception/tests/test_truth_tools.py).

Optional noise (OFF by default; RUA_TRUTH_NOISE=detector or --truth-noise detector) imitates the MEASURED detector errors so a truth run
can stand in for real eyes in a controlled way.  Numbers (and where they were measured) in NOISE_DETECTOR below.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from rua.perception.parts import PartLocator, _r, _split
from rua.perception.places import PlaceBinder, _T, _apply

CATEGORY_IDENTITY, CATEGORY_PARTS = "identity", "parts"

# Detector errors measured on recorded / live UE5 frames (424 px), used to size the optional noise.  A 2-D isotropic Gaussian with
# per-axis sigma s has a radial median of 1.177 s and a radial p90 of 2.146 s; a 1-D Gaussian has |err| median 0.674 s.
NOISE_DETECTOR = {
    # bind_object x-y error of a DETECTED bottle (z is support + half the catalogue height in both modes: no z noise).
    #   scene 424: median 13.5 mm, p90 26.8 mm (n 19)   -> s = 13.5 / 1.177 = 11.5 mm (p90 fit 12.5 mm)
    #   wrist 424: median  4.0 mm, p90  7.1 mm (n 23)   -> s =  4.0 / 1.177 =  3.4 mm (p90 fit 3.3 mm)
    #   source: rua/results/1205_1525/perception_ue5/identity.json  cached tables 'scene 424 / bottle', 'wrist 424 / bottle'
    "bind_xy_sigma_m": {"scene": 0.0115, "wrist": 0.0034},
    # bind_object miss rate (detected False -> the map point, as the detector's fallback): bottles scene 1/20, wrist 7/30
    #   (same file; tubes in racks were never detected, 0/5 and 0/15, so for tubes this is optimistic)
    "bind_miss_p": {"scene": 0.05, "wrist": 0.23},
    # part_state value error where the part was seen (rua/results/1206_2200/summary.json part_tools_measured.part_state.by_type):
    #   prismatic (fume-hood sash, n 9): |err| median 3.32 mm, max 3.38 mm  -> s = 3.32 / 0.674 = 4.9 mm
    #   revolute (oven door, n 5):       |err| median 0.0181 rad, max 0.0361 rad -> s = 0.0181 / 0.674 = 0.027 rad
    "part_value_sigma": {"prismatic": 0.0049, "revolute": 0.027},
    # part_state 'unseen' rate beyond the view rule: 0 (the measured 290/304 unseen were parts outside the start views, which the
    #   view rule already reproduces; no in-view miss rate was measured)
    "part_unseen_p": 0.0,
    # key / handle geometry: the map pose vs the simulator root pose was <= 0.07 mm (keys n 132, handles n 28) and no depth refit
    #   was accepted (0/48), so part_xyz / key_xyz get no noise
    "pose_sigma_m": 0.0,
}
NOISE_PRESETS = {"none": None, "detector": NOISE_DETECTOR}


def noise_preset(name):
    if name in (None, "", "0", "off"):
        return None
    if name not in NOISE_PRESETS:
        raise ValueError("truth noise preset %r unknown (have %s)" % (name, sorted(NOISE_PRESETS)))
    return NOISE_PRESETS[name]


def _seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


def _cam_name(camera):
    return str((camera or {}).get("name") or "scene")


def _in_view(camera, p_action):
    """p (action frame) projects inside the camera image, in front of it.  Size from the image, else from the centred principal point."""
    K = np.asarray(camera["K"], float)
    T = np.asarray(camera["T_w2c"], float).reshape(-1, 4)[:3]
    pc = T[:, :3] @ np.asarray(p_action, float) + T[:, 3]
    if pc[2] <= 0.02:
        return False
    img = camera.get("rgb") if camera.get("rgb") is not None else camera.get("depth")
    if img is not None:
        h, w = np.asarray(img).shape[:2]
    else:
        w, h = 2.0 * K[0, 2], 2.0 * K[1, 2]
    u = K[0, 0] * pc[0] / pc[2] + K[0, 2]
    v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
    return bool(0 <= u <= w and 0 <= v <= h)


def noise_label(sigma: float, unit: str) -> dict:
    """12-13 (S8): what a truth reading's noise is, stated with the reading: value_sigma = the 1-sigma of the added Gaussian error (0 =
    the simulator's value as it is).  Pure."""
    s = float(sigma or 0.0)
    if s <= 0:
        return {"value_sigma": 0.0, "noise": "none: the simulator's value"}
    return {"value_sigma": round(s, 4),
            "noise": "the value carries a random Gaussian error of 1-sigma %.4f %s (the size measured for the depth detector); "
                     "near_best_range = value +- 1 sigma, not_contradicted_range = value +- 2 sigma (cut to the travel)" % (s, unit)}


def noisy_ranges(v: float, sigma: float, lo: float, hi: float):
    """-> (near_best_range = v +- 1 sigma, not_contradicted_range = v +- 2 sigma, both cut to the travel; confidence by the detector's
    own rule (parts.PartLocator.part_state): 'high' when the near-best range is at most a tenth of the travel, else 'low').  Pure."""
    a, b = min(lo, hi), max(lo, hi)
    s = max(0.0, float(sigma or 0.0))

    def rng(k):
        return [round(float(max(a, v - k * s)), 4), round(float(min(b, v + k * s)), 4)]
    near = rng(1.0)
    conf = "high" if (near[1] - near[0]) <= 0.1 * (b - a) + 1e-9 else "low"
    return near, rng(2.0), conf


def box_axes(R, half, frame=None) -> list:
    """12-13: a box's extents WITH their directions: [{size_m, axis}] - size along each of the box's own axes (the columns of R, unit),
    in the frame R is given in (frame: a 3 x 3 rotation applied to the axes first, e.g. world -> action frame).  Pure."""
    R = np.asarray(R, float)
    if frame is not None:
        R = np.asarray(frame, float) @ R
    out = []
    for i in range(3):
        a = R[:, i] / (np.linalg.norm(R[:, i]) or 1.0)
        out.append({"size_m": round(2.0 * float(half[i]), 4), "axis": _r(a, 3)})
    return out


def thickness_along(R, half, n) -> float:
    """Full size of a box (axes = columns of R, half sizes) along the unit direction n.  Pure."""
    R = np.asarray(R, float)
    n = np.asarray(n, float)
    return float(2.0 * sum(float(half[i]) * abs(float(R[:, i] @ n)) for i in range(3)))


def handle_standoff(hc, HR, hh, lc, LR, lh, centre):
    """12-13: how a handle box stands on its leaf (the leaf's largest box; its thinnest axis = the leaf's normal, turned away from the
    instrument's centre).  -> {leaf_normal, proud_m (how far the handle's outer face stands beyond the leaf's outer face), gap_behind_m
    (the free space between the leaf's outer face and the handle's back face: > 0 = a gap behind the handle, <= 0 = it sits on / in the
    leaf)}; None when the handle box is the leaf's box itself.  Pure."""
    hc, lc = np.asarray(hc, float), np.asarray(lc, float)
    HR, LR = np.asarray(HR, float), np.asarray(LR, float)
    if np.allclose(hc, lc, atol=1e-6) and np.allclose(np.sort(np.asarray(hh, float)), np.sort(np.asarray(lh, float)), atol=1e-6):
        return None
    k = int(np.argmin(np.asarray(lh, float)))
    n = LR[:, k] / (np.linalg.norm(LR[:, k]) or 1.0)
    if float((lc - np.asarray(centre, float)) @ n) < 0:
        n = -n
    thick = thickness_along(HR, hh, n)
    outer = float((hc - lc) @ n) + thick / 2.0
    proud = outer - float(lh[k])
    return {"leaf_normal": _r(n, 3), "proud_m": round(proud, 4), "gap_behind_m": round(proud - thick, 4)}


class TruthPartLocator(PartLocator):
    """PartLocator geometry at the SIMULATOR's instrument position; part_state from the simulator's joint value.
    source(queries, oracle) -> the host's raw truth reply (camera null: no frustum filter)."""

    mode, flagged = "truth", True

    def __init__(self, place_map, source, noise=None, rng=None):
        super().__init__(place_map, vision=None)
        self.source, self.noise = source, noise
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._root = {}
        self._T_world_base = None

    def refine_pose(self, iid, camera, T_world_base):           # never used: the pose is the simulator's
        return None

    def _pose_w(self, iid):
        e = self._inst(iid)
        if iid not in self._root:
            self._root[iid] = None
            T = self._T_world_base
            rep = self.source([iid], False) or {}
            for o in rep.get("objects") or []:
                if str(o.get("id")) == iid and o.get("xyz") is not None and T is not None:
                    self._root[iid] = _apply(_T(T)[0], o["xyz"])
                    break
        o = self._root[iid]
        if o is None:
            raise KeyError("instrument %r is not in the simulator's scene graph" % iid)
        sig = float((self.noise or {}).get("pose_sigma_m") or 0.0)
        if sig > 0:
            o = o + self.rng.normal(0.0, sig, 3)
        from rua.perception.parts import _Rz
        return np.asarray(o, float), _Rz(e["yaw_deg"]), "truth"

    def _asset_to_base(self, iid, T_world_base):
        self._T_world_base = T_world_base
        return super()._asset_to_base(iid, T_world_base)

    @staticmethod
    def _source_words(out):
        out["source"] = out.get("source", "").replace("depth-fitted", "simulator").replace("layout (map)", "simulator")
        out["perception_mode"], out["flagged"] = "truth", True
        return out

    def part_xyz(self, part, T_world_base, at=None, camera=None):
        out = self._source_words(super().part_xyz(part, T_world_base, at=at, camera=None))
        try:
            out.update(self._handle_geometry(part, T_world_base, at))
        except Exception as exc:  # noqa: BLE001 - the added geometry is an aid; the reply stands without it
            out["handle_box_note"] = "handle box axes not available: %s" % type(exc).__name__
        return out

    def _handle_geometry(self, part, T_world_base, at=None) -> dict:
        """12-13 (S10): handle_size_m has no axes.  handle_box_axes = the handle box's three extents each with its direction (action frame,
        unit; at the travel value `at`, else at the lower end); handle_proud_m / handle_gap_behind_m = how far the handle stands out of the
        leaf's outer face and the free space behind it (handle_standoff)."""
        iid, p, e, row = self._part(part)
        A, b, _src = self._asset_to_base(iid, T_world_base)
        v = float(at) if at is not None else float(row.get("lower") or 0.0)
        hc, HR, hh = self._handle_at(row, v, A, b)
        out = {"handle_box_axes": box_axes(HR, hh), "handle_box_at": round(v, 4),
               "handle_box_frame": "action frame; size_m along the unit axis (the box's own axes)"}
        M, t, piv = self._part_motion(row, v)
        lc, LR, lh = self._boxes([max(row["leaf_boxes"], key=lambda q: q["h"][0] * q["h"][1] * q["h"][2])], M, t, piv)
        centre = A @ np.asarray(e.get("centre_asset") or [0.0, 0.0, 0.5], float) + b
        st = handle_standoff(hc, HR, hh, A @ lc[0] + b, A @ LR[0], lh[0], centre)
        if st is None:
            out.update(handle_proud_m=None, handle_gap_behind_m=None, handle_standoff_note="the handle box is the leaf's own box")
        else:
            out.update(handle_proud_m=st["proud_m"], handle_gap_behind_m=st["gap_behind_m"], leaf_outward_normal_of_main_box=st["leaf_normal"])
        return out

    def key_xyz(self, key, T_world_base, camera=None):
        return self._source_words(super().key_xyz(key, T_world_base, camera=None))

    def joint_value(self, iid, row):
        j = str(row.get("joint") or "")
        pid = "%s:%s" % (iid, j[:-6] if j.endswith("_joint") else j)     # the truth scene graph's part id
        rep = self.source([pid], True) or {}
        for o in rep.get("objects") or []:
            if o.get("joint_value") is None or str(o.get("id", "")).split(":")[0] != iid:
                continue
            if o.get("joint") == j or str(o.get("id")) == pid:
                return float(o["joint_value"])
        return None

    def part_state(self, part, camera, T_world_base, n_coarse=41):
        iid, p, e, row = self._part(part)
        A, b, src = self._asset_to_base(iid, T_world_base)
        lo, hi = float(row.get("lower") or 0.0), float(row.get("upper") or 0.0)
        base = {"part": str(part), "camera": (camera or {}).get("name"), "unit": "rad" if row["type"] != "prismatic" else "m",
                "travel": [round(lo, 4), round(hi, 4)], "pose_source": src, "pose_fit": None,
                "source": "simulator joint value (truth mode, plumbing only)", "perception_mode": "truth", "flagged": True,
                "n_support_px": None, "n_contradict_px": None, "n_px": None}
        v = self.joint_value(iid, row)
        if v is None:
            return dict(base, value=None, best_guess=None, confidence="unseen", near_best_range=None, not_contradicted_range=None,
                        handle_xyz=None, reason="the simulator's scene graph has no joint value for this part")
        nz = self.noise or {}
        sig = float((nz.get("part_value_sigma") or {}).get("prismatic" if row["type"] == "prismatic" else "revolute") or 0.0)
        if sig > 0:
            v = float(np.clip(v + self.rng.normal(0.0, sig), min(lo, hi), max(lo, hi)))
        base.update(noise_label(sig, base["unit"]))
        hc = self._handle_at(row, v, A, b)[0]
        seen = camera is not None and _in_view(camera, hc)
        if seen and float(nz.get("part_unseen_p") or 0.0) > 0 and self.rng.random() < float(nz["part_unseen_p"]):
            seen = False
        if not seen:
            return dict(base, value=None, best_guess=round(v, 4), confidence="unseen", near_best_range=None,
                        not_contradicted_range=None, handle_xyz=None,
                        reason="the part's handle is not inside this camera's view (the truth scene graph's view rule)")
        near, wide, conf = noisy_ranges(v, sig, lo, hi)
        return dict(base, value=round(v, 4), best_guess=round(v, 4), confidence=conf, near_best_range=near,
                    not_contradicted_range=wide, handle_xyz=_r(hc))


class TruthPlaceBinder(PlaceBinder):
    """PlaceBinder with bind_object from the truth scene graph and TruthPartLocator parts.  vision = the truth Perception (its
    get_scene_graph, budgeted as usual); source(queries, oracle) = the host's raw truth reply (camera null)."""

    mode, flagged = "truth", True

    def __init__(self, place_map, ledger, vision, source, noise=None, seed=0):
        if getattr(vision, "mode", None) != "truth":
            raise ValueError("truth place / part tools need a truth-mode vision, got %r" % (getattr(vision, "mode", None),))
        self.noise, self.seed = noise, seed
        self.rng = np.random.default_rng(_seed("truth_tools", seed))
        super().__init__(place_map, ledger, vision=None)
        self.vision, self.source = vision, source
        self.holders = None                                   # the truth pose covers containers in holders
        self.obstacles = None                                 # truth obstacles are the vision's own tool (TruthObstacles)
        pm = place_map or {}
        self.parts = TruthPartLocator(pm, source, noise=noise, rng=self.rng) if pm.get("instruments") else None
        if self.parts is not None and not self.parts.inst:
            self.parts = None

    def bind_object(self, obj_id, camera, T_world_base, tcp_xyz=None, gate_m=None):
        w = self.where_is(obj_id)
        out = self.bind_detections(obj_id, [], T_world_base, tcp_xyz, gate_m)      # map point / unknown id, detector's shape
        out["perception_mode"], out["flagged"] = "truth", True
        if w is None or self.vision is None:
            return out
        sg = self.vision.get_scene_graph(camera.get("rgb"), camera.get("depth"), camera["K"], camera["T_w2c"], [str(obj_id)])
        hit = [o for o in sg.get("objects") or [] if str(o.get("id")) == str(obj_id)]
        out["n_detections"] = len(hit)
        cam = _cam_name(camera)
        nz = self.noise or {}
        if hit and float((nz.get("bind_miss_p") or {}).get(cam, 0.0)) > 0 and self.rng.random() < float(nz["bind_miss_p"][cam]):
            hit = []
            out["noise_miss"] = True
        if not hit:
            out.update({"detected": False, "nominal": True, "xyz": out.get("nominal_xyz"),
                        "reason": "not inside this camera's view in the simulator's scene graph (map point returned)"})
            return out
        o = hit[0]
        xyz = np.asarray(o["xyz"], float)
        sig = float((nz.get("bind_xy_sigma_m") or {}).get(cam, 0.0))
        if sig > 0:
            xyz = xyz + np.array([*self.rng.normal(0.0, sig, 2), 0.0])
        d = None
        if out.get("nominal_xyz") is not None:
            Tw, _ = _T(T_world_base)
            pw, pn = _apply(Tw, xyz), _apply(Tw, out["nominal_xyz"])
            d = round(float(math.hypot(pw[0] - pn[0], pw[1] - pn[1])), 4)
        out["xy_sigma_m"] = round(sig, 4)          # 12-13 (S8): the 1-sigma of the x-y noise added to xyz (0: the simulator's pose)
        out.update({"detected": True, "nominal": False, "xyz": _r(xyz), "dist_m": d, "score": o.get("score", 1.0),
                    "z_top": o.get("z_top"), "extent": o.get("extent"), "label": o.get("label"), "n_fitting": 1,
                    "source": "truth scene graph (simulator pose)",
                    "tilt_deg": o.get("tilt_deg"), "axis": o.get("axis"),
                    "detection": {k: o.get(k) for k in ("id", "xyz", "z_top", "extent", "major_m", "minor_m", "score", "tilt_deg", "axis",
                                                        "length_m")}})
        out.pop("reason", None)
        out.pop("rejected", None)
        return out

    def tools(self):
        out = {"place_xyz": self.place_xyz, "where_is": self.where_is, "bind_object": self.bind_object,
               "note_picked": self.note_picked, "note_released": self.note_released}
        if self.parts is not None:
            out.update(self.parts.tools())
        return out


def make_truth_binder(vision, place_map, ledger, source, noise=None, seed=0):
    """-> TruthPlaceBinder for one episode, or None when the task has no place map."""
    if place_map is None:
        return None
    return TruthPlaceBinder(place_map, ledger, vision, source, noise=noise, seed=seed)
