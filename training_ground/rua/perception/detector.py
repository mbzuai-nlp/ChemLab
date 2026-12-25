"""B4: the 'detector' provider: X-Harness PerceptionClient (Grounding DINO + SAM 2 [+ Depth Anything V2]) on REAL frames.

Runs since 12-05 against the real server on the 5090 laptop (Grounding DINO tiny + SAM 2.1 small, rua/perception/laptop/,
reached through rua/frames/laptop/tunnel.sh start 8765) with real UE5 frames ('ue5_5090'); measured in
rua/results/1205_1525/perception_ue5/ (report.json, report_v2.json).  The unit tests still use X-Harness's fake models (tests/test_perception.py).
Scene graphs carry the truth provider's keys (base.OBJECT_KEYS) plus X-Harness's extras (box, color, pixels); ``id`` is the
detection's index, NOT the task's object id (labels are not rendered: see the summary's identity section).

Scene graph = X-Harness ``object_scene_graph`` (benchmarks/base.py: eroded SAM masks back-projected with depth, K and
T_w2c, median xyz, 5-95 % extent, principal-axis yaw) with the chemlab workspace filter below; xyz lands in the action frame
because programs pass ``obs["cameras"][cam]["T_w2c"]`` (action frame -> camera).  Needs a depth image: with ``depth None``
(no depth channel from the renderer) get_scene_graph refuses with a ValueError (open item, README: glassware / metric depth).

Changes of 12-05 evening (measured in rua/results/1205_1525/perception_ue5/report_v2.json):
  * centre: ``xyz`` is now an estimate of the OBJECT'S CENTRE; the raw median of the visible surface stays as ``xyz_surface``.
    Geometric assumption: an upright object with a round (or square) footprint whose near side faces the camera.  The visible side
    wall of a cylinder of radius r, sampled uniformly across its image width, has its median r * sqrt(3)/2 in front of the axis
    along the horizontal viewing direction; r = the 5-95 % lateral width of the visible points / 1.8 (that band covers 90 % of 2r).
    The shift is weighted by the share of side wall in the view (side 2rh cos(phi) vs top pi r^2 sin(phi), phi = the ray's
    depression angle, h = the visible height), so a straight-down view (wrist above the object) gets almost no shift.  z = the
    middle of the visible 5-95 % height band: right for side views, the top when only the top is seen (the height below is not
    observable then).  Wrong for objects that are not upright solids of revolution / boxes (a lying tube, a flask on its side).
  * filter: objects whose centre lies outside KEEP_XYZ_BOUNDS are dropped as before; the old 0.8 m size cut (it dropped every
    instrument body, e.g. the 1.2 m ICP) is replaced by a support-surface test (horizontal: visible height < 2 cm and longer than
    0.3 m -> bench top / floor; vertical: thinner than 2 cm and longer than 0.5 m with > 0.5 m height -> wall / panel) and a 2.5 m
    cap.
  * masks travel as run lengths ({"mask_format": "rle"}, rua/perception/laptop/rua_perception_server.py), decoded here.
  * default score threshold DEFAULT_THRESHOLD (server and get_scene_graph), was 0.1 / 0.15.
free_place_xyz is None (no single tabletop here).
"""
from __future__ import annotations

import math
import os

import numpy as np

# 12-19 (park the Franka): the action-frame box this filter keeps objects in - the numbers of the parked Franka contract's
# XYZ_BOUNDS (rua.api no longer serves them), unchanged.  To port: the box of the body whose action frame the scene graph uses.
KEEP_XYZ_BOUNDS = ((-0.30, 1.00), (-0.90, 0.90), (-0.60, 1.20))
from rua.perception._xh import Vision  # noqa: F401  (ensures the x_harness path)
from rua.perception.base import Perception, check_scene_graph

URL_ENV = "RUA_PERCEPTION_URL"            # also X-Harness's XHARNESS_PERCEPTION_URL / _TOKEN are honoured by the client
DEFAULT_THRESHOLD = 0.2                    # 12-05 v2 measurement: 0.2 vs 0.25 = caps 67 vs 55 %, bottle precision 34 vs 40 %
MAX_MAJOR_M = 2.5                          # size cap (was 0.8: dropped every instrument body)
FLAT_M, FLAT_LONG_M, WALL_LONG_M = 0.02, 0.30, 0.50
SIDE_MEDIAN = math.sqrt(3.0) / 2.0


def decode_rle(rle):
    """{"size": [H, W], "counts": [...]} (row-major runs, first run = False) -> bool (H, W)."""
    h, w = rle["size"]
    counts = np.asarray(rle["counts"], dtype=np.int64)
    vals = np.zeros(len(counts), dtype=bool)
    vals[1::2] = True
    return np.repeat(vals, counts).reshape(h, w) if counts.sum() == h * w else np.zeros((h, w), bool)


def cam_centre(T_w2c):
    T = np.asarray(T_w2c, float).reshape(-1, 4)
    R, t = T[:3, :3], T[:3, 3]
    return -R.T @ t


def object_points(mask, depth, K, T_w2c):
    from x_harness.benchmarks.base import backproject_centres
    from x_harness.tools import scene_graph as SG
    core = SG.erode(np.asarray(mask, bool))
    r, c = np.nonzero(core)
    if not len(r):
        return np.zeros((0, 3))
    ok = np.asarray(depth).reshape(np.asarray(depth).shape[:2])[r, c] > 0
    return backproject_centres(r[ok], c[ok], depth, K, T_w2c, True)


def centre_estimate(points, T_w2c):
    """-> (xyz centre, info) under the module doc's assumption (upright round / square object, near side visible)."""
    p = np.asarray(points, float)
    s = np.median(p, axis=0)
    C = cam_centre(T_w2c)
    ray = s - C
    dh = float(np.hypot(ray[0], ray[1]))
    lo, hi = np.percentile(p[:, 2], 5), np.percentile(p[:, 2], 95)
    zc = 0.5 * (lo + hi)
    if dh < 1e-6:
        return np.array([s[0], s[1], zc]), {"r": None, "shift": 0.0}
    u = ray[:2] / dh
    lat = p[:, :2] @ np.array([-u[1], u[0]])
    r = float(np.percentile(lat, 95) - np.percentile(lat, 5)) / 1.8
    phi = math.atan2(-ray[2], dh)                       # depression angle of the viewing ray
    h = float(hi - lo)
    side, top = 2.0 * r * h * math.cos(phi), math.pi * r * r * max(0.0, math.sin(phi))
    w_side = side / (side + top) if side + top > 1e-12 else 1.0
    shift = SIDE_MEDIAN * r * w_side
    return np.array([s[0] + u[0] * shift, s[1] + u[1] * shift, zc]), {"r": round(r, 4), "shift": round(shift, 4),
                                                                      "w_side": round(w_side, 3)}


ELONGATED = 1.6        # EF-1: std along the first principal axis / std along the second, at least this: one long direction


def axis_estimate(points):
    """12-12 (EF-1): (axis, tilt_deg, length_m) of a body from its back-projected depth points: the first principal axis of the points
    when they show one long direction (ELONGATED), pointing up (the ends are not told apart), tilt = its angle from the vertical,
    length = the 5-95 % range of the points along it (visible part only).  (None, None, None) when the points are round / flat in
    every direction or fewer than 10."""
    p = np.asarray(points, float)
    if p.ndim != 2 or len(p) < 10:
        return None, None, None
    c = p - p.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov(c.T))
    order = np.argsort(vals)[::-1]
    l1, l2 = float(vals[order[0]]), float(vals[order[1]])
    if l1 <= 0.0 or l1 < (ELONGATED ** 2) * max(l2, 1e-12):
        return None, None, None
    a = vecs[:, order[0]]
    if a[2] < 0:
        a = -a
    s = c @ a
    length = float(np.percentile(s, 95) - np.percentile(s, 5))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(a[2])))))
    return [round(float(x), 3) for x in a], round(tilt, 1), round(length, 4)


def support_surface(o):
    """True for a bench top / floor / wall-like detection (see the module doc)."""
    ez = o["extent"][2]
    if ez < FLAT_M and o["major_m"] > FLAT_LONG_M:
        return True
    return o["minor_m"] < FLAT_M and o["major_m"] > WALL_LONG_M and ez > WALL_LONG_M


def keep_object(o):
    lo_ok = all(lo <= float(v) <= hi for v, (lo, hi) in zip(o["xyz"], KEEP_XYZ_BOUNDS))
    return bool(lo_ok and o["major_m"] <= MAX_MAJOR_M and not support_surface(o))


def chemlab_objects(detections, image, depth, K, T_w2c, n_points=0, keep=True):
    """X-Harness object_scene_graph (eroded masks, depth back-projection, duplicate removal) + the centre estimate + (keep=True)
    the chemlab filter.  Objects carry xyz (centre estimate) and xyz_surface (median of the visible surface)."""
    from x_harness.benchmarks.base import object_scene_graph
    from x_harness.tools import scene_graph as SG
    sg = object_scene_graph(detections, image, depth, K, T_w2c, n_points=n_points, in_workspace=lambda x: True,
                            max_major_m=1e9, keep_masks=True)
    out = []
    for o in sg["objects"]:
        pts = object_points(o["_mask"], depth, K, T_w2c)
        del o["_mask"]
        o["axis"], o["tilt_deg"], o["length_m"] = axis_estimate(pts)      # EF-1 (None when not one long direction)
        if len(pts) >= 3:
            c, info = centre_estimate(pts, T_w2c)
            o["xyz_surface"] = o["xyz"]
            o["xyz"] = [round(float(v), 4) for v in c]
            o["centre_shift_m"] = info["shift"]
        else:
            o["xyz_surface"] = o["xyz"]
            o["centre_shift_m"] = 0.0
        if keep and not keep_object(o):
            continue
        out.append(o)
    for i, o in enumerate(out):
        o["id"] = i
    return {"objects": out, "relations": SG.relations(out)}


def chemlab_scene_graph(detections, image, depth, K, T_w2c, n_points=0):
    sg = chemlab_objects(detections, image, depth, K, T_w2c, n_points=n_points)
    sg["free_place_xyz"] = None
    sg["perception_mode"] = "detector"
    sg["flagged"] = False
    return check_scene_graph(sg, "detector")


class RlePerceptionClient:
    """X-Harness PerceptionClient that asks /detect_masks for run-length masks and decodes them (same reply as before for
    Vision: bool masks).  A server without RLE support (X-Harness's own) ignores mask_format and sends arrays: both decode."""

    def __init__(self, url, timeout=120.0, **kw):
        from x_harness.tools.perception import PerceptionClient
        self._c = PerceptionClient(url, timeout=timeout, **kw)

    def post(self, route, payload):
        if route == "detect_masks":
            payload = dict(payload, mask_format="rle")
        out = self._c.post(route, payload)
        if route == "detect_masks":
            for d in out:
                m = d.get("mask")
                if isinstance(m, dict) and "rle" in m:
                    d["mask"] = decode_rle(m["rle"])
        return out

    def detect_masks(self, image, text, threshold=None, **extra):
        payload = {"image": np.ascontiguousarray(image), "text": [text] if isinstance(text, str) else list(text)}
        if threshold is not None:
            payload["threshold"] = float(threshold)
        payload.update(extra)
        return self.post("detect_masks", payload)

    def stats(self):
        return self._c.stats()

    @property
    def config(self):
        return self._c.config


class DetectorPerception(Perception):
    mode = "detector"
    flagged = False

    def __init__(self, client, **kw):
        kw.setdefault("scene_graph_threshold", DEFAULT_THRESHOLD)
        super().__init__(backend=client, scene_graph_fn=chemlab_scene_graph, **kw)
        self.client = client

    def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=None, n_points=0):
        if depth is None:
            raise ValueError("get_scene_graph needs a depth image; this camera has none (depth None)")
        return super().get_scene_graph(image, depth, K, T_w2c, queries, threshold=threshold, n_points=n_points)

    def detect_masks(self, image, text, threshold=None):
        """Budgeted like detect / get_scene_graph (one vision call): every candidate with its bool mask (H, W).  Used by
        rua.perception.holders (the holder's footprint is fitted to the depth inside its mask); not listed in the model's tool text."""
        phrases = self._admit(image, text, threshold)
        payload = {"image": np.ascontiguousarray(image), "text": phrases,
                   "threshold": self._threshold if threshold is None else float(threshold)}
        return self._post("detect_masks", payload)

    def attach_places(self, row_meta=None, ledger=None, place_map=None):
        """Identity by place (rua.perception.places): adds the tools place_xyz / where_is / bind_object / note_picked /
        note_released (ToolBox category 'identity') for one step episode.  Inputs: the static place map of the row's task and
        the text world's ledger (rua.perception.text_world).  Returns the PlaceBinder, or None (no place map for this task:
        no tools added)."""
        from rua.perception.places import CATEGORY, make_binder
        b = make_binder(self, row_meta=row_meta, ledger=ledger, place_map=place_map)
        self.places = b
        if b is not None:
            for name, fn in b.tools().items():
                self._toolbox.add(fn, name=name, category=CATEGORY)
        return b

    def stats(self) -> dict:
        s = super().stats()
        if hasattr(self.client, "stats"):
            s["server"] = self.client.stats()
        return s


def make_detector(frames=None, url=None, timeout=120.0, places=None, **kw) -> DetectorPerception:
    """Refuses (ValueError) placeholder / not-real frames: a detector on a stand-in image would produce fake numbers."""
    if frames is None or not getattr(frames, "real", False):
        raise ValueError("detector perception needs real frames (not frame_mode placeholder), got %r"
                         % (getattr(frames, "mode", frames),))
    url = url or os.environ.get(URL_ENV) or os.environ.get("XHARNESS_PERCEPTION_URL")
    if not url:
        raise ValueError("detector perception needs url= or %s (the perception server next to the renderer)" % URL_ENV)
    v = DetectorPerception(RlePerceptionClient(url, timeout=timeout), **kw)
    if places is not None:                 # {row_meta | ledger | place_map}: identity tools (rua.perception.places)
        v.attach_places(**places)
    return v

