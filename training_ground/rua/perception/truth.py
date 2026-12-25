"""B4: the 'truth' provider: simulator poses in the detector's scene-graph schema.  DEBUG / PLUMBING ONLY, flagged.

It ignores pixels.  The objects come from the host (``/rua/truth {ep, queries, camera}`` through rua.api.HostClient, or
B1's in-process ``rua.isaac.truth.TruthSource.scene_graph(queries, camera)``): bodies inside the camera frustum, label match
on chemlab id / labware kind / display name, extents from collision boxes, keys/doors as ``<instrument>:<key>`` objects.
This module only formats and checks: it adds ``relations`` when the source gave none, ``free_place_xyz`` (None when unknown),
``perception_mode: "truth"`` and ``flagged: true``.  ``detect`` projects each object's axis-aligned 3D box into the camera
(K and T_w2c from ``/rua/observe -> cameras``) to give X-Harness detection dicts with score 1.0.

Results made with it are plumbing numbers (rua.rows.make_row), never RUA results.  It is made only when the config names
``perception: truth``.
"""
from __future__ import annotations

import numpy as np

from rua.perception._xh import SG, InfrastructureError
from rua.perception.base import Perception, check_scene_graph, schema_only

DEFAULT_CAMERA = "scene"


def format_truth(reply: dict) -> dict:
    """A truth source's reply -> the checked scene graph (module doc)."""
    if not isinstance(reply, dict) or not isinstance(reply.get("objects"), list):
        raise InfrastructureError("truth source reply has no objects list: %r" % (reply,)[:200])
    objs = []
    for i, o in enumerate(reply["objects"]):
        o = dict(o)
        if o.get("extent") is None and o.get("kind") in ("place", "part", "key", "instrument"):
            o["extent"] = [0.0, 0.0, 0.0]        # B1 sends these as points (no collision box): rest point, joint child
                                                 # link, key face point, instrument root
        if not all(len(o.get(k) or ()) == 3 for k in ("xyz", "extent")) or "label" not in o:
            raise InfrastructureError("truth source object needs label, xyz[3], extent[3]: %r" % (o,))
        o.setdefault("id", i)
        o.setdefault("score", 1.0)
        o["xyz"] = [float(v) for v in o["xyz"]]
        o["extent"] = [float(v) for v in o["extent"]]
        for k, v in (("z_top", round(o["xyz"][2] + o["extent"][2] / 2.0, 4)), ("yaw_deg", 0.0),
                     ("major_m", round(max(o["extent"][0], o["extent"][1]), 4)),
                     ("minor_m", round(min(o["extent"][0], o["extent"][1]), 4))):
            if o.get(k) is None:                   # absent or None (B1 sends None for a place's rest point)
                o[k] = v
        objs.append(schema_only(o))                # the detector schema only: no held / joint_value / limits / press_axis ...
    sg = {k: v for k, v in reply.items() if k not in ("objects", "relations")}
    sg["objects"] = objs
    sg["relations"] = reply.get("relations") if isinstance(reply.get("relations"), list) else SG.relations(objs)
    sg.setdefault("free_place_xyz", None)
    sg["perception_mode"], sg["flagged"] = "truth", True
    try:
        return check_scene_graph(sg, "truth")
    except ValueError as exc:                    # the source broke the schema: infrastructure, not the program's fault
        raise InfrastructureError("truth source: %s" % exc) from exc


def project_box(obj: dict, K, T_w2c, h: int, w: int):
    """X-Harness detection dict of a scene-graph object (axis-aligned box xyz +- extent/2 in the action frame) seen by a
    camera (OpenCV, T_w2c action frame -> camera), or None when it is behind the camera or outside the image."""
    K = np.asarray(K, float)
    E = np.asarray(T_w2c, float).reshape(-1, 4)[:3]
    c, half = np.asarray(obj["xyz"], float), np.asarray(obj["extent"], float) / 2.0
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + c
    cam = corners @ E[:, :3].T + E[:, 3]
    cam = cam[cam[:, 2] > 1e-3]
    if not len(cam):
        return None
    cols = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
    rows = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
    r0, r1 = max(0.0, rows.min()), min(h - 1.0, rows.max())
    c0, c1 = max(0.0, cols.min()), min(w - 1.0, cols.max())
    if r0 > r1 or c0 > c1:
        return None
    box = [int(np.floor(r0)), int(np.floor(c0)), int(np.ceil(r1)), int(np.ceil(c1))]
    return {"box": box, "score": float(obj.get("score", 1.0)), "label": obj["label"],
            "centroid": [round((box[0] + box[2]) / 2.0, 1), round((box[1] + box[3]) / 2.0, 1)],
            "area": int((box[2] - box[0] + 1) * (box[3] - box[1] + 1))}


class TruthPerception(Perception):
    """source(queries, camera) -> truth reply; cameras() -> {name: {K, T_w2c, width, height}} (the current geometry)."""
    mode = "truth"
    flagged = True

    def __init__(self, source, cameras=None, default_camera=DEFAULT_CAMERA, **kw):
        super().__init__(backend=None, **kw)
        self._source, self._cameras, self._default = source, cameras, default_camera

    def _geometry(self):
        if self._cameras is None:
            return {}
        try:
            return self._cameras() or {}
        except Exception as exc:  # noqa: BLE001
            raise InfrastructureError("truth: camera geometry unavailable: %s" % exc) from exc

    def _truth(self, phrases, camera):
        import time
        t0 = time.monotonic()
        try:
            reply = self._source(list(phrases), camera)
        except InfrastructureError:
            raise
        except Exception as exc:  # noqa: BLE001  (HostError and transport failures)
            raise InfrastructureError("truth source failed: %s" % exc) from exc
        finally:
            self.seconds += time.monotonic() - t0
        return format_truth(reply)

    @staticmethod
    def _camera_for(T_w2c, geometry, default):
        """The camera whose T_w2c is the one the program passed (programs pass obs['cameras'][cam]['T_w2c'])."""
        if not geometry or T_w2c is None:
            return default
        T = np.asarray(T_w2c, float).reshape(-1, 4)[:3]
        best = min(geometry, key=lambda c: float(np.abs(np.asarray(geometry[c]["T_w2c"], float).reshape(-1, 4)[:3] - T).sum()))
        return best

    def get_scene_graph(self, image, depth, K, T_w2c, queries, threshold=None, n_points=0):
        """Same arguments as X-Harness; pixels and depth are not used (depth may be None: placeholder frames)."""
        phrases = self._admit(image, queries, threshold)
        if np.asarray(K).shape != (3, 3) or np.asarray(T_w2c).size not in (12, 16):
            raise ValueError("K must be 3x3 and T_w2c 3x4 or 4x4")
        return self._truth(phrases, self._camera_for(T_w2c, self._geometry(), self._default))

    def detect(self, image, text, threshold=None):
        """Projected truth boxes in the default camera (detect gets no camera pose), best first (all score 1.0)."""
        phrases = self._admit(image, text, threshold)
        geo = self._geometry().get(self._default)
        if geo is None:
            raise InfrastructureError("truth detect: no geometry for camera %r" % self._default)
        sg = self._truth(phrases, self._default)
        h, w = image.shape[:2]
        dets = [project_box(o, geo["K"], geo["T_w2c"], h, w) for o in sg["objects"]]
        return [d for d in dets if d is not None]


def from_host(host, ep, **kw) -> TruthPerception:
    """Truth over HTTP: host = rua.api.HostClient (or anything with truth(ep, queries, camera) and observe(ep))."""
    return TruthPerception(lambda q, cam: host.truth(ep, q, cam), cameras=lambda: host.observe(ep)["cameras"], **kw)


def from_source(truth_source, cameras=None, **kw) -> TruthPerception:
    """Truth in process (inside the Isaac host): truth_source = rua.isaac.truth.TruthSource."""
    return TruthPerception(lambda q, cam: truth_source.scene_graph(q, cam), cameras=cameras, **kw)
