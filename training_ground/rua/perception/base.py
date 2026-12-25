"""B4: perception/base.py (CONTRACT.md section 4).

Perception = X-Harness ``Vision`` (same public methods, same VISION_TEXT, same budgets: 16 calls per program call, 200 per
episode) plus ``mode`` and ``flagged``.  Every scene graph carries ``perception_mode``; truth results also ``flagged: true``.
Scene-graph schema (action frame = robot base frame at the time of the call, metres):
    {"objects": [{"id", "label", "score", "xyz", "extent", "z_top", "yaw_deg", "major_m", "minor_m", "tilt_deg", "axis",
                  "length_m", ...}],
     "relations": [...], "free_place_xyz": [x, y, z] | None, "perception_mode": "truth" | "detector"}
12-12 (EF-1): xyz / extent / z_top / footprint describe the body AS IT LIES (a lying beaker is long and low), and three fields were
added, None where a provider cannot tell: tilt_deg (angle of the body's own long / symmetry axis from the vertical), axis (that axis,
unit, action frame; truth: from the body's base to its top end; detector: the long axis of its depth points, pointing up; a panel
key: the press direction into the panel) and length_m (the body's size along that axis).  check_scene_graph requires only
REQUIRED_KEYS (records written before 12-12 and X-Harness replies stay valid); schema_only always gives every OBJECT_KEYS field.
"""
from __future__ import annotations

from rua.perception._xh import Vision

REQUIRED_KEYS = ("id", "label", "score", "xyz", "extent", "z_top", "yaw_deg", "major_m", "minor_m")
OPTIONAL_KEYS = ("tilt_deg", "axis", "length_m")          # 12-12 (EF-1); None = not known
OBJECT_KEYS = REQUIRED_KEYS + OPTIONAL_KEYS


def check_scene_graph(sg: dict, mode: str) -> dict:
    """Schema check shared by both providers (and their tests); returns sg.  Raises ValueError."""
    if not isinstance(sg, dict) or not isinstance(sg.get("objects"), list) or not isinstance(sg.get("relations"), list):
        raise ValueError("scene graph must be {objects: [...], relations: [...], ...}")
    if sg.get("perception_mode") != mode:
        raise ValueError("scene graph perception_mode %r, expected %r" % (sg.get("perception_mode"), mode))
    if "free_place_xyz" not in sg:
        raise ValueError("scene graph misses free_place_xyz (None when unknown)")
    for o in sg["objects"]:
        miss = [k for k in REQUIRED_KEYS if k not in o]
        if miss:
            raise ValueError("scene-graph object misses %s: %r" % (miss, o))
        if len(o["xyz"]) != 3 or len(o["extent"]) != 3:
            raise ValueError("xyz and extent must be 3-vectors")
        if o.get("axis") is not None and len(o["axis"]) != 3:
            raise ValueError("axis must be a 3-vector or None")
    return sg


def schema_only(o: dict) -> dict:
    """The detector schema's fields of a scene-graph object (OBJECT_KEYS; a missing optional field reads None), nothing else: no
    grasp / joint state a detector could not give (truth replies carry no oracle fields to the program)."""
    return {k: o.get(k) for k in OBJECT_KEYS}


class Perception(Vision):
    mode: str = ""
    flagged: bool = False

    def stats(self) -> dict:
        return dict(super().stats(), mode=self.mode, flagged=self.flagged)


class InfraWatch:
    """A vision object seen through a recorder: an InfrastructureError raised by any of its calls is noted (``faults``, and
    ``on_fault(msg)`` when given) before it propagates, so a program that catches it with ``except Exception`` cannot turn an
    infrastructure fault into a scored failure: the episode reads ``faults`` and ends as infra_error."""

    _WATCHED = ("get_scene_graph", "detect")

    def __init__(self, vision, on_fault=None):
        object.__setattr__(self, "_v", vision)
        object.__setattr__(self, "faults", [])
        object.__setattr__(self, "_on_fault", on_fault)

    def __getattr__(self, name):
        attr = getattr(self._v, name)
        if name not in self._WATCHED or not callable(attr):
            return attr

        def call(*a, **k):
            from rua.perception._xh import InfrastructureError
            try:
                return attr(*a, **k)
            except InfrastructureError as exc:
                msg = "%s: %s" % (name, exc)
                self.faults.append(msg)
                if self._on_fault is not None:
                    self._on_fault(msg)
                raise
        return call

    def __setattr__(self, name, value):
        setattr(self._v, name, value)
