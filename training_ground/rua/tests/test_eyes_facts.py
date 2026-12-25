"""12-12 (rua/CONTRACT.md section EF): truth eyes report bodies as they lie, the place target answers for the verb's container,
the facts state the scene's own rules with its live numbers, and the backend line is true in whole-task mode.  No Isaac, no model."""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from rua.isaac import observe as OB
from rua.isaac import step_facts as SF
from rua.isaac import truth as T
from rua.perception import base as PB


def _q_about(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    h = math.radians(deg) / 2
    return [*(a * math.sin(h)), math.cos(h)]


CYL = {"radius_m": 0.03, "height_m": 0.08, "base_offset_m": 0.0}


def test_upright_cylinder_keeps_the_old_numbers():
    g = T.body_geometry([0.5, 0.1, 0.9], [0, 0, 0, 1], CYL, np.eye(4))
    assert g["xyz"] == [0.5, 0.1, 0.94]
    assert g["extent"] == [0.06, 0.06, 0.08]
    assert g["z_top"] == pytest.approx(0.98)
    assert g["tilt_deg"] == 0.0 and g["axis"] == [0.0, 0.0, 1.0] and g["length_m"] == 0.08
    assert g["major_m"] == pytest.approx(0.06, abs=1e-3) and g["minor_m"] == pytest.approx(0.06, abs=1e-3)


def test_lying_cylinder_reads_lying():
    # tipped 90 deg about world x: its own axis points along -y; the body origin (= base centre) stays at the given point
    q = _q_about([1, 0, 0], 90)
    g = T.body_geometry([0.5, 0.0, 0.93], q, CYL, np.eye(4))
    assert g["tilt_deg"] == pytest.approx(90.0, abs=0.1)
    assert g["axis"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-3)
    assert g["xyz"] == pytest.approx([0.5, -0.04, 0.93], abs=1e-4)          # centre half a length along the axis, not above the base
    assert g["extent"] == pytest.approx([0.06, 0.08, 0.06], abs=1e-4)
    assert g["z_top"] == pytest.approx(0.96, abs=1e-4)                      # centre + radius, not base + height
    assert g["major_m"] == pytest.approx(0.08, abs=1e-3) and g["minor_m"] == pytest.approx(0.06, abs=1e-3)
    assert abs(g["yaw_deg"]) == pytest.approx(90.0, abs=0.5)                # footprint's long direction = the axis's direction


def test_base_offset_follows_the_axis_and_action_frame():
    spec = dict(CYL, base_offset_m=0.01)
    q = _q_about([0, 1, 0], 90)                                             # axis along +x
    Tbw = np.eye(4)
    Tbw[:3, :3] = OB.qmat(_q_about([0, 0, 1], 90))                          # world -> action frame turned 90 deg about z
    Tbw[:3, 3] = [0.1, 0.2, -0.5]
    g = T.body_geometry([1.0, 0.0, 1.0], q, spec, Tbw)
    c_w = np.array([1.0 - 0.01 + 0.04, 0.0, 1.0])
    assert g["xyz"] == pytest.approx(list(Tbw[:3, :3] @ c_w + Tbw[:3, 3]), abs=1e-4)
    assert g["axis"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-3)            # world +x seen in the turned action frame
    assert g["tilt_deg"] == pytest.approx(90.0, abs=0.1)


def test_box_shape():
    g = T.body_geometry([0, 0, 0], [0, 0, 0, 1], {"box_m": [0.10, 0.04, 0.02], "radius_m": 0.05, "height_m": 0.02}, np.eye(4))
    assert g["extent"] == pytest.approx([0.10, 0.04, 0.02]) and g["z_top"] == pytest.approx(0.02)
    assert g["major_m"] == pytest.approx(0.10) and g["minor_m"] == pytest.approx(0.04) and g["yaw_deg"] == pytest.approx(0.0)


def test_schema_keys_and_old_records():
    assert T.OBJECT_KEYS == PB.OBJECT_KEYS
    assert set(PB.REQUIRED_KEYS) | {"tilt_deg", "axis", "length_m"} == set(PB.OBJECT_KEYS)
    old = {"id": "v", "label": "v", "score": 1.0, "xyz": [0, 0, 0], "extent": [0.1, 0.1, 0.1], "z_top": 0.05, "yaw_deg": 0.0,
           "major_m": 0.1, "minor_m": 0.1}
    PB.check_scene_graph({"objects": [old], "relations": [], "free_place_xyz": None, "perception_mode": "truth"}, "truth")
    assert PB.schema_only(old)["tilt_deg"] is None and PB.schema_only(old)["axis"] is None
    from rua.perception.truth import format_truth
    o = dict(old, tilt_deg=88.0, axis=[0, 1, 0], length_m=0.08, held=True)
    sg = format_truth({"objects": [o]})
    assert sg["objects"][0]["tilt_deg"] == 88.0 and "held" not in sg["objects"][0]


def test_detector_axis_estimate():
    from rua.perception.detector import axis_estimate
    rng = np.random.default_rng(0)
    s = rng.uniform(-0.06, 0.06, 400)
    t = rng.uniform(0, 2 * math.pi, 400)
    lying = np.c_[s, 0.0085 * np.cos(t), 0.0085 * np.sin(t) + 0.9]        # a 15 mL tube (120 x 17 mm) lying along x
    ax, tilt, length = axis_estimate(lying)
    assert abs(ax[0]) > 0.99 and tilt == pytest.approx(90.0, abs=2.0) and length == pytest.approx(0.108, abs=0.01)
    blob = rng.normal(0, 0.02, (400, 3))
    assert axis_estimate(blob) == (None, None, None)


class RuaSession:                           # the name TruthSource looks for on the call stack (rua.isaac.primitives.RuaSession)
    def __init__(self, cid):
        self.ctx = {"container": cid}

    def truth(self):
        return (lambda: T.TruthSource(object()))()


def test_truth_source_finds_the_verb_container():
    assert RuaSession("beaker_1").truth().container == "beaker_1"
    assert T.TruthSource(object()).container is None
    assert T.TruthSource(object(), container="x").container == "x"


def test_place_target_answers_without_a_held_item(monkeypatch):
    monkeypatch.setattr(OB, "T_world_base", lambda inner: np.eye(4))
    seen = {}

    def target(to, cid):
        seen["cid"] = cid
        return types.SimpleNamespace(rest_w=(0.5, 0.0, 0.9), kind="pad")

    inner = types.SimpleNamespace(holding=lambda: None, scene=types.SimpleNamespace(cid_of={}, target=target))
    out = []
    T.TruthSource(inner, container="boat_1")._places(["place:bench_pad:P1"], out)
    assert seen["cid"] == "boat_1" and out[0]["xyz"] == [0.5, 0.0, 0.9] and out[0]["for"] == "boat_1"


def test_place_tolerance_matches_executor_where():
    assert SF.place_tolerance("pad", 0.03) == pytest.approx(0.045)
    assert SF.place_tolerance("pad", 0.07) == pytest.approx(0.01)
    assert SF.place_tolerance("storage", 0.03) == 0.05
    assert SF.place_tolerance("slot", 0.03) == 0.04
    assert SF.place_tolerance("seat", 0.03, item_rot=True, seat_tol_m=0.004) == pytest.approx(0.008)


def test_backend_line_whole_task():
    from rua.xh import facts as F
    info = {"body": "franka_panda_2f", "gripper": {"width_max_m": 0.08}, "cameras": {}, "tcp_def": "x"}
    d0 = F.describe(info, backend="isaac", frame_mode="placeholder", perception_mode="truth")
    d1 = F.describe(info, backend="isaac", frame_mode="placeholder", perception_mode="truth", whole_task=True)
    assert "recorded gold state" in d0 and "recorded gold state" not in d1 and "live scene of a whole-task run" in d1
    assert "tilt_deg" in F.PERCEPTION["truth"] and "whether it is in the hand or not" in F.PERCEPTION["truth"]
