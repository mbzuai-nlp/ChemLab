"""12-07 (round 1207_1747, part A): truth twins of the detector-mode place / part tools (rua.perception.truth_tools).

Same names and reply keys as the detector tools; values from a fake simulator truth source; optional noise sized from the measured
detector errors; never reachable in detector mode.
"""
from __future__ import annotations

import ast
import copy
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

from rua.perception import truth_tools as TT
from rua.perception.parts import PartLocator
from rua.perception.places import PlaceBinder
from rua.perception.tests.test_parts import GeometryTest

HERE = Path(__file__).resolve().parent
PERC = HERE.parent
I4 = np.eye(4)
PM = {"places": {"bench_pad:P1": {"xyz": [0.5, 0.0, 0.9], "kind": "pad", "support_z": 0.9, "nearest_place_m": 0.2},
                 "bench_pad:P2": {"xyz": [0.5, 0.2, 0.9], "kind": "pad", "support_z": 0.9, "nearest_place_m": 0.2}},
      "labware": {"bottle_100": {"height_m": 0.12, "radius_m": 0.03}},
      "instruments": copy.deepcopy(GeometryTest.PM["instruments"])}
LEDGER = {"objects": {"bottle_1": {"place": "bench_pad:P1", "type": "bottle_100", "family": "bottle", "word": "bottle"}},
          "where": {"bottle_1": "bench_pad:P1"}, "source": "test"}
CAM = {"name": "scene", "K": [[200.0, 0, 212.0], [0, 200.0, 120.0], [0, 0, 1]], "rgb": np.zeros((240, 424, 3), np.uint8),
       "depth": None}


def look_at(eye, target):
    """T_w2c (action frame -> OpenCV camera) of a camera at eye looking at target (z forward, y down)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ eye
    return T


class FakeVision:
    """The truth Perception's get_scene_graph: objects whose centre is inside the camera's view (as rua.isaac.truth does)."""
    mode = "truth"

    def __init__(self, bodies):
        self.bodies, self.calls = bodies, 0

    def get_scene_graph(self, image, depth, K, T_w2c, queries):
        self.calls += 1
        cam = {"K": K, "T_w2c": T_w2c, "rgb": image}
        return {"objects": [dict(o, id=i) for i, o in self.bodies.items() if i in queries and TT._in_view(cam, o["xyz"])],
                "perception_mode": "truth"}


def fake_source(joint_values=None, roots=None, T=I4):
    """Host truth replies are in the action frame (robot base at T); roots are given in the world."""
    calls = []
    roots = roots if roots is not None else {"box_inst": [1.0, 2.0, 0.9]}      # = the map origin (the simulator stands it there)
    Ti = np.linalg.inv(np.asarray(T, float))

    def source(queries, oracle):
        calls.append((list(queries), oracle))
        objs = []
        for q in queries:
            if q in roots:
                objs.append({"id": q, "label": q, "xyz": (Ti[:3, :3] @ np.asarray(roots[q], float) + Ti[:3, 3]).tolist(),
                             "kind": "instrument"})
            if oracle and ":" in q and q in (joint_values or {}):
                iid, part = q.split(":")
                objs.append({"id": q, "label": part, "xyz": [0, 0, 0], "kind": "part", "joint": part + "_joint",
                             "joint_value": joint_values[q]})
        return {"objects": objs, "perception_mode": "truth"}
    source.calls = calls
    return source


def binder(noise=None, joints=None, bodies=None, roots=None, T=I4):
    v = FakeVision(bodies if bodies is not None else {"bottle_1": {"xyz": [0.503, 0.002, 0.96], "extent": [0.06, 0.06, 0.12],
                                                                    "z_top": 1.02, "label": "bottle_1", "score": 1.0}})
    return TT.TruthPlaceBinder(PM, LEDGER, v, fake_source(joints, roots, T), noise=noise, seed="t"), v


# ---------------------------------------------------------------- same names, same reply keys as the detector tools
def test_tool_names_equal_the_detector_binder():
    b, _ = binder()
    d = PlaceBinder({k: v for k, v in PM.items()}, LEDGER)
    assert set(b.tools()) == set(d.tools()) - {"obstacles"} == {"place_xyz", "where_is", "bind_object", "note_picked", "note_released",
                                                                 "part_xyz", "part_state", "key_xyz"}


def test_key_and_part_xyz_equal_the_map_geometry_at_the_simulator_pose():
    T = np.eye(4)
    T[:3, 3] = [0.5, 2.0, 0.9]
    b, _ = binder(T=T)
    det = PartLocator(GeometryTest.PM)
    for fn, arg in (("key_xyz", "box_inst:k1"), ("part_xyz", "box_inst:door")):
        t, d = getattr(b.parts, fn)(arg, T), getattr(det, fn)(arg, T)
        assert set(d) <= set(t)                                       # every detector key is there
        for k in ("xyz", "press_axis", "handle_at_lower", "handle_at_upper", "axis"):
            if k in d:
                np.testing.assert_allclose(t[k], d[k], atol=1e-6)
        assert t["pose_source"] == "truth" and t["perception_mode"] == "truth" and t["flagged"]
    # a moved instrument follows the simulator (the detector's map pose would not)
    b2, _ = binder(roots={"box_inst": [1.0, 2.05, 0.9]}, T=T)
    a = np.asarray(b2.parts.key_xyz("box_inst:k1", T)["xyz"]) - np.asarray(det.key_xyz("box_inst:k1", T)["xyz"])
    np.testing.assert_allclose(a, [0, 0.05, 0], atol=1e-6)


def test_part_state_is_the_simulator_joint_value_with_the_view_rule():
    b, _ = binder(joints={"box_inst:door": 0.7})
    det_keys = {"part", "camera", "unit", "travel", "pose_source", "pose_fit", "source", "value", "best_guess", "confidence",
                "near_best_range", "not_contradicted_range", "n_support_px", "n_contradict_px", "n_px", "handle_xyz"}
    hx = np.asarray(PartLocator(GeometryTest.PM).part_xyz("box_inst:door", I4, at=0.7)["handle_xyz"])
    cam = dict(CAM, T_w2c=look_at(hx + [1.0, 0.0, 0.3], hx))
    st = b.parts.part_state("box_inst:door", cam, I4)
    assert det_keys <= set(st)
    assert st["value"] == 0.7 and st["confidence"] == "high" and st["near_best_range"] == [0.7, 0.7]
    np.testing.assert_allclose(st["handle_xyz"], hx, atol=1e-4)
    away = dict(CAM, T_w2c=look_at(hx + [1.0, 0.0, 0.3], hx + [2.0, 0.0, 0.3]))      # looking the other way
    st2 = b.parts.part_state("box_inst:door", away, I4)
    assert st2["confidence"] == "unseen" and st2["value"] is None
    # the oracle reply is asked only for that one part
    calls = b.parts.source.calls
    assert [c for c in calls if c[1]] and all(q == ["box_inst:door"] for q, o in calls if o)


def test_bind_object_from_the_truth_scene_graph():
    b, v = binder()
    det = PlaceBinder(PM, LEDGER).bind_detections("bottle_1", [], I4)
    cam = dict(CAM, T_w2c=look_at([0.0, 0.0, 1.5], [0.5, 0.0, 0.95]))
    r = b.bind_object("bottle_1", cam, I4)
    assert r["detected"] is True and r["nominal"] is False and v.calls == 1
    np.testing.assert_allclose(r["xyz"], [0.503, 0.002, 0.96], atol=1e-6)
    assert abs(r["dist_m"] - np.hypot(0.003, 0.002)) < 1e-4 and r["perception_mode"] == "truth"
    assert {"id", "place", "nominal_xyz", "detected", "xyz"} <= set(r) and set(det) - {"reason", "rejected", "gate_m"} <= set(r)
    away = dict(CAM, T_w2c=look_at([0.0, 0.0, 1.5], [-1.0, 0.0, 1.5]))
    r2 = b.bind_object("bottle_1", away, I4)
    assert r2["detected"] is False and r2["xyz"] == r2["nominal_xyz"] == det["nominal_xyz"]
    assert b.bind_object("nope", cam, I4)["xyz"] is None


def test_place_and_bookkeeping_tools_are_the_map_and_ledger():
    b, _ = binder()
    d = PlaceBinder(PM, LEDGER)
    T = np.eye(4)
    T[:3, 3] = [0.1, 0.0, 0.0]
    assert b.place_xyz("bench_pad:P2", T) == d.place_xyz("bench_pad:P2", T)
    assert b.where_is("bottle_1") == d.where_is("bottle_1")
    assert b.note_released("bottle_1", [0.4, 0.2, 0.0], T)["place"] == "bench_pad:P2"


# ---------------------------------------------------------------- noise (off by default; sized from the measured detector errors)
def test_noise_off_by_default_and_detector_preset_matches_measurements():
    assert TT.noise_preset(None) is None and TT.noise_preset("none") is None
    with pytest.raises(ValueError):
        TT.noise_preset("bogus")
    nz = TT.noise_preset("detector")
    cam = dict(CAM, T_w2c=look_at([0.0, 0.0, 1.5], [0.5, 0.0, 0.95]))
    errs, miss = [], 0
    b, _ = binder(noise=nz)
    for _ in range(3000):
        r = b.bind_object("bottle_1", cam, I4)
        if not r["detected"]:
            miss += 1
            continue
        errs.append(np.hypot(r["xyz"][0] - 0.503, r["xyz"][1] - 0.002))
    errs = np.sort(errs)
    assert 0.0115 <= float(np.median(errs)) <= 0.0155          # measured scene-camera median 13.5 mm
    assert 0.022 <= float(errs[int(0.9 * len(errs))]) <= 0.030  # measured p90 26.8 mm
    assert 0.03 <= miss / 3000 <= 0.07                          # measured 1/20
    b2, _ = binder(noise=nz, joints={"box_inst:sash": 0.15})
    hx = np.asarray(PartLocator(GeometryTest.PM).part_xyz("box_inst:sash", I4, at=0.15)["handle_xyz"])
    c2 = dict(CAM, T_w2c=look_at(hx + [1.0, 0.0, 0.3], hx))
    ve = [abs(b2.parts.part_state("box_inst:sash", c2, I4)["value"] - 0.15) for _ in range(2000)]
    assert 0.0026 <= float(np.median(ve)) <= 0.0041             # measured sash median 3.3 mm
    # no noise: exact and repeatable
    b3, _ = binder()
    assert b3.bind_object("bottle_1", cam, I4)["xyz"] == [0.503, 0.002, 0.96]


# ---------------------------------------------------------------- honesty: never in detector mode
def test_refuses_a_detector_vision():
    class Det:
        mode = "detector"
    with pytest.raises(ValueError):
        TT.TruthPlaceBinder(PM, LEDGER, Det(), fake_source())


def test_no_detector_side_module_imports_the_truth_tools():
    for f in ("detector.py", "places.py", "parts.py", "holders.py", "obstacles.py", "__init__.py", "base.py"):
        tree = ast.parse((PERC / f).read_text())
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            assert not any("truth_tools" in m for m in mods), (f, mods)
    src = (PERC / "truth_tools.py").read_text()
    for word in ("rua.isaac", "pose_packet", "HostClient"):
        assert word not in src, word


# ---------------------------------------------------------------- react / session: the switch (mock host; default unchanged)


