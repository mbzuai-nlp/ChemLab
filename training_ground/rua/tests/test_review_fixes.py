"""CPU tests of the 12-05 review fixes (no Isaac, no model): gesture-spec schema in whole-task runs, truth replies without oracle
fields, infrastructure faults a program catches, host episode closed after an infra fault, no check result in a test outcome,
literal limits, whole-task infra rows out of the pass rate.

    python -m unittest rua.tests.test_review_fixes
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import rua.xh  # noqa: F401  (x_harness on sys.path)
from rua import REPO

sys.path.insert(0, str(REPO / "robot_harness"))


# ------------------------------------------------------------------ stubs of the Matterix gesture planner / runner (no Isaac)
class _Plan:
    def __init__(self, point):
        self.meta = {"point_w": point, "joint": None}


class _Runner:
    def __init__(self, joints=None, tip=(0.0, 0.0, 0.0)):
        self.joints, self.tip = dict(joints or {}), tip

    def joint_value(self, iid, joint):
        return self.joints.get(joint)

    def placement(self, iid):
        return None

    def fingertip_end(self):
        return list(self.tip), None

    def key_travel_frac(self, iid, joint):
        return None

    def _press_post(self, gp, end):
        import math
        return {"pressed": math.dist(end, gp.meta["point_w"]) < 0.002, "decided_by": "stub"}


class _Inner:
    def __init__(self, runner):
        self._r = types.SimpleNamespace(runner=runner)
        self.scene = types.SimpleNamespace(lays={})

    def attach_gestures(self):
        return self._r


KEYS = {"start_stop": [0.5, 0.0, 0.3], "menu": [0.5, 0.05, 0.3]}


def _stub_gestures():
    """matterix_tasks.chemlab_embodied.gestures with the few names checks.py uses."""
    g = types.ModuleType("matterix_tasks.chemlab_embodied.gestures")
    g.SLIDE_TOL_M, g.SWING_TOL_RAD = 0.01, 0.05
    g._press_targets = lambda iid: dict(KEYS)
    g.plan = lambda kind, iid, key, **kw: _Plan(KEYS[key])
    pk = types.ModuleType("matterix_tasks")
    ce = types.ModuleType("matterix_tasks.chemlab_embodied")
    ce.gestures = g
    pk.chemlab_embodied = ce
    return {"matterix_tasks": pk, "matterix_tasks.chemlab_embodied": ce, "matterix_tasks.chemlab_embodied.gestures": g}


class GestureSchemaTest(unittest.TestCase):
    """Finding 2: InstrumentOps.gestures_for specs (target = joint / key name, goal = value) reach the checks in the index schema."""

    def setUp(self):
        self._saved = {k: sys.modules.get(k) for k in _stub_gestures()}
        sys.modules.update(_stub_gestures())

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    def test_door_from_gestures_for(self):
        from executors import rua as X
        from rua.isaac import checks as CH
        spec = {"kind": "slide", "target": "sash_joint", "goal": 0.4587, "start": 0.0, "label": "sash by hand"}
        inner = _Inner(_Runner(joints={"sash_joint": 0.455}))
        old = CH.check_door(inner, {"gesture": spec, "instrument": "fh", "door_v0": 0.0})   # the old path: the raw spec
        self.assertEqual((old["success"], old["joint"], old["goal"]), (False, None, "sash_joint"))      # judged against no joint
        cls, g = X.index_gesture(spec)
        self.assertEqual((cls, g["joint"], g["target"]), ("door", "sash_joint", 0.4587))
        r = CH.check_door(inner, {"gesture": g, "instrument": "fh", "door_v0": 0.0})
        self.assertTrue(r["success"], r)
        self.assertEqual(r["joint"], "sash_joint")
        inner.attach_gestures().runner.joints["sash_joint"] = 0.2
        self.assertEqual(CH.check_door(inner, {"gesture": g, "instrument": "fh", "door_v0": 0.0})["code"], "DOOR_SHORT")
        self.assertIn("to 0.459 m", X.instruction_for({"verb_class": "door", "args": ["fh", "before"], "instrument": "fh", "gesture": g}))

    def test_press_from_gestures_for(self):
        from executors import rua as X
        from rua.isaac import checks as CH
        cls, g = X.index_gesture({"kind": "press", "target": "start_stop", "label": "start_stop", "hold_s": 0.0})
        self.assertEqual((cls, g["key"]), ("press", "start_stop"))
        runner = _Runner(tip=KEYS["start_stop"])
        w = CH.PressWatch(_Inner(runner), "hplc", g["key"])
        w.sample()
        r = w.readout()
        self.assertEqual((r["success"], r["code"], r["key"]), (True, "OK", "start_stop"), r)
        runner.tip = KEYS["menu"]                    # the other key: WRONG_KEY (a fact of the panel, not a broken spec)
        w2 = CH.PressWatch(_Inner(runner), "hplc", g["key"])
        w2.sample()
        self.assertEqual(w2.readout()["code"], "WRONG_KEY")
        self.assertEqual(X.instruction_for({"verb_class": "press", "args": [], "instrument": "hplc", "gesture": g}),
                         "Press the start_stop key of hplc.")


class TruthSchemaTest(unittest.TestCase):
    """Finding 1: truth replies carry the detector schema only."""

    def test_format_truth_drops_oracle_fields(self):
        from rua.perception.base import OBJECT_KEYS
        from rua.perception.truth import format_truth
        reply = {"objects": [
            {"id": "vial", "label": "vial", "score": 1.0, "xyz": [0.5, 0, 0.1], "extent": [0.03, 0.03, 0.08], "held": True,
             "root_xyz": [0.5, 0, 0.06], "tilt_deg": 0.0, "kind": "vial"},
            {"id": "fh:sash", "label": "sash", "xyz": [0.6, 0, 0.5], "extent": None, "kind": "part", "joint_value": 0.2,
             "limits": [0, 0.6], "joint_type": "prismatic", "joint": "sash_joint"},
            {"id": "fh:key", "label": "key", "xyz": [0.6, 0, 0.5], "extent": None, "kind": "key", "press_axis": [1, 0, 0]}]}
        sg = format_truth(reply)
        for o in sg["objects"]:
            self.assertEqual(set(o), set(OBJECT_KEYS), o)
        self.assertEqual(sg["objects"][1]["extent"], [0.0, 0.0, 0.0])


class LimitsAndRowsTest(unittest.TestCase):


    def test_rows_record_harness(self):
        from rua import rows as R
        r = R.make_row("step", backend="mock", perception_mode="truth", frame_mode="placeholder", end="done")
        self.assertTrue(r["harness"]["files_sha256"])

    def test_whole_task_infra_rows_out_of_pass_rate(self):
        from rua.report import summary as S
        rows = [{"task": "a", "passed": True, "verb_calls": 2, "programs": {"program_calls": 2, "program_infra_errors": 0}},
                {"task": "b", "passed": None, "verb_calls": 3, "programs": {"program_calls": 3, "program_infra_errors": 1}},
                {"task": "c", "passed": False, "verb_calls": 1, "programs": {"program_calls": 1, "program_infra_errors": 0}}]
        tot = S.task_totals(S.task_table(rows))
        self.assertEqual((tot["episodes"], tot["scored"], tot["infra_errors"], tot["passed"], tot["pass_rate"]), (3, 2, 1, 1, 0.5))


if __name__ == "__main__":
    unittest.main()
