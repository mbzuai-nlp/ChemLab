"""rua.perception.parts (door / press): fixed instrument parts and panel keys in detector mode.

Recorded UE5 frames (fixtures/parts/: depth of the fume hood's sash at several travel values, rendered by ue5_5090 from a train
scene's exported state, the sash moved in a copy of the packet; written by parts_measure.py --save-states) + the scene's place-map
instrument entry.  Truth (the values the frames were rendered at) is only in the fixture's file names.
"""
from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

import numpy as np

from rua.perception.parts import PartLocator

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures" / "parts"
I4 = np.eye(4)


def _load():
    meta = json.loads((FIX / "meta.json").read_text())
    z = np.load(FIX / "states.npz")
    return meta, z


@unittest.skipUnless((FIX / "meta.json").exists(), "fixtures not recorded")
class PartStateTest(unittest.TestCase):
    def setUp(self):
        self.meta, self.z = _load()
        self.pm = {"instruments": self.meta["instruments"]}
        self.cams = self.meta["cameras"]

    def cam(self, name, key):
        c = self.cams[name]
        return {"name": name, "K": c["K"], "T_w2c": c["T_w2c"], "depth": self.z[key]}

    def test_reads_travel_from_depth(self):
        n = 0
        for key in self.meta["keys"]:
            part, v, cn = key.split("|")
            if cn != self.meta["camera_seen"]:
                continue
            st = PartLocator(self.pm).part_state(part, self.cam(cn, key), I4)
            self.assertNotEqual(st["confidence"], "unseen", key)
            self.assertLess(abs(st["value"] - float(v)), self.meta["tol_value"], (key, st["value"]))
            n += 1
        self.assertGreaterEqual(n, 3)

    def test_unseen_when_looking_away(self):
        key = self.meta["keys"][0]
        part, _, cn = key.split("|")
        c = self.cam(cn, key)
        T = np.asarray(c["T_w2c"], float).copy()
        T[:3, :3] = -T[:3, :3]                      # turned around: the part is behind the camera
        c["T_w2c"] = T
        st = PartLocator(self.pm).part_state(part, c, I4)
        self.assertEqual(st["confidence"], "unseen")
        self.assertIsNone(st["value"])

    def test_pose_refit_recovers_a_shifted_prior(self):
        key = self.meta["keys"][0]
        part, _, cn = key.split("|")
        iid = part.split(":")[0]
        pm = json.loads(json.dumps(self.pm))
        pm["instruments"][iid]["origin_xyz"][1] += 0.02          # the map 20 mm off along the hood's width (seen by this view)
        L = PartLocator(pm)
        f = L.refine_pose(iid, self.cam(cn, key), I4)
        self.assertTrue(f["accepted"], f)
        o = np.asarray(pm["instruments"][iid]["origin_xyz"]) + np.asarray(L.refined[iid]["shift_w"])
        o0 = np.asarray(self.pm["instruments"][iid]["origin_xyz"])
        self.assertLess(float(np.linalg.norm(o - o0)), 0.008)
        self.assertEqual(L.part_xyz(part, I4)["pose_source"], "depth_fit")

    def test_pose_refit_refused_when_the_map_fits(self):
        key = self.meta["keys"][0]
        part, _, cn = key.split("|")
        L = PartLocator(self.pm)
        f = L.refine_pose(part.split(":")[0], self.cam(cn, key), I4)
        self.assertFalse(f["accepted"], f)
        self.assertEqual(L.part_xyz(part, I4)["pose_source"], "static_map")


class GeometryTest(unittest.TestCase):
    """Pure geometry on a synthetic instrument entry (no frames)."""
    PM = {"instruments": {"box_inst": {
        "origin_xyz": [1.0, 2.0, 0.9], "yaw_deg": 90.0, "tilt_deg": 0.0, "centre_asset": [0.0, 0.0, 0.2],
        "body_boxes": [{"link": "body", "c": [0.0, 0.0, 0.2], "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "h": [0.2, 0.2, 0.2]}],
        "parts": {"door": {"joint": "door_joint", "child": "door", "type": "revolute", "axis": [0.0, 0.0, 1.0],
                           "axis_point": [0.2, -0.2, 0.2], "lower": 0.0, "upper": 1.5708,
                           "leaf_boxes": [{"link": "door", "c": [0.0, -0.21, 0.2], "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "h": [0.2, 0.01, 0.2]}],
                           "handle": {"link": "door", "c": [-0.15, -0.23, 0.2], "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "h": [0.01, 0.01, 0.05],
                                      "how": "named link"}},
                  "sash": {"joint": "sash_joint", "child": "sash", "type": "prismatic", "axis": [0.0, 0.0, 1.0], "axis_point": [0, 0, 0],
                           "lower": 0.0, "upper": 0.3,
                           "leaf_boxes": [{"link": "sash", "c": [0.0, 0.21, 0.1], "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "h": [0.2, 0.01, 0.1]}]}},
        "keys": {"k1": {"kind": "joint", "gesture": "press", "point": [0.1, -0.2, 0.3], "axis": [0.0, 1.0, 0.0], "lo": [0.09, -0.205, 0.29],
                        "hi": [0.11, -0.2, 0.31], "travel_m": 0.002},
                 "k2": {"kind": "zone", "gesture": "press", "point": [0.14, -0.2, 0.3], "axis": [0.0, 1.0, 0.0], "lo": None, "hi": None,
                        "travel_m": None}}}}}

    def test_key_world_point_and_axis(self):
        T = np.eye(4)
        T[:3, 3] = [0.5, 2.0, 0.9]                     # robot base 0.5 m in front of the instrument origin along x
        r = PartLocator(self.PM).key_xyz("box_inst:k1", T)
        # yaw 90: asset (0.1, -0.2, 0.3) -> world (1.2, 2.1, 1.2) -> base (0.7, 0.1, 0.3); axis (0,1,0) -> world (-1, 0, 0)
        np.testing.assert_allclose(r["xyz"], [0.7, 0.1, 0.3], atol=1e-4)
        np.testing.assert_allclose(r["press_axis"], [-1.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(r["face_normal"], [1.0, 0.0, 0.0], atol=1e-4)
        self.assertEqual(r["pose_source"], "static_map")
        self.assertEqual(r["nearest_other_key"]["key"], "box_inst:k2")

    def test_hinge_handle_moves_on_a_circle(self):
        L = PartLocator(self.PM)
        a = L.part_xyz("box_inst:door", I4, at=0.0)
        b = L.part_xyz("box_inst:door", I4, at=1.5708)
        hp = np.asarray(a["hinge_point"])
        ra, rb = np.asarray(a["handle_xyz"]) - hp, np.asarray(b["handle_xyz"]) - hp
        self.assertAlmostEqual(float(np.hypot(*ra[:2])), float(np.hypot(*rb[:2])), places=4)
        self.assertAlmostEqual(float(ra[:2] @ rb[:2]), 0.0, places=3)        # a quarter turn
        self.assertEqual(a["kind"], "hinge")
        np.testing.assert_allclose(a["handle_at_upper"], b["handle_xyz"], atol=1e-4)

    def test_slide_handle_moves_along_axis(self):
        L = PartLocator(self.PM)
        a = L.part_xyz("box_inst:sash", I4, at=0.1)
        b = L.part_xyz("box_inst:sash", I4, at=0.25)
        np.testing.assert_allclose(np.asarray(b["handle_xyz"]) - np.asarray(a["handle_xyz"]), [0, 0, 0.15], atol=1e-6)
        self.assertEqual(a["handle_found_as"], "the part's first box (no handle box)")

    def test_unknown_names_raise(self):
        L = PartLocator(self.PM)
        with self.assertRaises(KeyError):
            L.part_xyz("box_inst:lid", I4)
        with self.assertRaises(KeyError):
            L.key_xyz("other:k1", I4)
        with self.assertRaises(ValueError):
            L.key_xyz("k1", I4)


class HonestyTest(unittest.TestCase):
    def test_imports_and_words(self):
        for f in ("parts.py",):
            src = (HERE.parent / f).read_text()
            tree = ast.parse(src)
            mods = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    mods |= {a.name for a in n.names}
                elif isinstance(n, ast.ImportFrom):
                    mods.add(n.module or "")
            self.assertLessEqual(mods, {"__future__", "math", "numpy"}, (f, mods))
            for word in ("pose_packet", "final_poses", "held_truth", "joints", "/rua/truth", "joint_value", "body_link_pos",
                         "joint_pos", "readout"):
                self.assertNotIn(word, src, (f, word))

    def test_map_builder_reads_no_live_state(self):
        src = (HERE.parent / "place_map_build.py").read_text()
        tree = ast.parse(src)
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                mods.add(n.module or "")
            elif isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
        for m in mods:
            self.assertFalse(m.startswith("rua.isaac") or "truth" in m or m.startswith("rua.api") or m.startswith("rua.xh")
                             or m.startswith("rua.frames"), m)
        # the instruments section uses only the product-geometry helpers of the frozen gestures module
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "G"}
        self.assertLessEqual(used, {"_urdf", "link_frames", "joint_info", "fixed_subtree", "handle_box", "_press_targets"}, used)
        seg = src[src.index("def instrument_geometry"):src.index("def build(")]
        for word in ("pose_packet", "joints\"", "bodies", "joint_pos"):
            self.assertNotIn(word, seg, word)

    def test_tools_on_detector_vision_and_facts(self):
        from rua.perception.places import PlaceBinder
        b = PlaceBinder({"places": {}, "labware": {}, "instruments": GeometryTest.PM["instruments"]}, {"objects": {}})
        self.assertTrue({"part_xyz", "part_state", "key_xyz"} <= set(b.tools()))
        b2 = PlaceBinder({"places": {}, "labware": {}}, {"objects": {}})
        self.assertFalse({"part_xyz", "part_state", "key_xyz"} & set(b2.tools()))
        from rua.xh import facts
        info = {"body": "franka_panda_2f", "gripper": {"width_max_m": 0.08}, "cameras": {}}
        d = facts.describe(info, backend="isaac", frame_mode="ue5_5090", perception_mode="detector", places=True, parts=True)
        self.assertIn("FIXED INSTRUMENT PARTS", d)
        t = facts.describe(info, backend="isaac", frame_mode="placeholder", perception_mode="truth", places=True, parts=True)
        self.assertNotIn("FIXED INSTRUMENT PARTS", t)
        self.assertNotIn("FIXED INSTRUMENT PARTS", facts.describe(info, backend="isaac", frame_mode="ue5_5090", perception_mode="detector",
                                                                   places=True))


if __name__ == "__main__":
    unittest.main()
