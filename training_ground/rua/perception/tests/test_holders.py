"""CPU tests of things in holders (rua.perception.holders + PlaceBinder.bind_in_holder) on RECORDED UE5 frames (scene rua_icp121_real,
12-06): depth + the Grounding DINO tiny / SAM 2.1 masks of the query 'rack' (tests/fixtures/holders/, made by
`python -m rua.perception.holders_measure fixtures --cache DIR`).  Truth (tube centres, the applied rack motion) is in the fixtures
for judging only; it is never given to the locator.

    python -m unittest rua.perception.tests.test_holders
"""
from __future__ import annotations

import ast
import json
import math
import unittest
from pathlib import Path

import numpy as np

from rua.perception import holders as HO
from rua.perception import places as PL

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures" / "holders"
PM = PL.load_place_map(scene="rua_icp121")
LEDGER = {"objects": {
    "qtube15_1": {"place": "quant_rack:Q1", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "qtube15_2": {"place": "quant_rack:Q2", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "qtube15_3": {"place": "quant_rack:Q3", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "qtube15_4": {"place": "quant_rack:Q4", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "ghost": {"place": "quant_rack:Q7", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"}},
    "source": "test"}


def load(key):
    meta = json.loads((FIX / (key + ".json")).read_text())
    z = np.load(FIX / (key + ".npz"))
    h, w = [int(x) for x in z["shape"]]
    masks = np.unpackbits(z["masks"], axis=-1)[..., :w].astype(bool)
    dets = [dict(d, mask=m) for d, m in zip(meta["dets"], masks)]
    cam = {"rgb": np.zeros((h, w, 3), np.uint8), "depth": z["depth"], "K": meta["K"], "T_w2c": meta["T_w2c"]}
    return meta, cam, dets


def true_origin(meta):
    o = np.asarray(PM["holders"][meta["holder"]]["origin_xyz"], float)
    m = meta.get("holder_motion") or {}
    return o + np.array([*(m.get("t_xy") or (0.0, 0.0)), 0.0]), PM["holders"][meta["holder"]]["yaw_deg"] + (m.get("yaw_deg") or 0.0)


class FakeVision:
    """Stands in for the detector Perception: returns the recorded masks for the holder query."""

    def __init__(self, dets):
        self.dets, self.calls = dets, []

    def detect_masks(self, image, text, threshold=None):
        self.calls.append(text)
        return self.dets

    def get_scene_graph(self, *a, **k):
        self.calls.append("scene_graph")
        return {"objects": []}


class HolderFitTest(unittest.TestCase):
    def setUp(self):
        self.loc = HO.HolderLocator(PM)

    def check_pose(self, key, tol_m=0.006, tol_deg=2.0):
        meta, cam, dets = load(key)
        res = self.loc.observe(meta["holder"], cam, meta["T_world_base"], dets=dets)
        o, yaw = true_origin(meta)
        self.assertEqual(res["pose"]["pose_source"], "holder_fit", res["pose"]["fit"])
        self.assertLess(np.hypot(*(np.asarray(res["pose"]["xyz"][:2]) - o[:2])), tol_m)
        self.assertLess(abs(((res["pose"]["yaw_deg"] - yaw) + 180) % 360 - 180), tol_deg)
        return meta, res

    def occupancy_right(self, meta, res):
        for place, s in res["slots"].items():
            truth = any(np.hypot(t["xyz_world"][0] - s["slot_xyz"][0], t["xyz_world"][1] - s["slot_xyz"][1]) < 0.01
                        and t["xyz_world"][2] < 5 for t in meta["truth_tubes"].values())
            self.assertEqual(s["occupied"], truth, (meta["key"], place, s["evidence"]))

    def test_unmoved(self):
        meta, res = self.check_pose("hold_quant_r15__scene__x1")
        self.occupancy_right(meta, res)
        q2 = res["slots"]["quant_rack:Q2"]
        t = meta["truth_tubes"]["qtube15_2"]["xyz_world"]
        self.assertEqual(q2["xy_source"], "depth_blob")
        self.assertLess(np.hypot(q2["xyz"][0] - t[0], q2["xyz"][1] - t[1]), 0.008)

    def test_rack_moved_50mm_followed(self):
        meta, res = self.check_pose("mv_quant_r15_t50__scene__x1")
        self.occupancy_right(meta, res)
        t = meta["truth_tubes"]["qtube15_3"]["xyz_world"]
        s = res["slots"]["quant_rack:Q3"]
        mp = PM["places"]["quant_rack:Q3"]["xyz"]
        self.assertGreater(np.hypot(mp[0] - t[0], mp[1] - t[1]), 0.045)        # the map is off by the displacement
        self.assertLess(np.hypot(s["xyz"][0] - t[0], s["xyz"][1] - t[1]), 0.008)  # the tool follows the rack

    def test_rack_turned_30deg(self):
        meta, res = self.check_pose("mv_quant_r15_r30__scene__x1")
        self.occupancy_right(meta, res)

    def test_removed_tube_slot_reads_empty(self):
        meta, res = self.check_pose("rm_quant_r15__scene__x1")
        self.occupancy_right(meta, res)
        gone = [k for k, t in meta["truth_tubes"].items() if t["xyz_world"][2] > 5]
        self.assertEqual(len(gone), 1)

    def test_wrist_moved(self):
        meta, res = self.check_pose("mvw_quant_r15_t50__wrist__x1", tol_m=0.008)

    def test_no_detection_falls_back_flagged(self):
        meta, cam, dets = load("mv_quant_r15_t50__scene__x1")
        res = self.loc.observe(meta["holder"], cam, meta["T_world_base"], dets=[])
        self.assertEqual(res["pose"]["pose_source"], "static_map")
        self.assertFalse(res["ok"])
        self.assertTrue(all(s["slot_source"] == "static_map" for s in res["slots"].values()))

    def test_bad_fit_refused(self):
        meta, cam, dets = load("hold_quant_r15__scene__x1")
        P, _, _ = HO.backproject(cam["depth"], np.asarray(cam["K"]), np.asarray(meta["T_world2c"]))
        o = np.asarray(PM["holders"]["quant_r15"]["origin_xyz"])
        band = (P[:, 2] > o[2] + 0.01) & (P[:, 2] < o[2] + 0.08)
        blob = P[band][:200].copy()
        blob[:, :2] = o[:2] + np.random.default_rng(1).uniform(-0.2, 0.2, (len(blob), 2))   # scattered: no rack footprint
        f = self.loc.fit(blob, "quant_r15")
        self.assertFalse(f["ok"])

    def test_general_holders(self):
        """Every holder of the map with a seat table is served (racks, the ICP tube holders); nothing keyed on a task's names."""
        kinds = {v.get("class") for v in self.loc.holders.values()}
        self.assertTrue({"tube_rack", "tube_holder"} <= kinds)
        self.assertIn("shimadzu_icpe9800:sample", self.loc.slot_of)
        src = (HERE.parent / "holders.py").read_text()
        for word in ("qtube", "quant_r15", "quant_rack", "icp121", "-23.5"):
            self.assertNotIn(word, src)


class BindInHolderTest(unittest.TestCase):
    def test_bind_object_holder_depth(self):
        meta, cam, dets = load("mv_quant_r15_t50__scene__x1")
        fv = FakeVision(dets)
        b = PL.PlaceBinder(PM, LEDGER, fv)
        r = b.bind_object("qtube15_2", cam, meta["T_world_base"])
        self.assertTrue(r["detected"])
        self.assertEqual(r["source"], "holder_depth")
        self.assertEqual(fv.calls, ["rack"])                   # one vision call; the family-word query is not needed
        t = np.asarray(meta["truth_tubes"]["qtube15_2"]["xyz_world"])
        Tb = np.asarray(meta["T_world_base"])
        tw = (Tb @ np.r_[r["xyz"], 1.0])[:3]
        self.assertLess(np.hypot(*(tw[:2] - t[:2])), 0.008)
        self.assertGreater(np.hypot(*(np.asarray(r["nominal_xyz"][:2]) - (np.linalg.inv(Tb) @ np.r_[t, 1])[:2])), 0.045)

    def test_bind_object_empty_slot(self):
        meta, cam, dets = load("hold_quant_r15__scene__x1")
        fv = FakeVision(dets)
        b = PL.PlaceBinder(PM, LEDGER, fv)
        r = b.bind_object("ghost", cam, meta["T_world_base"])  # the ledger says Q7; nothing stands there
        self.assertFalse(r["detected"])
        self.assertIs(r["occupied"], False)
        self.assertEqual(r["holder"]["pose_source"], "holder_fit")
        self.assertIn("EMPTY", r["reason"])


class HonestyTest(unittest.TestCase):
    def test_imports_and_words(self):
        for f in ("holders.py",):
            tree = ast.parse((HERE.parent / f).read_text())
            mods = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    mods |= {a.name for a in n.names}
                elif isinstance(n, ast.ImportFrom):
                    mods.add(n.module or "")
            for m in mods:
                self.assertFalse(m.startswith("rua.isaac") or "truth" in m or m.startswith("rua.api") or m.startswith("rua.xh")
                                 or m.startswith("rua.frames"), (f, m))
            src = (HERE.parent / f).read_text()
            for word in ("pose_packet", "final_poses", "held_truth", "joints", "/rua/truth", "truth_tubes"):
                self.assertNotIn(word, src, (f, word))


if __name__ == "__main__":
    unittest.main()
