"""CPU tests of identity by place (rua.perception.places, text_world): recorded v2 detections as fixtures
(fixtures/identity_dets_v2.json: GDINO tiny + SAM 2.1 small on UE5 frames; world frame, so T_world_base = identity).

    python -m unittest rua.perception.tests.test_places
"""
from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rua.perception import places as PL
from rua.perception import text_world as TW

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
DETS = json.loads((HERE / "fixtures" / "identity_dets_v2.json").read_text())
I4 = np.eye(4)
LEDGER = {"objects": {
    "acid_2pct": {"place": "analysis_pad:P2", "type": "labware.duran_gl45_500ml_clear", "family": "reagent_bottle", "word": "bottle"},
    "cuzn_ws": {"place": "analysis_pad:P1", "type": "labware.duran_gl45_100ml_clear", "family": "reagent_bottle", "word": "bottle"},
    "qtube15_1": {"place": "quant_rack:Q1", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "qtube15_2": {"place": "quant_rack:Q2", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "qtube15_3": {"place": "quant_rack:Q3", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "qtube15_4": {"place": "quant_rack:Q4", "type": "labware.falcon_tube_15ml", "family": "tube", "word": "tube"},
    "qtube50_1": {"place": "quant_rack:Q13", "type": "labware.falcon_tube_50ml", "family": "tube", "word": "tube"}},
    "source": "test"}


def objs(key, thr=0.2):
    return [{"id": i, "xyz": d["xyz_world"], "z_top": d["z_top_world"], "extent": d["extent"], "major_m": d["major_m"],
             "score": d["score"], "_ious": d["ious"]}
            for i, d in enumerate(x for x in DETS[key]["dets"] if x["score"] >= thr and x["chemlab_keep"])]


class PlaceMapTest(unittest.TestCase):
    def setUp(self):
        self.pm = PL.load_place_map(task="l4_icp_wastewater_2")

    def test_map_is_static_layout(self):
        self.assertIsNotNone(self.pm)
        self.assertEqual(self.pm["scene"], "rua_icp121")
        P = self.pm["places"]
        self.assertEqual(P["quant_rack:Q3"]["xyz"], [-23.6175, 9.6925, 0.86])
        self.assertEqual(P["analysis_pad:P2"]["kind"], "pad")
        for k, row in P.items():                                    # every row names its source; no container prim is used
            self.assertIn("source", row)
            for cid in LEDGER["objects"]:
                self.assertNotIn("Labware_" + cid, row["source"], k)
        self.assertAlmostEqual(P["quant_rack:Q1"]["nearest_place_m"], 0.05, places=3)

    def test_place_xyz_action_frame(self):
        b = PL.PlaceBinder(self.pm, LEDGER)
        T = np.eye(4)
        T[:3, 3] = [-23.94, 0.0, 0.857]
        r = b.place_xyz("analysis_pad:P2", T)
        self.assertTrue(r["nominal"])
        np.testing.assert_allclose(r["xyz"], [0.40, 0.0, 0.005], atol=1e-4)
        self.assertIsNone(b.place_xyz("nowhere:X1", T))


class BindTest(unittest.TestCase):
    def setUp(self):
        self.b = PL.PlaceBinder(PL.load_place_map(task="l4_icp_wastewater_2"), LEDGER)

    def _right(self, r, oid, key):
        d = objs(key)[r["detection"]["id"]]
        return max(d["_ious"], key=d["_ious"].get) == oid if d["_ious"] else False

    def test_two_bottles_bound_to_the_right_one(self):
        key = "rec_start__scene__x1"
        for oid in ("acid_2pct", "cuzn_ws"):
            r = self.b.bind_detections(oid, objs(key), I4)
            self.assertTrue(r["detected"], r)
            self.assertTrue(self._right(r, oid, key), (oid, r))
            self.assertLess(r["dist_m"], PL.GATE_M)

    def test_wrist_bottle(self):
        key = "wrist_cuzn_ws_dz0.00__wrist__x1"
        r = self.b.bind_detections("cuzn_ws", objs(key), I4)
        self.assertTrue(r["detected"])
        self.assertTrue(self._right(r, "cuzn_ws", key))

    def test_neighbour_detection_not_taken(self):
        """only acid_2pct's detection offered: cuzn_ws (the next pad) must NOT bind it."""
        key = "rec_start__scene__x1"
        acid = [o for o in objs(key) if max(o["_ious"], key=o["_ious"].get, default=None) == "acid_2pct"]
        self.assertTrue(acid)
        r = self.b.bind_detections("cuzn_ws", acid, I4)
        self.assertFalse(r["detected"])
        self.assertEqual(r["xyz"], r["nominal_xyz"])

    def test_tubes_in_white_rack_fall_back_to_map(self):
        for key in ("grp_tubes__scene__x2", "wrist_qtube15_2_dz0.00__wrist__x1"):
            for oid in ("qtube15_1", "qtube15_2", "qtube15_3", "qtube15_4"):
                r = self.b.bind_detections(oid, objs(key), I4)
                self.assertFalse(r["detected"], (key, oid, r))
                self.assertTrue(r["nominal"])
                pl = self.b.places[LEDGER["objects"][oid]["place"]]["xyz"]
                np.testing.assert_allclose(r["xyz"][:2], pl[:2], atol=1e-6)
                self.assertAlmostEqual(r["xyz"][2], 0.86 + 0.1105 / 2, places=4)

    def test_unknown_id(self):
        r = self.b.bind_detections("no_such", objs("rec_start__scene__x1"), I4)
        self.assertFalse(r["detected"])
        self.assertIsNone(r["xyz"])


class CarryTest(unittest.TestCase):
    def test_pick_release(self):
        b = PL.PlaceBinder(PL.load_place_map(task="l4_icp_wastewater_2"), LEDGER)
        b.note_picked("acid_2pct")
        r = b.bind_detections("acid_2pct", objs("rec_start__scene__x1"), I4, tcp_xyz=[-23.5, 0.0, 1.2])
        self.assertEqual(r["place"], "gripper")
        self.assertFalse(r["detected"])
        np.testing.assert_allclose(r["xyz"], [-23.5, 0.0, 1.2], atol=1e-6)
        w = b.note_released("acid_2pct", [-23.383, 0.002, 0.95], I4)        # over analysis_pad:P5
        self.assertEqual(w["place"], "analysis_pad:P5")
        w = b.note_released("acid_2pct", [-23.2, 0.5, 0.95], I4)            # no map place there
        self.assertTrue(w["place"].startswith("released@"))
        self.assertIsNotNone(b.nominal_world("acid_2pct"))


class LedgerTest(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tr = {"containers_touched": {"a": {"location": {"place": "pad", "position": "P1"}, "type": "t", "family": "tube"},
                                         "b": {"location": {"place": "rack", "position": "Q2"}, "type": "t", "family": "tube"}}}
            (d / "trace.json").write_text(json.dumps(tr))
            verbs = [{"n": 1, "call": "execute", "verb": "pick", "args": ["a"], "ok": True},
                     {"n": 2, "call": "execute", "verb": "place", "args": ["clamp:C1"], "ok": True},
                     {"n": 3, "call": "instrument", "verb": "instrument", "args": [], "ok": True},
                     {"n": 4, "call": "execute", "verb": "pick", "args": ["b"], "ok": True},
                     {"n": 5, "call": "execute", "verb": "place", "args": ["pad:P3"], "ok": True}]
            row = {"task": "x", "t_start": "t0", "trace": str(d / "trace.json"), "verbs": verbs, "final_poses": {"a": [9, 9, 9]}}
            (d / "rows.jsonl").write_text(json.dumps(row) + "\n")
            L = TW.ledger("x", 5, d / "rows.jsonl")
            self.assertEqual(L["where"], {"a": "clamp:C1", "b": "gripper"})
            self.assertEqual(L["held"], "b")
            L = TW.ledger("x", 6, d / "rows.jsonl")
            self.assertEqual(L["where"]["b"], "pad:P3")
            self.assertEqual(L["objects"]["a"]["word"], "tube")


class HonestyTest(unittest.TestCase):
    """The provider's identity module and the ledger read no simulator state: no rua.isaac / truth / host imports, no pose packet."""

    def test_imports(self):
        for f in ("places.py", "text_world.py"):
            tree = ast.parse((PKG / f).read_text())
            mods = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    mods |= {a.name for a in n.names}
                elif isinstance(n, ast.ImportFrom):
                    mods.add(n.module or "")
            for m in mods:
                self.assertFalse(m.startswith("rua.isaac") or "truth" in m or m.startswith("rua.api") or m.startswith("rua.xh"),
                                 (f, m))
            src = (PKG / f).read_text()
            for word in ("pose_packet", "final_poses", "held_truth", "joints", "/rua/truth"):
                self.assertNotIn(word, src, (f, word))

    def test_tools_registered_on_detector_vision(self):
        from rua.perception.detector import DetectorPerception
        v = DetectorPerception(client=None)
        b = v.attach_places(ledger=LEDGER, place_map=PL.load_place_map(task="l4_icp_wastewater_2"))
        self.assertIsNotNone(b)
        text = v.describe()
        for t in ("place_xyz", "where_is", "bind_object", "note_picked", "note_released"):
            self.assertIn("vision." + t, text)
        self.assertEqual(v.where_is("qtube15_3")["place"], "quant_rack:Q3")


if __name__ == "__main__":
    unittest.main()
