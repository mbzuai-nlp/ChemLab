"""B4 perception tests (CPU, no model, no GPU).  From the repo root:
    python -m unittest rua.perception.tests.test_perception

truth: a fake truth source / a fake /rua/truth HTTP host (rua.api.HostClient).  detector: X-Harness's own perception server
(x_harness.tools.perception_server.serve) on loopback with FAKE models (a box detector and a box-filling segmenter), a
synthetic depth image and a known camera; it proves the client, the schema and the back-projection into the action frame,
not any detector quality.
"""
from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from rua import api, frames as F, perception as PC
from rua.perception._xh import VISION_TEXT, InfrastructureError
from rua.perception.base import check_scene_graph
from rua.perception import truth as T

# camera at (0, 0, 0.5) in the action frame looking along +x (OpenCV: x right = -y, y down = -z, z forward = +x)
R = np.array([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
C = np.array([0.0, 0.0, 0.5])
T_W2C = np.eye(4)
T_W2C[:3, :3], T_W2C[:3, 3] = R, -R @ C
K = np.array([[200.0, 0, 112], [0, 200.0, 112], [0, 0, 1]])
WRIST_T = np.eye(4)
WRIST_T[:3, 3] = [0.0, 0.0, 0.3]
GEOM = {"scene": {"K": K.tolist(), "T_w2c": T_W2C.tolist(), "width": 224, "height": 224},
        "wrist": {"K": K.tolist(), "T_w2c": WRIST_T.tolist(), "width": 224, "height": 224}}
IMG = np.zeros((224, 224, 3), np.uint8)
VIAL = {"label": "vial_1", "xyz": [0.6, 0.0, 0.4], "extent": [0.03, 0.03, 0.08]}
RACK = {"label": "rack_1", "xyz": [0.6, 0.0, 0.35], "extent": [0.2, 0.1, 0.03]}


class FakeSource:
    def __init__(self):
        self.calls = []

    def __call__(self, queries, camera):
        self.calls.append((list(queries), camera))
        return {"objects": [dict(VIAL), dict(RACK)], "perception_mode": "truth"}


class Truth(unittest.TestCase):
    def make(self):
        src = FakeSource()
        return T.TruthPerception(src, cameras=lambda: GEOM), src

    def test_schema_and_flags(self):
        v, src = self.make()
        self.assertEqual((v.mode, v.flagged), ("truth", True))
        sg = v.get_scene_graph(IMG, None, K, T_W2C, ["vial_1", "rack_1"])        # depth None: placeholder frames
        check_scene_graph(sg, "truth")
        self.assertTrue(sg["flagged"])
        self.assertIsNone(sg["free_place_xyz"])
        self.assertEqual(sg["objects"][0]["z_top"], 0.44)
        rel = [r for r in sg["relations"] if r["relation"] == "on_top_of"]
        self.assertEqual(rel, [{"relation": "on_top_of", "subject": 0, "object": 1}])
        self.assertEqual(src.calls[-1], (["vial_1", "rack_1"], "scene"))
        v.get_scene_graph(IMG, None, K, WRIST_T, "vial_1")                       # camera picked by its T_w2c
        self.assertEqual(src.calls[-1][1], "wrist")
        self.assertEqual(v.stats()["mode"], "truth")

    def test_vision_surface(self):
        v, _ = self.make()
        self.assertTrue(v.describe().startswith(VISION_TEXT))
        for name in ("detect", "get_scene_graph", "track", "analyze_demo_video", "depth", "stats", "start_window"):
            self.assertTrue(callable(getattr(v, name)))

    def test_detect_projection(self):
        v, _ = self.make()
        dets = v.detect(IMG, "vial_1")
        vial = dets[0]
        # centre (0.6, 0, 0.4) -> camera (0, 0.1, 0.6) -> row 112 + 200 * 0.1 / 0.6 = 145.3, col 112
        r0, c0, r1, c1 = vial["box"]
        self.assertTrue(r0 <= 145 <= r1 and c0 <= 112 <= c1)
        self.assertLess(r1 - r0, 40)
        self.assertEqual(vial["score"], 1.0)

    def test_budget_and_inputs(self):
        v, _ = self.make()
        with self.assertRaises(ValueError):
            v.get_scene_graph(np.zeros((4, 4)), None, K, T_W2C, "vial")          # not uint8 HxWx3
        v.start_window()
        for _ in range(16):
            v.detect(IMG, "vial_1")
        with self.assertRaises(ValueError):
            v.detect(IMG, "vial_1")                                             # 17th call in one program call

    def test_bad_source_is_infra(self):
        v = T.TruthPerception(lambda q, c: {"objects": [{"label": "x"}]}, cameras=lambda: GEOM)
        with self.assertRaises(InfrastructureError):
            v.get_scene_graph(IMG, None, K, T_W2C, "x")


class TruthOverHttp(unittest.TestCase):
    """make('truth', host=HostClient, ep) against a fake host serving /rua/truth and /rua/observe."""

    def test_route(self):
        seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, body))
                if self.path == "/rua/observe":
                    reply = {"state": {}, "cameras": GEOM, "pose_packet": {}}
                else:
                    reply = {"objects": [VIAL], "relations": [], "free_place_xyz": None, "perception_mode": "truth"}
                data = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            v = PC.make("truth", host=api.HostClient("http://127.0.0.1:%d" % srv.server_address[1]), ep="e1")
            sg = v.get_scene_graph(IMG, None, K, T_W2C, ["vial_1"])
            self.assertEqual(sg["objects"][0]["label"], "vial_1")
            self.assertIn(("/rua/truth", {"ep": "e1", "queries": ["vial_1"], "camera": "scene"}), seen)
        finally:
            srv.shutdown()


class FakeModels:
    BOX = [135.0, 100.0, 155.0, 124.0]

    def detector(self, image, text, threshold):
        phrases = [text] if isinstance(text, str) else text
        return [{"box": list(self.BOX), "score": 0.9, "label": phrases[0]},
                {"box": [0.0, 0.0, 223.0, 223.0], "score": 0.4, "label": "bench"}]     # far too big: filtered

    def segmenter(self, image, boxes):
        masks = []
        for r0, c0, r1, c1 in boxes:
            m = np.zeros(image.shape[:2], bool)
            m[int(r0):int(r1) + 1, int(c0):int(c1) + 1] = True
            masks.append(m)
        return masks, [0.9] * len(masks)




if __name__ == "__main__":
    unittest.main()
