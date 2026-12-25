"""12-07: the obstacles tool (rua.perception.obstacles) - map boxes with openings kept, goal keep-out, clipping, the 24-box cap, depth
clusters on synthetic and recorded UE5 depth, the robot's own points, the react tool and facts text, the truth twin, honesty.
CPU only, no host, no model.   python -m pytest rua/perception/tests/test_obstacles.py -q"""
import ast
import json
import math
import unittest
from pathlib import Path

import numpy as np

from rua import api
from rua.perception.obstacles import ObstacleLocator, TruthObstacles, _trim, arm_points

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
T_WB = [[1.0, 0, 0, -18.0], [0, 1.0, 0, 0.2], [0, 0, 1.0, 0.8], [0, 0, 0, 1.0]]   # base 18 m along -x, 0.8 m up


def aabb(lo, hi):
    """[cx, cy, cz, sx, sy, sz, yaw] of an axis-aligned world box."""
    return [(a + b) / 2 for a, b in zip(lo, hi)] + [b - a for a, b in zip(lo, hi)] + [0.0]


# a fume hood standing 0.6 m in front of the base (mouth facing the robot, -x), on a bench; world frame
HOOD = {
    "bench": aabb([-17.6, -2.0, 0.0], [-16.1, 2.4, 0.86]),
    "worktop": aabb([-17.45, -0.45, 0.86], [-16.75, 0.85, 0.90]),
    "wall_l": aabb([-17.45, 0.85, 0.86], [-16.75, 0.87, 2.2]),
    "wall_r": aabb([-17.45, -0.47, 0.86], [-16.75, -0.45, 2.2]),
    "back": aabb([-16.77, -0.45, 0.86], [-16.75, 0.85, 2.2]),
    "top": aabb([-17.45, -0.45, 2.18], [-16.75, 0.85, 2.2]),
    "fascia": aabb([-17.47, -0.45, 1.75], [-17.43, 0.85, 2.2]),
}


def hood_map():
    items = {"Articulations_Equipment_hood": {"kind": "instrument", "boxes": [HOOD[k] for k in ("worktop", "wall_l", "wall_r", "back",
                                                                                              "top", "fascia")], "source": "test"},
             "RigidObjects_Prop_bench_fume_hood": {"kind": "bench", "boxes": [HOOD["bench"]], "source": "test"}}
    return {"places": {}, "labware": {}, "obstacles": {"items": items}}


def obs_of(cameras=None, tcp=(0.25, 0.0, 0.45), q=None, holding=False):
    return {"base": {"T_world_base": T_WB}, "tcp": {"xyz": list(tcp), "quat_xyzw": [1.0, 0.0, 0.0, 0.0], "holding": holding,
                                                      "gripper_opening_m": 0.08},
            "joints": None if q is None else {"q": list(q) + [0.04, 0.04]}, "cameras": cameras or {}}


def inside_any(p, boxes, tol=0.0):
    for b in boxes:
        a = math.radians(b["yaw_deg"])
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        L = (np.asarray(p, float) - np.asarray(b["center"])) @ R
        if (np.abs(L) <= np.asarray(b["size"]) / 2 + tol).all():
            return True
    return False


def render_depth(boxes_base, K, T_w2c, H=120, W=160):
    """Depth (uint16 mm) of axis-aligned base-frame boxes [(lo, hi)] seen by a pinhole camera (slab ray casting)."""
    T = np.asarray(T_w2c, float)
    Rc, tc = T[:3, :3], T[:3, 3]
    C = -Rc.T @ tc
    vv, uu = np.mgrid[0:H, 0:W]
    d = np.stack([(uu + 0.5 - K[0][2]) / K[0][0], (vv + 0.5 - K[1][2]) / K[1][1], np.ones_like(uu, float)], -1).reshape(-1, 3)
    db = d @ Rc                                         # base-frame ray directions with cam-z = 1
    best = np.full(len(db), np.inf)
    for lo, hi in boxes_base:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (np.asarray(lo) - C) / db
            t2 = (np.asarray(hi) - C) / db
        tmin = np.nanmax(np.minimum(t1, t2), 1)
        tmax = np.nanmin(np.maximum(t1, t2), 1)
        hit = (tmax >= tmin) & (tmax > 0)
        best = np.where(hit & (tmin < best), np.maximum(tmin, 0), best)
    z = np.where(np.isfinite(best), best, 0.0).reshape(H, W)
    return np.round(z * 1000).astype(np.uint16)


def look_at(eye, target):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    dn = np.cross(f, r)
    R = np.stack([r, dn, f])                            # rows: camera x (right), y (down), z (forward) in the base frame
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, -R @ eye
    return T


class MapBoxesTest(unittest.TestCase):
    def setUp(self):
        self.L = ObstacleLocator(hood_map())


    def test_bench_clipped_to_region(self):
        r = self.L.obstacles(obs_of(), [0.45, 0.0, 0.3])
        bench = [b for b in r["boxes"] if "bench" in b["name"]]
        self.assertEqual(len(bench), 1)
        self.assertLess(bench[0]["size"][1], 4.4)        # 4.4 m long bench cut to the region
        lo, hi = np.asarray(r["region"]["min"]), np.asarray(r["region"]["max"])
        c, s = np.asarray(bench[0]["center"]), np.asarray(bench[0]["size"])
        self.assertTrue((c - s / 2 >= lo - 1e-6).all() and (c + s / 2 <= hi + 1e-6).all())

    def test_goal_inside_a_box_is_trimmed_free(self):
        target = [0.8, 0.2, 0.08]                        # 2 cm over the work surface top (base z 0.1 = world 0.9)
        r = self.L.obstacles(obs_of(), target)
        self.assertFalse(inside_any(target, r["boxes"]))
        self.assertTrue(inside_any([0.8, 0.2, 0.0], r["boxes"]))    # the bench / worktop under it is still there
        c, h = _trim(np.zeros(3), np.array([0.5, 0.5, 0.5]), 0.0, np.array([-0.1, -0.1, 0.4]), np.array([0.1, 0.1, 0.6]))
        self.assertAlmostEqual(float(c[2] + h[2]), 0.4, places=6)    # cut below the keep-out (largest slab)

    def test_cap_and_order(self):
        items = {"Prop_many": {"kind": "prop", "boxes": [aabb([-17.6 + 0.01 * i, -0.1, 0.9], [-17.592 + 0.01 * i, -0.08, 1.0])
                                                          for i in range(40)], "source": "test"}}
        L = ObstacleLocator({"obstacles": {"items": items}})
        r = L.obstacles(obs_of(), [0.6, -0.1, 0.25], margin_m=0.3)
        self.assertEqual(r["n"], 24)
        self.assertTrue(any("cap" in d["why"] for d in r["dropped"]))
        kept = max(d["dist_to_path_m"] for d in r["details"])
        self.assertTrue(all(d["dist_m"] >= kept - 1e-9 for d in r["dropped"] if "cap" in d["why"]))

    def test_no_obstacles_section(self):
        L = ObstacleLocator({"places": {}})
        self.assertFalse(L.available)
        r = L.obstacles(obs_of(), [0.5, 0, 0.3])
        self.assertEqual(r["n"], 0)
        self.assertTrue(r["notes"])


class DepthTest(unittest.TestCase):
    K = [[120.0, 0, 80.0], [0, 120.0, 60.0], [0, 0, 1.0]]

    def scene(self):
        bench = ([0.3, -0.8, -0.9], [1.0, 0.8, 0.06])     # base frame: bench top at z 0.06
        bottle = ([0.55, 0.15, 0.06], [0.61, 0.21, 0.26])
        other = ([0.55, -0.25, 0.06], [0.61, -0.19, 0.16])
        T = look_at([0.0, 0.0, 0.9], [0.6, 0.0, 0.1])
        cam = {"K": np.array(self.K), "T_w2c": T, "depth": render_depth([bench, bottle, other], self.K, T), "rgb": None}
        items = {"RigidObjects_Prop_bench_x": {"kind": "bench", "boxes": [aabb([b - o for b, o in zip(bench[0], [18.0, -0.2, -0.8])],
                                                                               [b - o for b, o in zip(bench[1], [18.0, -0.2, -0.8])])],
                                               "source": "test"}}
        return ObstacleLocator({"obstacles": {"items": items}}), cam

    def test_unexplained_things_become_boxes(self):
        L, cam = self.scene()
        r = L.obstacles(obs_of({"scene": cam}, tcp=(0.2, 0.0, 0.5)), [0.6, -0.05, 0.12])
        seen = [b for b in r["boxes"] if b["name"].startswith("seen:")]
        self.assertEqual(len(seen), 2, r["boxes"])
        self.assertTrue(any(inside_any([0.58, 0.18, 0.2], [b], 0.01) for b in seen))      # the tall bottle
        self.assertTrue(any(inside_any([0.58, -0.22, 0.1], [b], 0.01) for b in seen))     # the short one
        self.assertGreater(r["depth"]["scene"]["explained_by_map"], 100)                 # the bench top is the map's
        for b in seen:                                   # grown down to the bench top (their backs are hidden)
            self.assertLess(b["center"][2] - b["size"][2] / 2, 0.075)

    def test_target_itself_is_not_boxed(self):
        L, cam = self.scene()
        r = L.obstacles(obs_of({"scene": cam}, tcp=(0.2, 0.0, 0.5)), [0.58, 0.18, 0.16], margin_m=0.3)  # pick the bottle (the other one inside the wider region)
        seen = [b for b in r["boxes"] if b["name"].startswith("seen:")]
        self.assertEqual(len(seen), 1)
        self.assertGreater(r["depth"]["scene"]["target_keepout"], 0)
        self.assertFalse(inside_any([0.58, 0.18, 0.16], r["boxes"]))

    def test_robot_points_are_the_robot(self):
        q = [0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785]
        pts = arm_points(q)
        P = np.r_[pts[2:-1], [[-0.18, 0.0, 0.05]], [[0.9, 0.9, 0.9]]]   # joint chain, the base casting behind the axis, a far point
        rob, held = ObstacleLocator.robot_mask(P, q, None, None, False, 0.0)
        self.assertTrue(rob[:-1].all())
        self.assertFalse(rob[-1])
        self.assertAlmostEqual(float(pts[1][2]), 0.333, places=6)


class WiringTest(unittest.TestCase):
    def test_binder_tool_and_facts(self):
        from rua.perception.places import PlaceBinder
        from rua.xh import facts
        b = PlaceBinder(hood_map(), {"objects": {}})
        self.assertIn("obstacles", b.tools())
        self.assertNotIn("obstacles", PlaceBinder({"places": {}, "labware": {}}, {"objects": {}}).tools())
        info = {"body": "franka_panda_2f", "gripper": {"width_max_m": 0.08}, "cameras": {}}
        d = facts.describe(info, backend="isaac", frame_mode="ue5_5090", perception_mode="detector", places=True, obstacles=True)
        self.assertIn("OBSTACLE BOXES FOR A PLANNED MOVE (detector mode)", d)
        t = facts.describe(info, backend="isaac", frame_mode="placeholder", perception_mode="truth", obstacles=True)
        self.assertIn("OBSTACLE BOXES FOR A PLANNED MOVE (truth mode", t)
        self.assertNotIn("detector mode)", t)
        self.assertNotIn("OBSTACLE BOXES", facts.describe(info, backend="isaac", frame_mode="placeholder", perception_mode="truth"))


    def test_truth_twin(self):
        class TV:
            def __init__(self):
                self.windows = 0

            def start_window(self):
                self.windows += 1

            def get_scene_graph(self, image, depth, K, T, queries):
                return {"objects": [{"id": "a", "xyz": [0.5, 0.1, 0.1], "extent": [0.05, 0.05, 0.1]},
                                    {"id": "target", "xyz": [0.6, 0.0, 0.1], "extent": [0.05, 0.05, 0.1]}]}
        v = TV()
        t = TruthObstacles(hood_map(), v, ids=["a", "target"])
        cam = {"rgb": None, "depth": None, "K": np.eye(3), "T_w2c": np.eye(4)}
        r = t.obstacles(obs_of({"scene": cam, "wrist": cam}), [0.6, 0.0, 0.1])
        names = [b["name"] for b in r["boxes"]]
        self.assertIn("truth:a", names)
        self.assertNotIn("truth:target", names)
        self.assertTrue(r["flagged"])
        self.assertEqual(v.windows, 2)


class HonestyTest(unittest.TestCase):
    def test_imports_and_words(self):
        src = (HERE.parent / "obstacles.py").read_text()
        tree = ast.parse(src)
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module or "")
        self.assertLessEqual(mods, {"__future__", "math", "time", "numpy"}, mods)
        for word in ("pose_packet", "final_poses", "held_truth", "/rua/truth", "joint_value", "body_link_pos", "joint_pos", "readout",
                     "rua.isaac", "diagnostics"):
            self.assertNotIn(word, src, word)

    def test_builder_section_reads_no_poses(self):
        src = (HERE.parent / "place_map_build.py").read_text()
        seg = src[src.index("def obstacles_section"):src.index("def add_obstacles")]
        for word in ("pose_packet", "joint_pos", "joints\"", "\"pose\"]"):
            self.assertNotIn(word, seg, word)


if __name__ == "__main__":
    unittest.main()
