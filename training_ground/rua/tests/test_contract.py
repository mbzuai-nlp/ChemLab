"""Contract self-tests (stdlib only): python3 -m unittest rua.tests.test_contract  (run from the repo root)."""
import importlib
import unittest

from rua import api, rows, splits


class Splits(unittest.TestCase):
    def test_acceptance_is_test(self):
        t = splits.test_tasks()
        self.assertEqual(len(t), 10)
        self.assertEqual(splits.split_for("l5_photooxygenation", "train"), "test")
        self.assertEqual(splits.split_for("l4_flash_isolate_1", "train"), "train")
        self.assertEqual(splits.split_for("l4_flash_isolate_1", "test_iid"), "heldout")
        with self.assertRaises(splits.SplitViolation):
            splits.assert_train("l4_leak_hunt_1/3/pick", "train")
        splits.assert_train("l4_flash_isolate_1/37/pick", "train")
        with self.assertRaises(ValueError):
            splits.task_of("l4_flash_isolate_1/pick")


class Rows(unittest.TestCase):
    def test_plumbing_flag(self):
        r = rows.make_row(step_task="a/1/pick", backend="isaac", perception_mode="truth", frame_mode="placeholder", end="done",
                          success=True)
        self.assertTrue(r["plumbing"])
        r = rows.make_row(step_task="a/1/pick", backend="isaac", perception_mode="detector", frame_mode="isaac", end="done",
                          success=True)
        self.assertFalse(r["plumbing"])
        r = rows.make_row(step_task="a/1/pick", backend="isaac", perception_mode="detector", frame_mode="isaac",
                          end="infra_error", success=False)
        self.assertIsNone(r["success"])
        with self.assertRaises(KeyError):
            rows.make_row(step_task="a/1/pick", backend="mock", perception_mode="truth", frame_mode="placeholder", end="done",
                          bogus=1)


class Skeleton(unittest.TestCase):
    def test_imports(self):
        for m in ("rua.episode", "rua.isaac.observe", "rua.isaac.truth", "rua.isaac.step_reset", "rua.isaac.checks",   # 12-19: the
                  "rua.isaac.index", "rua.vlm.claude_code",                       # Franka modules (primitives, xh benchmark/contract,
                  "rua.perception", "rua.frames", "rua.report"):                  # mock_host, evolve) are parked

            importlib.import_module(m)


if __name__ == "__main__":
    unittest.main()
