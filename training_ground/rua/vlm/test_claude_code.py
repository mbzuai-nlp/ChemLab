"""Offline tests of ClaudeCodeVLM (fake runner, temp log/cache: no model call).
    python -m unittest rua.vlm.test_claude_code      (from the repo root, matterix python)"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rua.vlm import claude_code as CC


def fake_runner(calls):
    def run(argv, cwd, stdin, timeout):
        calls.append({"argv": argv, "cwd": cwd, "stdin": stdin, "files": sorted(p.name for p in Path(cwd).iterdir())})
        return {"returncode": 0, "stderr": "", "stdout": json.dumps({
            "type": "result", "subtype": "success", "is_error": False, "result": "ok " + str(len(calls)),
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 3}, "total_cost_usd": 0.01})}
    return run


class T(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.calls = []

    def vlm(self, budget=3):
        return CC.ClaudeCodeVLM(caller="B3", log_path=self.d / "log.jsonl", cache_path=self.d / "cache.jsonl",
                                workdir_root=self.d / "work", record_dir=self.d / "rec", budget_total=budget,
                                runner=fake_runner(self.calls))

    def test_call_cache_budget(self):
        v = self.vlm(budget=2)
        img = np.zeros((4, 5, 3), np.uint8)
        r = v.generate(["look", img, "and answer"], system="S")
        self.assertEqual(r.text, "ok 1")
        self.assertEqual((r.input_tokens, r.output_tokens), (15, 3))
        c = self.calls[0]
        self.assertEqual(c["files"], ["img_00.png"])            # only the image in the cwd
        self.assertIn("[image: img_00.png]", c["stdin"])
        for flag in ("--safe-mode", "--restricted", "--strict-mcp-config", "--no-session-persistence"):
            self.assertIn(flag, c["argv"])
        self.assertEqual(c["argv"][c["argv"].index("--tools") + 1], "Read")
        self.assertNotIn("--bare", c["argv"])
        self.assertNotIn("--add-dir", c["argv"])
        self.assertFalse(Path(c["cwd"]).exists())               # work dir removed after the call
        r2 = v.generate(["look", img, "and answer"], system="S")    # cache hit
        self.assertTrue(r2.cached)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(CC.calls_used(self.d / "log.jsonl"), 1)
        v.generate("second", system="S")
        with self.assertRaises(CC.BudgetExhausted):
            v.generate("third", system="S")
        self.assertEqual(len(self.calls), 2)
        rows = [json.loads(x) for x in (self.d / "log.jsonl").read_text().splitlines()]
        self.assertEqual([r["status"] for r in rows], ["reserved", "done", "cached", "reserved", "done"])

    def test_refuses_other_model_or_effort(self):
        with self.assertRaises(ValueError):
            CC.ClaudeCodeVLM(model="claude-sonnet-5-5", log_path=self.d / "l")
        with self.assertRaises(ValueError):
            self.vlm().generate("x", effort="high")

    def test_budget_and_log_cannot_escape_the_team_cap(self):
        self.assertEqual(self.vlm(budget=500).budget_total, CC.TEAM_BUDGET)
        with self.assertRaises(ValueError):                  # a real client (no fake runner) must log to the team log
            CC.ClaudeCodeVLM(log_path=self.d / "other.jsonl")

    def test_env_scrubbed(self):
        env = CC.clean_env()
        self.assertFalse([k for k in env if k.startswith("CLAUDE")])

    def test_stream_json_keeps_every_text_block(self):
        ev = [{"type": "system"},
              {"type": "assistant", "message": {"content": [{"type": "text", "text": "```python\nclass Program: pass\n```"}]}},
              {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read"}]}},
              {"type": "assistant", "message": {"content": [{"type": "text", "text": "Done."}]}},
              {"type": "result", "result": "Done.", "usage": {"output_tokens": 5}}]
        res, text = CC.parse_reply("\n".join(json.dumps(e) for e in ev))
        self.assertIn("class Program", text)
        self.assertTrue(text.endswith("Done."))
        self.assertEqual(res["usage"]["output_tokens"], 5)
        self.assertIn("--verbose", CC.command(CC.MODEL, CC.EFFORT, "s"))


if __name__ == "__main__":
    unittest.main()
