"""Offline tests of LocalOpenAIVLM and the backend switch (fake endpoint, temp log/counter/cache: no server, no model call).
    python -m pytest rua/vlm -q"""
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from rua import rows as R
from rua.vlm import backends as VB
from rua.vlm import claude_code as CC
from rua.vlm import local_openai as L
from x_harness.core.errors import InfrastructureError


def fake_post(calls, *, status=200, text=None):
    def post(url, body, timeout):
        calls.append({"url": url, "body": body, "timeout": timeout})
        if text is not None:
            return status, text
        return 200, json.dumps({
            "choices": [{"message": {"content": 'ok\n```json\n{"tool": "observe"}\n```', "reasoning_content": "hmm"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "reasoning_tokens": 20,
                      "prompt_tokens_details": {"cached_tokens": 0, "image_tokens": 104}}})
    return post


class T(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.calls = []

    def vlm(self, post=None, **kw):
        kw.setdefault("record_dir", self.d / "rec")
        return L.LocalOpenAIVLM(log_path=self.d / "log.jsonl", counter_path=self.d / "count.json",
                                cache_path=self.d / "cache.jsonl", post=post or fake_post(self.calls),
                                check_model=False, context_length=131072, **kw)

    def log(self):
        return [json.loads(x) for x in (self.d / "log.jsonl").read_text().splitlines()]

    def test_request_reply_and_log(self):
        v = self.vlm()
        img = np.full((4, 5, 3), 7, np.uint8)
        r = v.generate(["look", img, "and answer"], system="S", purpose="react")
        self.assertTrue(r.text.endswith("```"))
        self.assertNotIn("hmm", r.text)                           # the thinking is not the answer
        self.assertEqual((r.input_tokens, r.output_tokens, r.model, r.provider), (120, 30, "Qwen3.5-9B", "local_qwen"))
        b = self.calls[0]["body"]
        self.assertEqual(self.calls[0]["url"], "http://127.0.0.1:18980/v1/chat/completions")
        self.assertEqual(b["messages"][0], {"role": "system", "content": "S"})
        parts = b["messages"][1]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "image_url", "text"])
        url = parts[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/png;base64,"))
        self.assertTrue(base64.b64decode(url.split(",", 1)[1]).startswith(b"\x89PNG"))
        self.assertEqual(b["chat_template_kwargs"], {"enable_thinking": False})   # default off (12-07 measurement)
        self.assertEqual((b["temperature"], b["top_p"], b["max_tokens"]), (1.0, 1.0, L.MAX_TOKENS))
        rows = self.log()
        self.assertEqual([x["status"] for x in rows], ["reserved", "done"])
        done = rows[1]
        self.assertEqual((done["input_tokens"], done["output_tokens"], done["reasoning_tokens"], done["n_images"]),
                         (120, 30, 20, 1))
        self.assertEqual((done["model"], done["provider"], done["purpose"]), ("Qwen3.5-9B", "local_qwen", "react"))
        self.assertIsNotNone(done["latency_s"])
        rec = Path(done["reply_path"]).parent
        self.assertEqual(sorted(p.name for p in rec.iterdir()), ["img_00.png", "reply.json", "request.txt", "system.txt"])
        self.assertEqual(json.loads((rec / "reply.json").read_text())["reasoning"], "hmm")
        self.assertEqual(L.calls_used(self.d / "count.json", pool="react"), 1)
        self.assertEqual(L.calls_used(self.d / "count.json", pool="team"), 0)

    def test_context_overflow_is_loud_and_not_retried(self):
        msg = json.dumps({"object": "error", "message": "Requested token count exceeds the model's maximum context length "
                                                        "of 131072 tokens.", "code": 400})
        v = self.vlm(post=fake_post(self.calls, status=400, text=msg), retries=3)
        with self.assertRaises(L.ContextOverflow) as cm:
            v.generate("x" * 10, system="S")
        self.assertIsInstance(cm.exception, InfrastructureError)  # never scored as a model failure
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.log()[-1]["status"], "error")

    def test_transient_error_retried(self):
        seq = [(503, "busy"), None]

        def post(url, body, timeout):
            self.calls.append(body)
            s = seq.pop(0)
            return s if s else fake_post([])(url, body, timeout)
        with mock.patch.object(L.time, "sleep"):
            r = self.vlm(post=post, retries=1).generate("hi", system="S")
        self.assertEqual(r.output_tokens, 30)
        self.assertEqual(len(self.calls), 2)

    def test_budget_pools(self):
        v = self.vlm(react_budget=1, budget_total=5)
        v.generate("one", system="S", purpose="react")
        with self.assertRaises(CC.BudgetExhausted):               # the same class the react loop catches
            v.generate("two", system="S", purpose="react")
        v.generate("team call", system="S", purpose="smoke")      # the other pool is untouched
        self.assertEqual(len(self.calls), 2)

    def test_cache_off_by_default_and_per_model(self):
        v = self.vlm()
        v.generate("same", system="S")
        v.generate("same", system="S")
        self.assertEqual(len(self.calls), 2)                      # sampling: no cache unless asked
        a = self.vlm(cache=True)
        a.generate("same", system="S")
        self.assertTrue(a.generate("same", system="S").cached)
        self.assertEqual(len(self.calls), 3)
        b = self.vlm(cache=True, model="Qwen3.5-4B")              # same cache file, other model: no hit
        self.assertFalse(b.generate("same", system="S").cached)
        c = self.vlm(cache=True, thinking=True)                   # other settings: no hit
        self.assertFalse(c.generate("same", system="S").cached)
        self.assertEqual(len(self.calls), 5)

    def test_loopback_only_and_purpose(self):
        with self.assertRaises(ValueError):
            self.vlm(base_url="http://10.0.0.5:18980/v1")
        with self.assertRaises(ValueError):
            self.vlm().generate("x", purpose="train")

    def test_backend_switch(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RUA_VLM_BACKEND", None)
            self.assertEqual(VB.backend_name(None), "claude_code")      # default unchanged
            os.environ["RUA_VLM_BACKEND"] = "local_qwen"
            self.assertEqual(VB.backend_name(None), "local_qwen")
            self.assertEqual(VB.backend_name("claude_code"), "claude_code")   # the flag wins
            with self.assertRaises(ValueError):
                VB.backend_name("gpt")
        v = self.vlm()
        self.assertEqual(VB.model_tag(v), "local_qwen:Qwen3.5-9B")
        self.assertEqual(VB.model_record(v)["provider"], "local_qwen")
        opus = CC.ClaudeCodeVLM(caller="INT", log_path=self.d / "o.jsonl", cache_path=self.d / "oc.jsonl",
                                runner=lambda *a: None)
        self.assertEqual(VB.model_tag(opus), "claude-opus-5-5-medium")    # program_id of Opus react rows unchanged
        self.assertEqual(VB.model_record(opus), {"provider": "claude_code", "model": "claude-opus-5-5", "effort": "medium"})
        v.generate("x", system="S", purpose="react")
        self.assertEqual(VB.pool_used(v, "react"), 1)
        self.assertEqual(VB.pool_budget(v, "react"), v.react_budget)

    def test_row_carries_model(self):
        row = R.make_row("step", step_task="a/1/pick", end="done", backend="mock", perception_mode="truth",
                         frame_mode="placeholder", model=VB.model_record(self.vlm()))
        self.assertEqual(row["model"]["model"], "Qwen3.5-9B")
        self.assertIsNone(R.make_row("step", end="done", backend="mock", perception_mode="truth",
                                     frame_mode="placeholder")["model"])


if __name__ == "__main__":
    unittest.main()
