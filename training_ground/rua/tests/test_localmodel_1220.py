"""12-20: driver-side budgets of local-model runs (rua/host2/wholetask.local_budgets, read by step_session.StepSession.run) and
the local backend's reply plumbing into the step session (no server: a fake transport)."""
from __future__ import annotations

import json
import time

from rua.host2 import step_session as SS
from rua.host2 import wholetask as WT
from rua.tests.test_wholetask_host2 import _Link

START = {"step_task": "t/1/base", "verb_class": "base", "instruction": "i", "state": {}}


class _Model:
    provider, model = "fake", "fake"

    def __init__(self, text, sleep_s=0.0):
        self.text, self.sleep_s, self.n = text, sleep_s, 0

    def generate(self, contents, system=None, purpose=None):
        self.n += 1
        time.sleep(self.sleep_s)
        return type("R", (), {"text": self.text})()


def test_local_budgets_defaults_and_env(monkeypatch):
    m = WT.local_budgets(_Model("x"))
    assert (m.verb_calls, m.verb_wall_s, m.max_tokens) == (WT.LOCAL_VERB_CALLS, WT.LOCAL_VERB_WALL_S, WT.LOCAL_REPLY_TOKENS)
    monkeypatch.setenv("RUA_LOCAL_VERB_CALLS", "3")
    monkeypatch.setenv("RUA_LOCAL_VERB_WALL_S", "0")
    m = WT.local_budgets(_Model("x"))
    assert (m.verb_calls, m.verb_wall_s) == (3, None)


def test_verb_call_cap_ends_the_step():
    m = _Model("```python\nstate()\n```")
    m.verb_calls = 3
    r = SS.StepSession(_Link("unitree_g1d_dex3"), START, m).run()
    assert m.n == 3 and r["turns"] == 3 and r["end"] == "turns_used"


def test_verb_wall_cap_ends_the_step():
    m = _Model("```python\nstate()\n```", sleep_s=0.3)
    m.verb_wall_s = 0.5
    r = SS.StepSession(_Link("unitree_g1d_dex3"), START, m).run()
    assert r["end"] == "verb_wall_cap" and 1 <= m.n <= 3


def test_no_budget_attributes_keep_the_turn_cap():
    m = _Model("```python\nstate()\n```")
    r = SS.StepSession(_Link("unitree_g1d_dex3"), START, m, turns=4).run()
    assert m.n == 4 and r["end"] == "turns_used"


def test_local_backend_reply_runs_in_the_session(tmp_path):
    from rua.vlm.local_openai import LocalOpenAIVLM

    replies = iter(["Move to the bench.\n```python\nprint(base('bench', 0.3))\n```", "```python\ndone()\n```"])        # 12-22: done() counts once a robot call's outcome was read

    def post(url, body, timeout):
        assert body["messages"][0]["role"] == "system" and "chat_template_kwargs" in body and body["max_tokens"] == WT.LOCAL_REPLY_TOKENS
        return 200, json.dumps({"choices": [{"message": {"content": next(replies)}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 20}})
    v = LocalOpenAIVLM(check_model=False, post=post, log_path=tmp_path / "l.jsonl", counter_path=tmp_path / "c.json",
                       record_dir=tmp_path / "rec")
    WT.local_budgets(v)
    link = _Link("unitree_g1d_dex3")
    r = SS.StepSession(link, START, v).run()
    assert [a["control"] for a in link.acts] == ["base", "done"] and r["end"] == "done" and r["turns"] == 2
