"""12-09 (round 1209_1749, CONTRACT amendment WT): whole-task pair = scheduler at the chemlab terminal + live session-mode RUA per verb.
CPU only: the attached verb episode on the mock host with a scripted fake model, the scheduler's flags and call accounting, the
executor's policy switch, instruction and live ledger.  No Isaac, no model call."""
import json
import tempfile
import types
from pathlib import Path

import pytest

from rua import api
from rua.vlm import claude_code as CC


class FakeVLM:
    provider, model = "fake", "fake-model"

    def __init__(self, replies):
        self.replies, self.seen, self.call_ids = list(replies), [], []

    def generate(self, contents, system=None, purpose=None):
        self.seen.append((contents, system, purpose))
        self.call_ids.append(f"c{len(self.seen)}")
        r = types.SimpleNamespace()
        r.text, r.input_tokens, r.output_tokens = (self.replies.pop(0) if self.replies else "no code"), 1000, 9
        return r


def test_executor_policy_session_and_instruction():
    from robot_harness.executors import rua as RE
    ex = RE.RuaExecutor(policy="session", fallback="scripted", rows_path=tempfile.mkdtemp() + "/tasks.jsonl")
    assert ex.frozen == {} and all(ex._has_rua(c) for c in ("pick", "place", "door", "press"))
    assert not any(ex._has_rua(c) for c in ("base", "pour", "uncap", "recap", "pipette", "knob", None))
    assert ex._program_id("pick") == RE.SESSION_PROGRAM_ID
    with pytest.raises(ValueError):
        RE.RuaExecutor(policy="session", session="http", host_url="http://127.0.0.1:1")
    with pytest.raises(ValueError):
        RE.RuaExecutor(policy="other")
    row = {"verb_class": "place", "args": ["press_tool_tray:T1"], "held": "press_probe_1"}
    assert RE.instruction_for(row) == "Place press_probe_1 at press_tool_tray:T1."
    assert RE.instruction_for({"verb_class": "pick", "args": ["press_probe_1"]}) == "Pick up press_probe_1."


def test_live_ledger_from_world():
    from robot_harness.executors import rua as RE
    ex = RE.RuaExecutor(policy="session", fallback="scripted", rows_path=tempfile.mkdtemp() + "/tasks.jsonl")
    ex.task_id = "no_such_task"
    C = types.SimpleNamespace
    world = C(containers={"a": C(location={"place": "bench_pad", "position": "P1"}, type_id="bottle_500", family="reagent_bottle"),
                          "b": C(location={"robot": "gripper"}, type_id="tube", family="tube")},
              robot=C(holding="b"))
    led = ex._live_ledger(world)
    assert led["where"] == {"a": "bench_pad:P1", "b": "gripper"} and led["held"] == "b"
    assert led["objects"]["a"]["word"] == "bottle"


FAKE_CLAUDE = r'''#!/usr/bin/env python3
import json, sys, time
sys.stdin.read()
for i in range(2):
    print(json.dumps({"type": "assistant", "message": {"id": "m%d" % i, "usage": {"input_tokens": 100, "output_tokens": 5},
                                                       "content": [{"type": "text", "text": "hi"}]}}), flush=True)
time.sleep(60)
'''


