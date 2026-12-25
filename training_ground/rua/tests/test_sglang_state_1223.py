"""where the server keeps a conversation's recurrent state: in front of everything the next turn no longer has (sglang_plugin/rua_sglang_speed.py, RUA_SGLANG_AHEAD).
run4's servers choked because the close view's caption (65 to 118 tokens) lies between the kept state and the picture."""
import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

RL = Path(__file__).resolve().parents[1] / "rl_lab"
GRID = 64


def plugin(monkeypatch, ahead=None):
    rc = types.ModuleType("sglang.srt.runtime_context")
    rc.mamba_cache_chunk_size = lambda: GRID
    for name, m in (("sglang", types.ModuleType("sglang")), ("sglang.srt", types.ModuleType("sglang.srt")), ("sglang.srt.runtime_context", rc)):
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.delenv("RUA_SGLANG_AHEAD", raising=False)
    if ahead is not None:
        monkeypatch.setenv("RUA_SGLANG_AHEAD", str(ahead))
    spec = importlib.util.spec_from_file_location("rua_sglang_speed_t", RL / "sglang_plugin/rua_sglang_speed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kept(mod, have, first, seen=None):
    req = types.SimpleNamespace(multimodal_inputs=types.SimpleNamespace(mm_items=[types.SimpleNamespace(offsets=[(first, first + 170)]), types.SimpleNamespace(offsets=[(first + 300, first + 470)])]),
                                prefix_indices=range(have), mamba_branching_seqlen=seen)
    assert mod.state_before_pictures(lambda self, r: "sglang", None, req) == "sglang"          # its own work follows
    return req.mamba_branching_seqlen


def test_default_is_as_before(monkeypatch):
    for ahead in (None, "", 16):
        mod = plugin(monkeypatch, ahead)
        for first in range(4000, 4200):
            assert kept(mod, 3392, first) == 3392 + (first - 16 - 3392) // GRID * GRID


@pytest.mark.parametrize("own", (65, 89, 118))
def test_128_lies_in_front_of_this_turns_words(monkeypatch, own):
    mod, old = plugin(monkeypatch, 128), plugin(monkeypatch)
    behind = 0
    for first in range(4000, 4200):
        assert first - 128 - GRID < kept(mod, 3392, first) <= first - own
        behind += kept(old, 3392, first) > first - own
    assert behind > 0                                          # the old place: behind the words that change, for some prompts at least


def test_near_and_seen(monkeypatch):
    mod = plugin(monkeypatch, 128)
    assert kept(mod, 3392, 3392 + 150) is None                  # nothing of a whole grid step to keep
    assert kept(mod, 0, 6000, seen=3392) == 3392                # a long shared beginning without a state comes first
    assert kept(mod, 0, 6000, seen=5800) == (6000 - 128) // GRID * GRID


def test_restart_keeps_it():
    text = (RL / "serve_policy.sh").read_text()
    line = next(x for x in text.splitlines() if x.lstrip().startswith('"QWEN_LORA_SLOTS=$SLOTS"'))
    assert '"RUA_SGLANG_AHEAD=${RUA_SGLANG_AHEAD:-16}"' in line and "server.env" in line          # loop.py starts a server again with server.env as its environment
    assert subprocess.run(["bash", "-n", str(RL / "serve_policy.sh")], env=dict(os.environ)).returncode == 0
