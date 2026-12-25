"""(RUA_ONE_POLICY, rl_lab/policy.py): a trained try stays with the policy of its first reply while the server has it; 0 = as before; frozen tries as before."""
import json

import pytest

from rua.rl_lab import policy as P

OK = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop", "response_token_ids": [1], "logprobs": {"content": [{"logprob": -0.1, "token": "hi"}]}, "meta_info": {}}],
      "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


def _run(tmp_path, monkeypatch, on, plays):
    """plays: [(adapters the server shows, context of a new try or None)] -> (policy asked for in each call, policy written in each row, client)"""
    now, sent = {"has": plays[0][0]}, []
    monkeypatch.setattr(P, "ONE_POLICY", on)
    monkeypatch.setattr(P.RLPolicy, "_models", lambda self: [{"id": "m", "max_model_len": 262144}] + [{"id": a, "parent": "m"} for a in now["has"]])
    monkeypatch.setenv("RL_MODEL", "m")
    monkeypatch.setattr(P.time, "sleep", lambda s: None)

    def post(url, body, timeout):
        sent.append(body.get("lora_path"))
        return 200, json.dumps(OK)
    p = P.RLPolicy(tmp_path, post=post, patience_s=1000)
    p.stray_s = 0.0
    for i, (has, ctx) in enumerate(plays):
        now["has"] = has
        if ctx is not None:
            p.context(**ctx)
        p.generate([f"x{i}"])
    rows = [json.loads(x)["meta"]["policy"] for x in (tmp_path / "samples.jsonl").read_text().splitlines()]
    return sent, rows, p


PLAYS = [(["it_0006", "it_0007"], {"k": 1}), (["it_0007", "it_0008"], None), (["it_0007", "it_0008"], None), (["it_0007", "it_0008"], {"k": 2})]


def test_off_is_as_before(tmp_path, monkeypatch):
    sent, rows, _p = _run(tmp_path, monkeypatch, False, PLAYS)
    assert sent == rows == ["it_0007", "it_0008", "it_0008", "it_0008"]


def test_a_try_keeps_its_policy_and_the_next_one_takes_the_newest(tmp_path, monkeypatch):
    sent, rows, p = _run(tmp_path, monkeypatch, True, PLAYS)
    assert sent == rows == ["it_0007", "it_0007", "it_0007", "it_0008"] and p.strayed is None


def test_policy_gone_from_the_server(tmp_path, monkeypatch):
    sent, rows, p = _run(tmp_path, monkeypatch, True, [(["it_0007"], {"k": 1}), (["it_0008", "it_0009"], None), (["it_0008", "it_0009", "it_0010"], None)])
    assert sent == rows == ["it_0007", "it_0009", "it_0009"] and p.strayed is None          # goes on with the newest, and stays with that one


def test_frozen_tries_untouched(tmp_path, monkeypatch):
    plays = [(["it_0001", "it_0007"], {"k": 1, "frozen": "it_0001"}), (["it_0001", "it_0008"], None), (["it_0001", "it_0008"], {"k": 2, "frozen": None}), (["it_0001", "it_0008", "it_0009"], None)]
    sent, rows, p = _run(tmp_path, monkeypatch, True, plays)
    assert sent == rows == ["it_0001", "it_0001", "it_0008", "it_0008"] and p.strayed is None


@pytest.mark.parametrize("on", [False, True])
def test_no_adapters_at_all(tmp_path, monkeypatch, on):
    sent, rows, _p = _run(tmp_path, monkeypatch, on, [([], {"k": 1}), ([], None)])
    assert sent == [None, None] and rows == ["base", "base"]
