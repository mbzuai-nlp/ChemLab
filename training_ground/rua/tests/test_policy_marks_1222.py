"""12-22: a reply with the server's picture mark in it must not break the next calls, and a request the server always fails on ends the verb, not the simulator."""
import json

import pytest

from rua.rl_lab import policy as P
from rua.vlm.local_openai import VLMError


def test_marks_are_text():
    assert P.plain("a <image> b </image>") == "a < image> b </image>"
    assert P.plain("<|vision_start|><|image_pad|><|im_end|>") == "< |vision_start|>< |image_pad|>< |im_end|>"
    assert P.plain("x < 3 and y > 2, <tool_call> r['status'] <= 1") == "x < 3 and y > 2, <tool_call> r['status'] <= 1"
    chat = [{"role": "system", "content": "s <image>"}, {"role": "user", "content": [{"type": "text", "text": "t <image>"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,<image>"}}]}]
    out = P.plain_chat(chat)
    assert out[0]["content"] == "s < image>" and out[1]["content"][0]["text"] == "t < image>"
    assert out[1]["content"][1] is chat[1]["content"][1] and chat[0]["content"] == "s <image>"          # pictures untouched, the caller's chat too


def _policy(tmp_path, monkeypatch, answers):
    sent = []

    def post(url, body, timeout):
        sent.append(body)
        return answers(len(sent))
    monkeypatch.setattr(P.RLPolicy, "_models", lambda self: [{"id": "m", "max_model_len": 262144}])
    p = P.RLPolicy(tmp_path, post=post, patience_s=1000)
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    return p, sent


def test_same_text_sent_and_kept(tmp_path, monkeypatch):
    ok = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop", "response_token_ids": [1], "logprobs": {"content": [{"logprob": -0.1, "token": "hi"}]}, "meta_info": {}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    p, sent = _policy(tmp_path, monkeypatch, lambda n: (200, json.dumps(ok)))
    p.generate(["look at <image> here"], system="you see")
    row = json.loads((tmp_path / "samples.jsonl").read_text().splitlines()[-1])
    assert "< image>" in json.dumps(sent[-1]["messages"]) and "<image>" not in json.dumps(sent[-1]["messages"])
    assert "< image>" in json.dumps(row["messages"]) and "<image>" not in json.dumps(row["messages"])


def test_always_500_gives_up(tmp_path, monkeypatch):
    p, sent = _policy(tmp_path, monkeypatch, lambda n: (500, json.dumps({"message": "An exception occurred while loading multimodal data"})))
    with pytest.raises(VLMError):
        p.generate(["x"], retries=0)
    assert len(sent) == P.SAME_500


def test_server_away_is_waited_for(tmp_path, monkeypatch):
    ok = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop", "response_token_ids": [1], "logprobs": {"content": [{"logprob": -0.1, "token": "hi"}]}, "meta_info": {}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
    p, sent = _policy(tmp_path, monkeypatch, lambda n: (503, "away") if n < 20 else (200, json.dumps(ok)))
    p.generate(["x"])
    assert len(sent) == 20
