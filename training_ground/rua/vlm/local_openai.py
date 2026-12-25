"""12-07: LocalOpenAIVLM - a LOCAL model (default Qwen3.5-9B on SGLang, rua/vlm/serve_qwen.sh) behind the same calling interface
the react loop uses from rua/vlm/claude_code.py:

    vlm = LocalOpenAIVLM(caller="INT", purpose="react")            # base_url http://127.0.0.1:18980/v1 (RUA_LOCAL_URL)
    reply = vlm.generate(["text", rgb_uint8, "more text"], system="...", purpose="react")
    reply.text, reply.input_tokens, reply.output_tokens, reply.model, reply.provider ("local_qwen")

What is the same as ClaudeCodeVLM: generate(contents, system=, purpose=) -> x_harness VLMResponse; purposes; two call pools
(react / team) with budgets; one log line per call (status, seconds, tokens in / out); vlm.call_ids, .calls, .hits, .misses,
.react_budget.  What differs, on purpose:
  * own log, own budget counter, own cache file (RESULTS/model_calls_local.jsonl, .local_budget.json, vlm_cache_local.jsonl):
    a local call never counts against the Opus budgets and an Opus reply is never a hit here (and back);
  * the cache is OFF by default (RL rollouts sample: the same prompt must give a fresh sample); with cache=True the key holds
    provider, model, system, sampling settings, thinking switch, every text part and the bytes of every image;
  * the transport is the OpenAI-compatible chat API (images as base64 PNG data URLs), loopback only, no key;
  * a prompt that does not fit the server's context (prompt + max_tokens > context length) raises ContextOverflow (an
    InfrastructureError: the episode is never scored) - the server refuses with 400 and nothing is truncated silently;
  * thinking (Qwen <think>) is OFF by default (RUA_LOCAL_THINKING=1 or thinking=True turns it on; see THINKING); when on,
    the server's reasoning parser splits it off: reply.text is the answer only, the thinking is kept in the call record and
    its token count in the log (output_tokens counts both).
Budgets: RUA_LOCAL_BUDGET (team pool) and RUA_LOCAL_REACT_BUDGET (react pool), default 1,000,000 each (a local call is free;
the pools exist so that a run can be bounded the same way).
"""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from .xpath import ensure_x_harness

ensure_x_harness()
from x_harness.harness.vlm import (MAX_IMAGES, ReplyCache, VLMClient, VLMError, VLMResponse,  # noqa: E402
                                   elide_images, normalize)

from rua import RESULTS  # noqa: E402

PROVIDER = "local_qwen"
DEFAULT_URL = os.environ.get("RUA_LOCAL_URL") or "http://127.0.0.1:18980/v1"
DEFAULT_MODEL = os.environ.get("RUA_LOCAL_MODEL") or "Qwen3.5-9B"
LOG_PATH = RESULTS / "model_calls_local.jsonl"
COUNTER_PATH = RESULTS / ".local_budget.json"
CACHE_PATH = RESULTS / "vlm_cache_local.jsonl"
RECORD_DIR = RESULTS / "vlm_calls_local"
PURPOSES = ("canary", "smoke", "write", "evolve", "rescue", "react")
CALLERS = ("B1", "B2", "B3", "B4", "B5", "INT")
TEAM_BUDGET = int(os.environ.get("RUA_LOCAL_BUDGET") or 1_000_000)
REACT_BUDGET = int(os.environ.get("RUA_LOCAL_REACT_BUDGET") or 1_000_000)
MAX_TOKENS = int(os.environ.get("RUA_LOCAL_MAX_TOKENS") or 8192)
# thinking OFF by default (12-07 offline replay of 177 train turns: one valid call 72 % without thinking vs 51 % with it, 4.8 s vs
# 17 s median per turn at 32 in flight; with thinking the call was mostly written unfenced after </think>).  RUA_LOCAL_THINKING=1.
THINKING = (os.environ.get("RUA_LOCAL_THINKING") or "0") == "1"
TIMEOUT_S = 900.0
# sampling: the policy's own distribution by default (as the text-RL rollouts: T 1.0, top_p 1.0, top_k off)
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
OVERFLOW_MARKS = ("context length", "maximum context", "longer than the model")


from .claude_code import BudgetExhausted  # noqa: E402  (the same class: the react loop catches one BudgetExhausted)


class ContextOverflow(VLMError):
    """The prompt (+ max_tokens) does not fit the served context length; never retried, never truncated."""

    def __init__(self, message):
        super().__init__(413, message)

    @property
    def retryable(self):
        return False


def _pool(purpose):
    return "react" if purpose == "react" else "team"


def _reserve(counter_path, pool, budget):
    """One call reserved in the pool's counter (O(1), under an fcntl lock); BudgetExhausted at the budget."""
    p = Path(counter_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            try:
                c = json.loads(f.read() or "{}")
            except ValueError:
                c = {}
            used = int(c.get(pool) or 0)
            if used >= budget:
                raise BudgetExhausted(f"local {pool} budget of {budget} model calls is used up ({used} reserved)")
            c[pool] = used + 1
            f.seek(0)
            f.truncate()
            f.write(json.dumps(c))
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def calls_used(counter_path=None, pool="team") -> int:
    p = Path(counter_path or COUNTER_PATH)
    if not p.exists():
        return 0
    with open(p, encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        try:
            return int((json.loads(f.read() or "{}")).get(pool) or 0)
        except ValueError:
            return 0
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _append(path, row):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def http_post(url, body, timeout):
    """(status, text) of one JSON POST to the loopback server; 408 on timeout, 503 when unreachable."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except TimeoutError as exc:
        raise VLMError(408, f"timeout after {timeout:.0f}s") from exc
    except (urllib.error.URLError, OSError) as exc:
        if isinstance(getattr(exc, "reason", None), TimeoutError):
            raise VLMError(408, f"timeout after {timeout:.0f}s") from exc
        raise VLMError(503, f"local model server unreachable: {exc}") from exc


def chat_messages(messages, system):
    """normalized, elided x_harness messages -> OpenAI chat messages (images as PNG/JPEG data URLs, in place)."""
    out = [{"role": "system", "content": str(system)}] if system else []
    for m in messages:
        out.append({"role": m["role"], "content": [
            {"type": "text", "text": b["text"]} if "text" in b else
            {"type": "image_url", "image_url": {"url": f"data:{b['mime']};base64,{base64.b64encode(b['image']).decode()}"}}
            for b in m["blocks"]]})
    return out


def cache_key(messages, *, system, model, provider, settings):
    h = hashlib.sha256(json.dumps([provider, model, system, settings], sort_keys=True).encode())
    for m in messages:
        h.update(b"\x00" + m["role"].encode())
        for b in m["blocks"]:
            if "text" in b:
                h.update(b"\x01" + b["text"].encode())
            else:
                h.update(b"\x02" + b["mime"].encode() + hashlib.sha256(b["image"]).digest())
    return h.hexdigest()


class LocalOpenAIVLM(VLMClient):
    """A local OpenAI-compatible chat endpoint (SGLang) as the RUA model.  provider 'local_qwen'."""

    provider = PROVIDER

    def __init__(self, model=None, *, base_url=None, caller="INT", purpose="react", thinking=THINKING, max_tokens=MAX_TOKENS,
                 sampling=None, context_length=None, log_path=None, counter_path=None, cache=False, cache_path=None,
                 record=True, record_dir=None, timeout=TIMEOUT_S, budget_total=TEAM_BUDGET, react_budget=REACT_BUDGET,
                 retries=1, max_images=MAX_IMAGES, post=None, check_model=True):
        if caller not in CALLERS:
            raise ValueError(f"caller must be one of {CALLERS}")
        super().__init__(model or DEFAULT_MODEL, timeout=timeout, max_tokens=max_tokens, max_images=max_images,
                         retries=retries)
        self.base_url = (base_url or DEFAULT_URL).rstrip("/")
        host = self.base_url.split("://", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost", "[::1]"):
            raise ValueError(f"the local backend talks to a loopback server only, got {self.base_url}")
        self.caller, self.purpose = caller, self._purpose(purpose)
        self.thinking = bool(thinking)
        self.sampling = dict(SAMPLING, **(sampling or {}))
        self.log_path = Path(log_path or LOG_PATH)
        self.counter_path = Path(counter_path or COUNTER_PATH)
        self.cache = ReplyCache(cache_path or CACHE_PATH) if cache else None
        self.record, self.record_dir = bool(record), Path(record_dir or RECORD_DIR)
        self.budget_total, self.react_budget = int(budget_total), int(react_budget)
        self._http = post or http_post                      # tests pass a fake: (url, body, timeout) -> (status, text)
        self.context_length = context_length
        self.server = None
        if check_model:
            self.server = self.server_info()
            self.context_length = self.context_length or self.server.get("max_model_len")
        self.hits = self.misses = 0
        self.call_ids = []
        self.effort = None

    @staticmethod
    def _purpose(p):
        if p not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}, got {p!r}")
        return p

    # ---- identity
    def server_info(self):
        """GET /models of the server: the served model must be this client's model (a wrong server is an infra fault)."""
        try:
            with urllib.request.urlopen(self.base_url + "/models", timeout=10) as r:
                data = json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise VLMError(503, f"local model server {self.base_url} not reachable: {exc}") from exc
        models = {m.get("id"): m for m in data.get("data") or []}
        if self.model not in models:
            raise VLMError(503, f"server {self.base_url} serves {sorted(models)}, not {self.model}")
        return models[self.model]

    def settings(self):
        return {"thinking": self.thinking, "max_tokens": self.max_tokens, **self.sampling}

    def describe(self):
        return {"provider": self.provider, "model": self.model, "base_url": self.base_url, "transport": "openai chat",
                "context_length": self.context_length, **self.settings()}

    def model_record(self):
        """What a result row records about the model (rows.py 'model')."""
        return {"provider": self.provider, "model": self.model, "thinking": self.thinking, **self.sampling,
                "max_tokens": self.max_tokens}

    # ---- one call
    def _body(self, chat, max_tokens):
        body = {"model": self.model, "messages": chat, "max_tokens": int(max_tokens), "stream": False,
                "chat_template_kwargs": {"enable_thinking": self.thinking}, "separate_reasoning": True}
        for k, v in self.sampling.items():
            if v is not None:
                body[k] = v
        return body

    def _log(self, **row):
        base = {"call_id": None, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "caller": self.caller, "purpose": None,
                "provider": self.provider, "model": self.model, "base_url": self.base_url, "thinking": self.thinking,
                "request_sha": None, "n_images": 0, "cached": False, "status": None, "latency_s": None,
                "input_tokens": None, "output_tokens": None, "reasoning_tokens": None, "cached_tokens": None,
                "finish": None, "reply_path": None, "error": None}
        base.update(row)
        return base

    def _one_call(self, call_id, purpose, key, chat, n_images, budget_s, max_tokens):
        _reserve(self.counter_path, _pool(purpose),
                 self.react_budget if purpose == "react" else self.budget_total)
        _append(self.log_path, self._log(call_id=call_id, purpose=purpose, request_sha=key, n_images=n_images,
                                         status="reserved"))
        rec = self.record_dir / call_id
        started = time.monotonic()
        status, err, parsed = "error", None, None
        try:
            status_code, text = self._http(self.base_url + "/chat/completions", self._body(chat, max_tokens), budget_s)
            if status_code != 200:
                low = (text or "").lower()
                if status_code == 400 and any(m in low for m in OVERFLOW_MARKS):
                    raise ContextOverflow(f"prompt does not fit the served context ({self.context_length}): {text[:400]}")
                raise VLMError(status_code, (text or "")[:500])
            try:
                data = json.loads(text)
            except ValueError as exc:
                raise VLMError(502, f"the reply is not JSON: {text[:200]}") from exc
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = data.get("usage") or {}
            parsed = {"text": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                      "input_tokens": int(usage.get("prompt_tokens") or 0),
                      "output_tokens": int(usage.get("completion_tokens") or 0),
                      "reasoning_tokens": usage.get("reasoning_tokens"),
                      "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                      "image_tokens": (usage.get("prompt_tokens_details") or {}).get("image_tokens"),
                      "finish": choice.get("finish_reason")}
            if self.record:
                rec.mkdir(parents=True, exist_ok=True)
                (rec / "reply.json").write_text(json.dumps(dict(parsed, model=self.model, provider=self.provider,
                                                                settings=self.settings()), indent=1, ensure_ascii=False))
            status = "done"
            return parsed
        except VLMError as exc:
            err = str(exc)[:500]
            raise
        finally:
            p = parsed or {}
            _append(self.log_path, self._log(
                call_id=call_id, purpose=purpose, request_sha=key, n_images=n_images, status=status,
                latency_s=round(time.monotonic() - started, 3), input_tokens=p.get("input_tokens"),
                output_tokens=p.get("output_tokens"), reasoning_tokens=p.get("reasoning_tokens"),
                cached_tokens=p.get("cached_tokens"), finish=p.get("finish"),
                reply_path=str(rec / "reply.json") if self.record and parsed else None, error=err))

    def _record_request(self, call_id, messages, system):
        rec = self.record_dir / call_id
        rec.mkdir(parents=True, exist_ok=True)
        chunks, k = [], 0
        for m in messages:
            for b in m["blocks"]:
                if "text" in b:
                    chunks.append(b["text"])
                else:
                    name = f"img_{k:02d}.{'png' if b['mime'] == 'image/png' else 'jpg'}"
                    (rec / name).write_bytes(b["image"])
                    chunks.append(f"[image: {name}]")
                    k += 1
        (rec / "request.txt").write_text("\n\n".join(chunks), encoding="utf-8")
        (rec / "system.txt").write_text(str(system or ""), encoding="utf-8")

    # ---- the one entry point (same signature as ClaudeCodeVLM.generate)
    def generate(self, contents, *, system=None, effort=None, max_tokens=None, timeout=None, retries=None, purpose=None):
        """-> x_harness VLMResponse (text = the answer without the thinking).  effort is accepted and ignored (no such knob
        here; thinking is the constructor's switch)."""
        purpose = self._purpose(purpose or self.purpose)
        system = str(system or "You are a careful assistant. Answer in the format asked for.")
        messages, elided = elide_images(normalize(contents), self.max_images)
        if not messages:
            raise ValueError("nothing to send")
        use_tokens = int(max_tokens or self.max_tokens)
        settings = dict(self.settings(), max_tokens=use_tokens)
        key = cache_key(messages, system=system, model=self.model, provider=self.provider, settings=settings)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None and hit.get("model") == self.model and hit.get("provider") == self.provider:
                self.hits += 1
                call_id = "c" + uuid.uuid4().hex[:12]
                self.call_ids.append(call_id)
                _append(self.log_path, self._log(call_id=call_id, purpose=purpose, request_sha=key, cached=True,
                                                 status="cached", input_tokens=hit.get("input_tokens"),
                                                 output_tokens=hit.get("output_tokens")))
                return VLMResponse(cached=True, **{k: hit.get(k) for k in ("text", "input_tokens", "output_tokens",
                                                                            "finish", "model", "provider")})
        chat = chat_messages(messages, system)
        n_images = sum(1 for m in messages for b in m["blocks"] if "image" in b)
        budget = float(timeout if timeout is not None else self.timeout)
        max_retries = self.retries if retries is None else int(retries)
        started, attempt = time.monotonic(), 0
        while True:
            left = budget - (time.monotonic() - started)
            if left <= 1:
                raise VLMError(408, f"timeout after {budget:.0f}s")
            call_id = time.strftime("%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            self.call_ids.append(call_id)
            self.calls += 1
            if self.record:
                self._record_request(call_id, messages, system)
            try:
                parsed = self._one_call(call_id, purpose, key, chat, n_images, left, use_tokens)
                break
            except VLMError as exc:
                if not exc.retryable or attempt >= max_retries:
                    raise
                attempt += 1
                time.sleep(min(10.0, 2.0 * attempt))
        self.misses += 1
        reply = {"text": parsed["text"], "input_tokens": parsed["input_tokens"], "output_tokens": parsed["output_tokens"],
                 "finish": parsed["finish"], "model": self.model, "provider": self.provider}
        if self.cache is not None:
            self.cache.put(key, reply)
        resp = VLMResponse(latency_s=round(time.monotonic() - started, 3), images_elided=elided, **reply)
        resp.reasoning = parsed["reasoning"]                 # extra attributes (not in the x_harness dataclass fields)
        resp.reasoning_tokens, resp.cached_tokens = parsed["reasoning_tokens"], parsed["cached_tokens"]
        resp.call_id = call_id
        return resp


__all__ = ["LocalOpenAIVLM", "BudgetExhausted", "ContextOverflow", "calls_used", "PROVIDER", "DEFAULT_URL", "DEFAULT_MODEL",
           "TEAM_BUDGET", "REACT_BUDGET"]
