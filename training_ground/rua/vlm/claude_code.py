"""ClaudeCodeVLM(x_harness.harness.vlm.VLMClient) - Claude Opus 5.5, effort medium, through `claude -p` in an isolated
empty dir that holds only the image files of the request and the Read tool; reply cache; call log
rua/results/<RUA_ROUND>/model_calls.jsonl; never more than 80 calls that cost something in one round (RUA_VLM_BUDGET: fewer).

    vlm = ClaudeCodeVLM(caller="B3", purpose="write")
    reply = vlm.generate(["Describe the scene.", rgb_uint8], system="You control a robot.")
    reply.text, reply.input_tokens, reply.output_tokens, reply.cached

Isolation of one call (proved by the canary, scripts: python -m rua.vlm.canary):
  - cwd = a fresh empty dir /tmp/rua_vlm/<call_id>/ (mode 700) with img_00.png ... only;
  - `--tools Read` (no Bash, Edit, Write, Web*, Task ...), `--restricted` (file tools confined to the cwd; user, project
    and local settings ignored, so no hooks or permission rules of this machine), `--safe-mode` (no CLAUDE.md, memory,
    skills, plugins, hooks, MCP), `--strict-mcp-config` without --mcp-config (no MCP server), `--permission-prompts none`
    (anything that would prompt is denied), `--no-session-persistence`, `--system-prompt` (the default Claude Code
    prompt with its environment section is replaced);
  - a scrubbed environment (HOME, PATH, USER, LANG only: none of the parent session's CLAUDE_* variables).
  Never `--bare` (it needs an API key).
  Known, not removable from here: Claude Code itself adds the address of the account it runs under and an environment block
  (cwd, platform, OS version, date) to every call.  Our request text
  carries nothing about the project or the machine.
Every non-cached call writes a `reserved` line to the log under an fcntl lock before it starts (the budget count), then a
`done` / `error` line; a cache hit writes one `cached` line and costs nothing.  What the model was shown and what it
answered is kept in rua/results/<RUA_ROUND>/vlm_calls/<call_id>/ (request.txt, system.txt, img_*.png, reply.json).
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
import uuid
from pathlib import Path

from .xpath import ensure_x_harness

ensure_x_harness()
from x_harness.core.errors import InfrastructureError  # noqa: E402
from x_harness.harness.vlm import (MAX_IMAGES, ReplyCache, VLMClient, VLMError, VLMResponse,  # noqa: E402
                                   elide_images, normalize, request_key)

from rua import RESULTS, ROUND  # noqa: E402,F401  (RUA_ROUND env selects the round dir: its own log, cache and budget)

MODEL, EFFORT = "claude-opus-5-5", "medium"
# paid calls per round: 80, or lower by RUA_VLM_BUDGET (never above 80); counted in the round's own model_calls.jsonl
TEAM_BUDGET = min(80, int(os.environ.get("RUA_VLM_BUDGET") or 80))
LOG_PATH = RESULTS / "model_calls.jsonl"
CACHE_PATH = RESULTS / "vlm_cache.jsonl"
RECORD_DIR = RESULTS / "vlm_calls"
WORKDIR_ROOT = Path("/tmp/rua_vlm")          # no user name in the cwd the model is told
TIMEOUT_S = 900.0
CALLERS = ("B1", "B2", "B3", "B4", "B5", "INT")   # who asks: only a label in the log
PURPOSES = ("canary", "smoke", "write", "evolve", "rescue", "react")
# react turns (one primitive per model turn) have their own pool, RUA_REACT_BUDGET
# (default 0 = none), counted over purpose == "react" lines only; every other purpose stays in the team budget.
REACT_BUDGET = int(os.environ.get("RUA_REACT_BUDGET") or 0)


def _pool(purpose):
    return "react" if purpose == "react" else "team"
CLAUDE_BIN = shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
ENV_KEEP = ("HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM")
IMAGE_NOTE = ("The images of this request are files in your current working directory: {names}. Each [image: name] "
              "marker below shows where an image belongs. Open every image with the Read tool before you answer. You "
              "have no other files and no other tools.\n\n")
TRANSIENT = ("overloaded", "rate limit", "rate_limit", "529", "503", "502", "500", "timeout", "temporarily")


class BudgetExhausted(RuntimeError):
    """The budget of non-cached model calls of this round is used up: no call is made."""


def _read_lines(f):
    f.seek(0)
    out = []
    for line in f.read().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _used(rows, pool="team") -> int:
    return sum(1 for r in rows if r.get("status") == "reserved" and not r.get("cached") and _pool(r.get("purpose")) == pool)


def calls_used(log_path=None, pool="team") -> int:
    """Non-cached calls reserved or made so far (under the log's fcntl lock)."""
    path = Path(log_path or LOG_PATH)
    if not path.exists():
        return 0
    with open(path, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            return _used(_read_lines(f), pool)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _append(path, row, *, budget=None):
    """Append one log line under the lock; with budget, refuse (BudgetExhausted) when the count reached it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            if budget is not None:
                pool = _pool(row.get("purpose"))
                used = _used(_read_lines(f), pool)
                if used >= budget:
                    raise BudgetExhausted(f"{pool} budget of {budget} model calls is used up ({used} reserved)")
            f.seek(0, os.SEEK_END)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def render_request(messages):
    """(prompt text, [(file name, bytes)]) of normalized, elided messages: every image becomes a file and an
    [image: name] marker at its place in the text."""
    files, chunks = [], []
    multi = len(messages) > 1
    for m in messages:
        if multi:
            chunks.append("== YOUR EARLIER REPLY ==" if m["role"] == "assistant" else "== USER ==")
        for b in m["blocks"]:
            if "text" in b:
                chunks.append(b["text"])
            else:
                ext = "png" if b["mime"] == "image/png" else "jpg"
                name = f"img_{len(files):02d}.{ext}"
                files.append((name, b["image"]))
                chunks.append(f"[image: {name}]")
    text = "\n\n".join(chunks)
    if files:
        text = IMAGE_NOTE.format(names=", ".join(n for n, _ in files)) + text
    return text, files


def clean_env():
    env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
    env.setdefault("LANG", "C.UTF-8")
    return env


def command(model, effort, system):
    return [CLAUDE_BIN, "-p", "--model", model, "--effort", effort, "--safe-mode", "--restricted",
            "--tools", "Read", "--strict-mcp-config", "--permission-prompts", "none", "--no-session-persistence",
            "--output-format", "stream-json", "--verbose", "--system-prompt", system]


def parse_reply(stdout):
    """claude -p output -> (result event dict, text). stream-json (one event per line): text = EVERY assistant text block
    in order, joined by blank lines (the json format keeps only the last block: a reply whose code sat in an earlier
    block came back without it, 12-05). A single JSON object or a list (older formats, tests) is still read."""
    stdout = stdout or ""
    try:
        data = json.loads(stdout)
        events = data if isinstance(data, list) else [data]
    except ValueError:
        events = []
        for line in stdout.splitlines():
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
        if not events:
            raise ValueError("no JSON event in the output")
    result = next((d for d in reversed(events) if isinstance(d, dict) and d.get("type") == "result"), None)
    if result is None:
        result = events[-1] if len(events) == 1 and isinstance(events[0], dict) else {}
    texts = []
    for d in events:
        if isinstance(d, dict) and d.get("type") == "assistant":
            for b in (d.get("message") or {}).get("content") or []:
                if isinstance(b, dict) and b.get("type") == "text" and (b.get("text") or "").strip():
                    texts.append(b["text"])
    text = "\n\n".join(texts) if texts else (result.get("result") or "")
    return result, text


class ClaudeCodeVLM(VLMClient):
    """The only model client of the round. Model and effort are fixed (claude-opus-5-5, medium): anything else is
    refused. caller: B1..B5; purpose: canary | smoke | write | evolve | rescue (default for generate())."""

    provider = "claude_code"

    def __init__(self, model=MODEL, *, effort=EFFORT, caller="B3", purpose="write", log_path=None, cache_path=None,
                 workdir_root=None, record_dir=None, timeout=TIMEOUT_S, budget_total=TEAM_BUDGET, retries=1,
                 max_images=MAX_IMAGES, runner=None, keep_workdir=False):
        if model != MODEL or effort != EFFORT:
            raise ValueError(f"this round allows only {MODEL} at effort {EFFORT}, got {model} / {effort}")
        if caller not in CALLERS:
            raise ValueError(f"caller must be one of {CALLERS}")
        super().__init__(model, timeout=timeout, max_images=max_images, retries=retries, effort=effort)
        self.caller, self.purpose = caller, self._purpose(purpose)
        if log_path is not None and Path(log_path).resolve() != LOG_PATH.resolve() and runner is None:
            # the team budget is counted in LOG_PATH: another log is for tests only (a fake runner, no real model call)
            raise ValueError("log_path other than %s is allowed only with a fake runner (tests)" % LOG_PATH)
        self.log_path = Path(log_path or LOG_PATH)
        self.cache = ReplyCache(cache_path or CACHE_PATH)
        self.workdir_root = Path(workdir_root or WORKDIR_ROOT)
        self.record_dir = Path(record_dir or RECORD_DIR)
        self.budget_total, self.keep_workdir = min(int(budget_total), TEAM_BUDGET), bool(keep_workdir)   # never above the team cap
        self._run = runner or self._subprocess          # tests pass a fake runner: (argv, cwd, stdin, timeout) -> dict
        self.hits = self.misses = 0
        self.call_ids = []                              # every call id of this client (cached ones included)

    @staticmethod
    def _purpose(p):
        if p not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}, got {p!r}")
        return p

    def describe(self):
        return {"provider": self.provider, "model": self.model, "effort": self.effort, "transport": "claude -p",
                "cache": str(self.cache.path), "log": str(self.log_path)}

    # ---- transport
    @staticmethod
    def _subprocess(argv, cwd, stdin, timeout):
        """{"stdout", "stderr", "returncode"}; VLMError(408) on timeout (the whole process group is killed)."""
        proc = subprocess.Popen(argv, cwd=cwd, env=clean_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out, err = proc.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise VLMError(408, f"timeout after {timeout:.0f}s") from exc
        return {"stdout": out, "stderr": err, "returncode": proc.returncode}

    def _log(self, **row):
        base = {"call_id": None, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "caller": self.caller, "purpose": None,
                "model": self.model, "effort": self.effort, "request_sha": None, "n_images": 0, "cached": False,
                "status": None, "latency_s": None, "input_tokens": None, "output_tokens": None, "cost_usd": None,
                "reply_path": None, "error": None}
        base.update(row)
        return base

    def _one_call(self, call_id, purpose, key, system, prompt, files, budget_s):
        """One reserved claude -p run -> (parsed reply dict, record path)."""
        _append(self.log_path, self._log(call_id=call_id, purpose=purpose, request_sha=key, n_images=len(files),
                                         status="reserved"),
                budget=min(REACT_BUDGET, getattr(self, "react_budget", REACT_BUDGET)) if purpose == "react" else self.budget_total)
        work = self.workdir_root / call_id
        rec = self.record_dir / call_id
        self.workdir_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        work.mkdir(mode=0o700, exist_ok=False)
        rec.mkdir(parents=True, exist_ok=True)
        for name, data in files:
            (work / name).write_bytes(data)
            (rec / name).write_bytes(data)
        (rec / "request.txt").write_text(prompt, encoding="utf-8")
        (rec / "system.txt").write_text(system, encoding="utf-8")
        started = time.monotonic()
        status, err, parsed = "error", None, None
        try:
            res = self._run(command(self.model, self.effort, system), str(work), prompt, budget_s)
            try:
                data, text = parse_reply(res["stdout"])
            except (ValueError, TypeError):
                raise VLMError(520, f"claude -p rc={res.get('returncode')}: not JSON: "
                                    f"{(res.get('stdout') or '')[:200]} {(res.get('stderr') or '')[:300]}")
            usage = data.get("usage") or {}
            parsed = {
                "text": text, "last_block": data.get("result") or "",
                "input_tokens": int(sum(usage.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens",
                                                                    "cache_read_input_tokens"))),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "finish": data.get("subtype") or data.get("stop_reason"),
                "cost_usd": data.get("total_cost_usd"), "num_turns": data.get("num_turns"),
                "is_error": bool(data.get("is_error")), "permission_denials": data.get("permission_denials"),
            }
            (rec / "reply.json").write_text(json.dumps(dict(parsed, raw=data), indent=1, ensure_ascii=False),
                                            encoding="utf-8")
            if parsed["is_error"] or res.get("returncode"):
                low = parsed["text"].lower()
                code = 503 if any(t in low for t in TRANSIENT) else 520
                raise VLMError(code, f"claude -p error rc={res.get('returncode')}: {parsed['text'][:300]}")
            status = "done"
            return parsed, rec
        except VLMError as exc:
            err = str(exc)[:500]
            raise
        except OSError as exc:
            err = f"{type(exc).__name__}: {exc}"[:500]
            raise VLMError(503, err) from exc
        finally:
            p = parsed or {}
            _append(self.log_path, self._log(
                call_id=call_id, purpose=purpose, request_sha=key, n_images=len(files), status=status,
                latency_s=round(time.monotonic() - started, 2), input_tokens=p.get("input_tokens"),
                output_tokens=p.get("output_tokens"), cost_usd=p.get("cost_usd"),
                reply_path=str(rec / "reply.json") if (rec / "reply.json").exists() else None, error=err))
            if not self.keep_workdir:
                shutil.rmtree(work, ignore_errors=True)

    # ---- the one entry point
    def generate(self, contents, *, system=None, effort=None, max_tokens=None, timeout=None, retries=None,
                 purpose=None):
        """-> x_harness VLMResponse. max_tokens is ignored (the CLI has no such flag) and not part of the cache key."""
        if effort is not None and effort != EFFORT:
            raise ValueError(f"this round allows only effort {EFFORT}, got {effort}")
        purpose = self._purpose(purpose or self.purpose)
        system = str(system or "You are a careful assistant. Answer in the format asked for.")
        messages, elided = elide_images(normalize(contents), self.max_images)
        if not messages:
            raise ValueError("nothing to send")
        key = request_key(contents, system=system, effort=self.effort, max_tokens=None, model=self.model,
                          provider=self.provider)
        hit = self.cache.get(key)
        if hit is not None:
            self.hits += 1
            call_id = "c" + uuid.uuid4().hex[:12]
            self.call_ids.append(call_id)
            _append(self.log_path, self._log(call_id=call_id, purpose=purpose, request_sha=key, cached=True,
                                             status="cached", input_tokens=hit.get("input_tokens"),
                                             output_tokens=hit.get("output_tokens"), cost_usd=0.0))
            return VLMResponse(cached=True, **{k: hit.get(k) for k in ("text", "input_tokens", "output_tokens",
                                                                        "finish", "model", "provider")})
        prompt, files = render_request(messages)
        budget = float(timeout if timeout is not None else self.timeout)
        max_retries = self.retries if retries is None else int(retries)
        started, attempt = time.monotonic(), 0
        while True:
            left = budget - (time.monotonic() - started)
            if left <= 5:
                raise VLMError(408, f"timeout after {budget:.0f}s")
            call_id = time.strftime("%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
            self.call_ids.append(call_id)
            self.calls += 1
            try:
                parsed, _ = self._one_call(call_id, purpose, key, system, prompt, files, left)
                break
            except VLMError as exc:
                if not exc.retryable or attempt >= max_retries:
                    raise
                attempt += 1
                time.sleep(min(30.0, 5.0 * attempt))
        self.misses += 1
        reply = {"text": parsed["text"], "input_tokens": parsed["input_tokens"],
                 "output_tokens": parsed["output_tokens"], "finish": parsed["finish"], "model": self.model,
                 "provider": self.provider}
        self.cache.put(key, reply)
        return VLMResponse(latency_s=round(time.monotonic() - started, 3), images_elided=elided, **reply)


def budget_left(log_path=None, total=TEAM_BUDGET) -> int:
    return max(0, int(total) - calls_used(log_path))


__all__ = ["ClaudeCodeVLM", "BudgetExhausted", "calls_used", "budget_left", "MODEL", "EFFORT", "TEAM_BUDGET",
           "InfrastructureError"]
