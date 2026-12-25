"""12-07: the model-backend switch (CONTRACT.md section 5a).

    vlm = make_vlm(backend_name(cli_value), caller="INT", purpose="react")
    model_record(vlm)   -> {"provider", "model", ...} for rows.py 'model'
    pool_used(vlm, "react"), pool_budget(vlm, "react")

backend: "claude_code" (default: Opus 5.5 medium through Claude Code, rua/vlm/claude_code.py) | "local_qwen" (a local SGLang
server, rua/vlm/local_openai.py + serve_qwen.sh).  Chosen by an explicit flag (--model-backend) or env RUA_VLM_BACKEND; anything
else is refused.
"""
from __future__ import annotations

import os

BACKENDS = ("claude_code", "local_qwen")
DEFAULT_BACKEND = "claude_code"


def backend_name(value=None):
    name = value or os.environ.get("RUA_VLM_BACKEND") or DEFAULT_BACKEND
    if name not in BACKENDS:
        raise ValueError(f"model backend must be one of {BACKENDS}, got {name!r}")
    return name


def make_vlm(backend, *, caller="INT", purpose="react", **kw):
    if backend_name(backend) == "local_qwen":
        from .local_openai import LocalOpenAIVLM
        return LocalOpenAIVLM(caller=caller, purpose=purpose, **kw)
    from .claude_code import ClaudeCodeVLM
    return ClaudeCodeVLM(caller=caller, purpose=purpose, **kw)


def model_record(vlm):
    """Which model produced a row: provider + model (+ settings).  None only when there is no model client."""
    if vlm is None:
        return None
    rec = getattr(vlm, "model_record", None)
    if callable(rec):
        return rec()
    return {"provider": getattr(vlm, "provider", None), "model": getattr(vlm, "model", None),
            "effort": getattr(vlm, "effort", None)}


def model_tag(vlm):
    """Short id for program_id: 'claude-opus-5-5-medium' (unchanged for Opus) or 'local_qwen:Qwen3.5-9B'."""
    if getattr(vlm, "provider", None) == "claude_code":
        return f"{vlm.model}-{vlm.effort}"
    return f"{getattr(vlm, 'provider', '?')}:{getattr(vlm, 'model', '?')}"


def pool_used(vlm, pool):
    if getattr(vlm, "provider", None) == "local_qwen":
        from .local_openai import calls_used
        return calls_used(vlm.counter_path, pool=pool)
    from .claude_code import calls_used
    return calls_used(pool=pool)


def pool_budget(vlm, pool):
    if getattr(vlm, "provider", None) == "local_qwen":
        return vlm.react_budget if pool == "react" else vlm.budget_total
    from .claude_code import REACT_BUDGET
    return min(REACT_BUDGET, getattr(vlm, "react_budget", REACT_BUDGET)) if pool == "react" else vlm.budget_total
