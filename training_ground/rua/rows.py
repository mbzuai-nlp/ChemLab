"""Result rows (CONTRACT.md section 6): one JSON line per episode.  Everyone who writes a row uses make_row / append_row."""
from __future__ import annotations

import fcntl
import json
import time

STEP_ROW_KEYS = (
    "kind", "round", "ts", "step_task", "task", "n", "verb_class", "split", "backend", "host_run",
    "program_id", "evolution_round", "exec_mode", "perception_mode", "frame_mode", "plumbing",
    "success", "readout", "end", "primitives", "primitive_counts", "model_calls", "model_call_ids",
    "sim_s", "wall_s", "reset_wall_s", "error", "harness",
    "gate",          # round 2: evolution gate of the program ("ungated_latest"; None = the old max_regressions=0 gate)
    "takeover",      # round 3: semi_online only - {trigger, at_primitive, turns, model_calls, ...} when the react loop took over
    "host_restarts", # round 3: host deaths during this episode's runs (the episode was run again from its reset each time)
    "model",         # 12-07: which model produced the row's model turns, {"provider", "model", ...} (rua/vlm/backends.model_record);
                     #   provider "claude_code" = Opus 5.5 through Claude Code, "local_qwen" = the local SGLang model.  None on
                     #   rows without model turns and on rows written before 12-07 (those were all Opus via Claude Code).
)
TASK_ROW_KEYS = (
    "kind", "round", "ts", "task", "split", "backend", "host_run", "agent", "programs", "exec_mode", "perception_mode",
    "frame_mode", "plumbing", "passed", "score", "verb_calls", "verb_ok", "fallback_calls", "model_calls", "lab_time_s",
    "wall_s", "error", "harness",
    "model",         # 12-07: as the step row's 'model'
)
ENDS = ("done", "step_cap", "wall_cap", "program_error", "contract_error", "diverged", "infra_error")
REAL_FRAME_MODES = ("isaac",)


def is_plumbing(backend, perception_mode, frame_mode):
    """True = a plumbing number, never reported as an RUA result."""
    return backend != "isaac" or perception_mode != "detector" or frame_mode not in REAL_FRAME_MODES


_HARNESS = None
HARNESS_FILES = ("rua/api.py", "rua/bodies/_twohand/contract.py", "rua/xh/facts.py", "rua/episode.py",   # 12-19: Franka files parked
                 "rua/isaac/checks.py", "rua/isaac/observe.py", "rua/isaac/truth.py", "rua/perception/truth.py")


def harness_version() -> dict:
    """Which harness text produced a row: the repo HEAD and a sha256 over the files that make what the model and the program see
    (facts, contract, primitives, checks, truth) as they are on disk (uncommitted edits included).  Computed once per process."""
    global _HARNESS
    if _HARNESS is None:
        import hashlib
        import subprocess

        from . import REPO
        try:
            head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=10", "HEAD"], capture_output=True, text=True,
                                  timeout=10).stdout.strip() or None
        except Exception:  # noqa: BLE001
            head = None
        h = hashlib.sha256()
        for f in HARNESS_FILES:
            p = REPO / f
            h.update(f.encode() + b"\0" + (p.read_bytes() if p.is_file() else b"<missing>") + b"\0")
        _HARNESS = {"git_head": head, "files_sha256": h.hexdigest()[:16]}
    return dict(_HARNESS)


def make_row(kind="step", **kw):
    from . import ROUND

    keys = STEP_ROW_KEYS if kind == "step" else TASK_ROW_KEYS
    row = {k: None for k in keys}
    row.update(kind=kind, round=ROUND, ts=time.strftime("%Y-%m-%dT%H:%M:%S"), harness=harness_version())
    unknown = set(kw) - set(keys)
    if unknown:
        raise KeyError(f"unknown row keys {sorted(unknown)}")
    row.update(kw)
    for k in ("backend", "perception_mode", "frame_mode"):
        if not row.get(k):
            raise ValueError(f"a row needs {k}")
    row["plumbing"] = is_plumbing(row["backend"], row["perception_mode"], row["frame_mode"])
    if kind == "step" and row["end"] not in ENDS:
        raise ValueError(f"end must be one of {ENDS}, got {row['end']!r}")
    if kind == "step" and row["end"] == "infra_error":
        row["success"] = None                                  # never scored
    return row


def append_row(path, row):
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)
