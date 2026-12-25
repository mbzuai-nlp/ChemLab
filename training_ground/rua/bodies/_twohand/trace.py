"""Diagnosis only: a body session's per-step numbers of one primitive, written to a file when the environment variable
RUA_BODY_TRACE_DIR names a folder (unset = nothing is written, nothing is kept).  Used to look at a press's stroke and hold step by
step in the lab host, where the session runs inside the host process (round 5).  Standard library only."""
from __future__ import annotations

import json
import os
import time


def on() -> bool:
    return bool(os.environ.get("RUA_BODY_TRACE_DIR"))


def dump(tag: str, rows: list, **head) -> None:
    """rows: a list of dicts (one per step).  File: <dir>/<tag>_<HHMMSS>_<n>.json."""
    d = os.environ.get("RUA_BODY_TRACE_DIR")
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        n = len([f for f in os.listdir(d) if f.startswith(tag + "_")])
        with open(os.path.join(d, f"{tag}_{time.strftime('%H%M%S')}_{n}.json"), "w") as f:
            json.dump({"head": head, "rows": rows}, f, default=str)
    except OSError:
        pass
