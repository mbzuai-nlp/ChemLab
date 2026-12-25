"""Make `x_harness` importable without writing into a read-only checkout.

Order: an installed x_harness, then the copy in third_party/x-as-policies.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]                       # chemlab-rl-infra
WORKING_COPY = REPO / "third_party" / "x-as-policies"


def ensure_x_harness() -> str:
    """Path the x_harness package is imported from (adds it to sys.path when needed)."""
    spec = importlib.util.find_spec("x_harness")
    if spec is None:
        root = WORKING_COPY
        if not (root / "x_harness").is_dir():
            raise ImportError(f"x_harness is not there: {root}")
        sys.path.insert(0, str(root))
        spec = importlib.util.find_spec("x_harness")
    return os.path.dirname(os.path.dirname(spec.origin))
