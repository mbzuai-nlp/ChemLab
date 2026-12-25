"""B2: the X-Harness side: chemlab RUA as an X-Harness Benchmark over the host API (or the mock host).

    rua.xh.benchmark.make(host_url=... | mock=True, perception=, frames=, split=)   -> x_harness Benchmark
    python -m rua.xh.cli run --benchmark chemlab_steps_mock --task mock/1/pick --program rua/xh/programs/pick_truth.py
Needs x_harness importable (third_party/x-as-policies on sys.path).
"""
import sys

from .. import REPO

_XH = REPO / "third_party" / "x-as-policies"
try:
    import x_harness  # noqa: F401
except ImportError:                      # e.g. the matterix python: numpy only, x_harness from the working copy
    if _XH.exists() and str(_XH) not in sys.path:
        sys.path.insert(0, str(_XH))
