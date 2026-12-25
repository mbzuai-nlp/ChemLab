"""chemlab RUA (robot-use agent) harness.  Contract: rua/CONTRACT.md (the one source of truth for the five builders).

Import-light on purpose: this package is imported by the Isaac host (matterix python 3.12) and by the harness side
(a Python of its own).  Nothing here may import isaaclab, torch, x_harness or chemlab at module level.
"""
import os
from pathlib import Path

CONTRACT_VERSION = "1.0"
ROUND = os.environ.get("RUA_ROUND") or "1205_1525"   # RUA_ROUND=<MMDD_HHMM> selects another round's results dir
PKG = Path(__file__).resolve().parent
REPO = PKG.parent                                   # chemlab-rl-infra


def _settings() -> dict:
    """rl_lab/settings.env: {name: value}; RL_SETTINGS=0: {}."""
    f = PKG / "rl_lab" / "settings.env"
    if os.environ.get("RL_SETTINGS") == "0" or not f.is_file():
        return {}
    return dict(x.strip().split("=", 1) for x in f.read_text().splitlines() if "=" in x and not x.startswith("#"))


SETTINGS = _settings()
for _k, _v in SETTINGS.items():
    os.environ.setdefault(_k, _v)

from . import where  # noqa: E402

where.fill()                                        # chemlab and a simulator started from here find lab/ by these names


def __getattr__(name):                              # RESULTS = where a single try keeps its model's calls: read when it is asked for (wholetask.py sets it from --out)
    if name == "RESULTS":
        return where.results()
    raise AttributeError(name)
