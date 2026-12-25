"""The tests see a start script whose settings are off (released/start_off.sh).  A test says what a setting does at 0 or at 1 and sets it itself; what it leaves open is off, not
what this version is played with (rl_lab/host_up.sh, rl_lab/settings.env)."""
import os
import tempfile
from pathlib import Path

import pytest

from rua import where as WH
from rua.tests import fair_clock

os.environ.setdefault("MATTERIX_PATH", str(WH.SNAPSHOT / "matterix_root"))

fair_clock.install()                  # a search's time limit counts the time the test had a core
os.environ.update({k: v for k, v in {"RUA_GUARD_TEST": "1", "RUA_GUARD_DIR": tempfile.gettempdir() + "/rua_guard_of_the_tests"}.items() if k not in os.environ})      # no test sees or stops a real simulator

LIVE = Path(__file__).resolve().parent / "released/start_off.sh"


@pytest.fixture(autouse=LIVE.is_file())
def switches_off_unless_the_test_says_so(monkeypatch):
    from rua.rl_lab import fleet

    monkeypatch.setattr(fleet, "start_script", LIVE.read_text)
