"""the helpers of the trainer's prepare() end by SIGTERM at once.  With the launcher's handler (sys.exit) inherited one pool in some hundred never ended (12:40 in an update; a loop of pools beside it showed it again)."""
import multiprocessing as mp
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl_lab"))
from rua.tests import needs  # noqa: E402
needs.model()
import train_ppo as TP  # noqa: E402


def _handler(_):
    return signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


def test_the_helpers_do_not_keep_the_launchers_handler():
    old = signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        own = signal.signal(signal.SIGTERM, signal.SIG_DFL)                 # as prepare() does it
        try:
            p = mp.get_context("fork").Pool(2, initializer=TP.helper)
        finally:
            signal.signal(signal.SIGTERM, own)
        with p:
            assert all(p.map(_handler, range(4)))
    finally:
        signal.signal(signal.SIGTERM, old)
    s = Path(TP.__file__).read_text()
    assert s.count('get_context("fork")') == 1 and "initializer=helper" in s
