"""in a test, the time limit of a search counts the time the test really had a core.

The bodies' searches (a way round a thing, a posture to start from) look for so many seconds of the wall's clock.  Beside sixty simulators a test waits for a core more
than half of the time, finds nothing within its limit and fails, and nothing is wrong with the code (test_around_h2_1222, test_h2plus_nearstart_1223 failed 19 times that
way).  Here `time` in the modules of rua/bodies is a clock less the time this thread stood in the queue for a core (/proc: schedstat).  A search that needs longer than its
limit fails as before; the programs themselves are not touched."""
import _frozen_importlib_external as X
import os
import sys
import threading
import time

WHERE = "rua.bodies."
REAL = (time.time, time.perf_counter, time.monotonic)


class Fair:
    """the module `time`; what a test puts into the real one (a clock of its own) counts here too"""

    def __init__(self):
        self._fd = self._pid = None

    def __getattr__(self, name):
        return getattr(time, name)

    def _waited(self):
        try:
            if threading.current_thread() is not threading.main_thread():
                with open("/proc/thread-self/schedstat", "rb") as f:
                    return int(f.read().split()[1]) / 1e9
            if self._pid != os.getpid():                  # first use, or a forked child
                self._pid, self._fd = os.getpid(), os.open("/proc/self/schedstat", os.O_RDONLY)
            return int(os.pread(self._fd, 80, 0).split()[1]) / 1e9
        except (OSError, IndexError, ValueError):
            return 0.0

    def time(self):
        return time.time() - (self._waited() if time.time is REAL[0] else 0.0)

    def perf_counter(self):
        return time.perf_counter() - (self._waited() if time.perf_counter is REAL[1] else 0.0)

    def monotonic(self):
        return time.monotonic() - (self._waited() if time.monotonic is REAL[2] else 0.0)


CLOCK = Fair()


def give(module):
    if getattr(module, "time", None) is time:
        module.time = CLOCK


def install():
    if getattr(X.SourceFileLoader, "_fair_clock", False):
        return
    load = X.SourceFileLoader.exec_module

    def exec_module(self, module):
        load(self, module)
        if module.__name__.startswith(WHERE):
            give(module)

    X.SourceFileLoader.exec_module, X.SourceFileLoader._fair_clock = exec_module, True
    for name, module in list(sys.modules.items()):
        if name.startswith(WHERE):
            give(module)
