"""12-24: the errors of our own code that a run meets, also one that is caught on the way: a name that is not there, a function called with other arguments than it takes, an import
that fails.  A pytest plugin (python -m pytest -p rua.tests._own_faults ..; OWN_FAULTS=<file>: one json line each) and Watch() for a program.  With other switch values on than a test was written
for its assertion may fail; such an error may never come.  Not looked at: errors raised in the tests' own files, a call of a lambda or of a function made inside a test (stand-ins), a module without a name (asked on purpose)."""
import json
import os
import re
import sys
from pathlib import Path

ROOT = str(Path(os.environ.get("SUITE_ROOT") or Path(__file__).resolve().parents[2]).resolve()) + "/"
CALL = re.compile(r"^(?!.*(?:<lambda>|\btest_\w+\.<locals>))[\w.<>]+\(\) (takes |missing |got an unexpected|got multiple|got some)")
TOOL = 4


def fault(e) -> bool:
    t = str(e)
    return isinstance(e, NameError) or type(e) is TypeError and bool(CALL.match(t)) or type(e) is ImportError and "cannot import name" in t and "'rua" in t


class Watch:
    """with Watch() as w: ..; w.met = [{file, line, fn, error, text, test}]"""

    def __init__(self, out=None):
        self.met, self.seen, self.now, self.out = [], set(), "", out

    def raised(self, code, _at, e):
        f = code.co_filename
        if not f.startswith(ROOT) or "/tests/" in f or not fault(e):
            return
        tb, line = e.__traceback__, None
        while tb is not None:
            line = tb.tb_lineno if tb.tb_frame.f_code is code else line
            tb = tb.tb_next
        k = (type(e).__name__, str(e), self.now)                 # (once, where it was raised; not again in every caller it passes)
        if k in self.seen:
            return
        self.seen.add(k)
        self.met.append(dict(file=f[len(ROOT):], line=line, fn=code.co_name, error=type(e).__name__, text=str(e)[:300], test=self.now))
        if self.out:
            with open(self.out, "a") as o:
                o.write(json.dumps(self.met[-1]) + "\n")

    def __enter__(self):
        M = sys.monitoring
        if M.get_tool(TOOL) is None:
            M.use_tool_id(TOOL, "own_faults")
        M.register_callback(TOOL, M.events.RAISE, self.raised)
        M.set_events(TOOL, M.events.RAISE)
        return self

    def __exit__(self, *_exc):
        M = sys.monitoring
        M.set_events(TOOL, 0)
        M.free_tool_id(TOOL)


PLUGIN = Watch(os.environ.get("OWN_FAULTS"))


def pytest_configure(config):
    if PLUGIN.out:
        PLUGIN.__enter__()


def pytest_runtest_logstart(nodeid, location):
    PLUGIN.now = nodeid
