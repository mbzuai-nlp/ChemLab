"""suite_worker.py: runs test files for suite.py in forked children of one warm process.

`python suite_worker.py MODULE,MODULE` imports pytest, numpy and the named heavy libraries once (torch alone costs 2 s), then reads one JSON job a line
({id, root, args, out, rec, res, shard, timeout, env}) and answers one JSON line a finished job ({id, code, s}).  Every job is a process of its own: a test file
never sees what another one left behind.  Only a file that imported a library itself the last time gets a worker that has it already."""
import ctypes
import importlib
import json
import os
import select
import signal
import sys
import time

REC = None
try:
    REC = ctypes.CDLL(None)
    REC.suite_rec_start, REC.suite_rec_quiet  # noqa: B018
except (OSError, AttributeError):
    REC = None
HEAVY = ("torch", "pxr", "scipy", "trimesh", "PIL", "transformers", "cv2", "matplotlib")


def quiet(fn):
    """A listing that the import machinery or pytest's collecting makes is no question of the test."""
    def inner(*a, **k):
        REC.suite_rec_quiet(1)
        try:
            return fn(*a, **k)
        finally:
            REC.suite_rec_quiet(0)
    return inner


def quietly(gen):
    def inner(self):
        it = gen(self)
        step = quiet(lambda: next(it, REC))
        return iter(step, REC)
    return inner


class Plugin:
    """Which tests ran, how they ended, how long each took; with a shard (i of n) only its part of the file, cut at equal times in the file's own order."""

    def __init__(self, shard, times):
        self.shard, self.times, self.rows, self.setup = shard, times, {}, 0.0

    def pytest_collection_modifyitems(self, config, items):
        if not self.shard:
            return
        import pytest

        i, n = self.shard
        cost = [max(self.times.get(t.nodeid.split("::", 1)[-1], 0.05), 0.02) for t in items]
        total, run, keep, drop = sum(cost), 0.0, [], []
        for t, c in zip(items, cost):
            (keep if min(int((run + c / 2) / total * n), n - 1) == i else drop).append(t)
            run += c
        items[:] = keep
        config.hook.pytest_deselected(items=drop)
        del pytest

    def pytest_runtest_logreport(self, report):
        r = self.rows.setdefault(report.nodeid, ["passed", 0.0])
        r[1] = round(r[1] + report.duration, 4)
        if report.when == "setup":
            self.setup = max(self.setup, report.duration)
        if report.failed:
            r[0] = "failed" if report.when == "call" else "error"
        elif report.skipped and r[0] == "passed":
            r[0] = "skipped"
            r[2:] = [str(report.longrepr[-1])] if isinstance(report.longrepr, tuple) else []

    def pytest_collectreport(self, report):
        if report.failed:
            self.rows[report.nodeid] = ["error", 0.0]
        elif report.skipped and isinstance(report.longrepr, tuple):          # a whole file (tests/needs.py)
            self.rows[report.nodeid] = ["skipped", 0.0, str(report.longrepr[-1])]


def child(job):
    signal.signal(signal.SIGTERM, signal.SIG_DFL), signal.signal(signal.SIGINT, signal.default_int_handler)
    os.setsid()
    fd = os.open(job["out"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0), os.dup2(fd, 1), os.dup2(fd, 2)
    sys.stdin = open(0, closefd=False)
    sys.stdout = open(1, "w", buffering=1, closefd=False)
    sys.stderr = open(2, "w", buffering=1, closefd=False)
    sys.__stdin__, sys.__stdout__, sys.__stderr__ = sys.stdin, sys.stdout, sys.stderr
    os.environ.update(job.get("env") or {})
    os.chdir(job["root"])
    sys.path[:0] = [job["root"]]
    if REC and job.get("rec"):
        import _frozen_importlib_external as X
        import _pytest.main
        import _pytest.python

        os.environ["SUITE_REC"] = job["rec"]
        X.FileFinder._fill_cache = quiet(X.FileFinder._fill_cache)
        for c in (_pytest.main.Dir, _pytest.python.Package):
            c.collect = quietly(c.collect)
        REC.suite_rec_start(job["rec"].encode())
    import pytest

    p = Plugin(job.get("shard"), job.get("times") or {})
    before = set(sys.modules)
    t, c = time.time(), time.process_time()
    try:
        code = int(pytest.main(["-p", "no:cacheprovider", "-q", "--no-header", "-W", "ignore", *job["args"]], plugins=[p]))
    except BaseException as e:  # noqa: BLE001 - a test file that ends the process is a failure with a name
        print(f"the test process ended by {type(e).__name__}: {e}")
        code = 99
    top = {m.split(".")[0] for m in sys.modules}
    json.dump({"code": code, "s": round(time.time() - t, 2), "cpu": round(time.process_time() - c + sum(os.times()[2:4]), 2), "tests": p.rows, "setup": round(p.setup, 2), "heavy": sorted(top & set(HEAVY)),
               "new": len(set(sys.modules) - before)}, open(job["res"] + ".part", "w"))
    os.replace(job["res"] + ".part", job["res"])
    sys.stdout.flush(), sys.stderr.flush()
    os._exit(code & 0xFF)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != here]           # rl_lab has an env.py and a policy.py of its own
    for m in ["pytest", "_pytest.python", "_pytest.assertion.rewrite", "numpy", *filter(None, (sys.argv[1] if len(sys.argv) > 1 else "").split(","))]:
        try:
            importlib.import_module(m)
        except ImportError:
            pass
    out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    running = {}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        serve(out, running)
    finally:
        for pid in running:
            end(pid)


def end(pid):
    try:
        os.killpg(pid, signal.SIGKILL)                     # with what the tests left running
    except OSError:
        pass


def serve(out, running):
    buf, open_ = b"", True
    while open_ or running:
        if open_ and select.select([0], [], [], 0.05 if running else None)[0]:
            got = os.read(0, 1 << 20)
            open_ = bool(got)
            buf += got
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                job = json.loads(line)
                sys.stdout.flush(), sys.stderr.flush()
                pid = os.fork()
                if pid == 0:
                    out.close()
                    child(job)
                running[pid] = (job["id"], time.time(), job.get("timeout", 900))
        elif not open_:
            time.sleep(0.05)
        for pid, (i, t, limit) in list(running.items()):
            done, st = os.waitpid(pid, os.WNOHANG)
            if done:
                del running[pid]
                end(pid)
                print(json.dumps({"id": i, "code": os.waitstatus_to_exitcode(st), "s": round(time.time() - t, 2)}), file=out)
            elif time.time() - t > limit:
                end(pid)


if __name__ == "__main__":
    main()
