"""12-24 (an earlier check found it, an earlier check mended it): `isaac_guard.sh stop` gives the lock back only when the simulator is really gone.  A process that is ending has no command line any more; the guard took that for
"stopped" and freed the slot while its memory, its card and its threads were still there (90 s measured), so a new simulator could come up beside it.  Played with the real guard on a stand-in that wipes its
own command line when it is told to end and goes on for some seconds, in a guard folder of the test's own."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

GUARD = Path(os.environ.get("GUARD_UNDER_TEST") or Path(__file__).resolve().parents[1] / "isaac_guard.sh")
SIM = '''import ctypes, os, signal, sys, time
def ending(*_):
    f = open("/proc/self/stat").read().rsplit(")", 1)[1].split(); a, b = int(f[45]), int(f[46])          # fields 48 and 49: where the command line lies
    ctypes.memset(a, 0, b - a); time.sleep(float(os.environ["ENDS_S"])); os._exit(0)
if "child" in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
else:
    import subprocess
    if os.environ.get("FORKS"): open(sys.argv[2] + ".child", "w").write(str(subprocess.Popen([sys.executable, "-I", __file__, "child"], start_new_session=True).pid))
    signal.signal(signal.SIGTERM, ending)
t = time.time()
while time.time() - t < 120 and os.path.exists("/proc/TEST_PID"): time.sleep(.05)
'''


def lives(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.fixture
def lab(tmp_path):
    (tmp_path / "run_frozen.py").write_text(SIM.replace("TEST_PID", str(os.getpid())))
    (tmp_path / "launch.sh").write_text(f'#!/bin/bash\nmkdir -p "$1"\nsetsid "{sys.executable}" -I "{tmp_path}/run_frozen.py" "$1" "$1/x" > "$1/host.out" 2>&1 < /dev/null &\necho $! > "$1/host.pid"; echo $!\n')
    (tmp_path / "launch.sh").chmod(0o755)
    (tmp_path / "smi").write_text("4, 80000\n5, 80000\n")
    slot = 9000 + os.getpid() % 900
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("RUA_GUARD_", "RL_"))}, "RUA_GUARD_TEST": "1", "RUA_GUARD_DIR": str(tmp_path / "guard"), "RUA_GUARD_SMI": str(tmp_path / "smi"),
           "RUA_GUARD_LAUNCHER": str(tmp_path / "launch.sh"), "RUA_GUARD_MAX_SLOTS": "99999", "RUA_GUARD_WINDOW_S": "0", "RUA_GUARD_SLOT": str(slot), "RUA_GUARD_OWNER": "T"}
    pids = []

    def guard(*a, **kw):
        return subprocess.run(["bash", str(GUARD), *a], env={**env, **kw}, capture_output=True, text=True, timeout=100)

    def start(**kw):
        r = guard("start", str(tmp_path / "run"), "1", **kw)
        assert r.returncode == 0, r.stdout + r.stderr
        f = next(p for p in (tmp_path / "guard").rglob("host.json"))
        d = json.loads(f.read_text()); pids.append(d["host_pid"]); time.sleep(.6)
        return d, f

    yield tmp_path, guard, start
    for p in pids + [int(x.read_text()) for x in tmp_path.rglob("*.child")]:
        if lives(p):
            os.kill(p, signal.SIGKILL)


def test_the_lock_comes_back_when_the_process_is_gone(lab):
    d, guard, start = lab
    rec, f = start(ENDS_S="6")
    t = time.time(); r = guard("stop")
    assert r.returncode == 0 and "lock released" in r.stdout + r.stderr, r.stdout + r.stderr
    assert not lives(rec["host_pid"]) and time.time() - t > 4                                 # it waited for the ending one
    assert not f.exists() and "until its processes were gone" in r.stdout + r.stderr


def test_while_it_ends_the_slot_is_taken(lab):
    d, guard, start = lab
    rec, f = start(ENDS_S="8")
    r = guard("stop", RUA_GUARD_GONE_S="1")
    assert r.returncode == 3 and "NOT GONE" in r.stdout + r.stderr and f.exists() and lives(rec["host_pid"])
    assert guard("check").returncode == 0 and not lives(rec["host_pid"])                      # whoever wants the slot now waits until it is gone (up to 20 s), then has it
    r = guard("stop")
    assert r.returncode == 0 and not f.exists()


def test_a_simulator_process_it_forked_goes_with_it(lab):
    d, guard, start = lab
    rec, f = start(ENDS_S="0", FORKS="1")
    c = int(next(d.rglob("*.child")).read_text())
    assert lives(c) and guard("stop").returncode == 0 and not lives(c)


def test_a_dead_host_needs_no_waiting(lab):
    d, guard, start = lab
    rec, f = start(ENDS_S="0")
    os.kill(rec["host_pid"], signal.SIGKILL); time.sleep(.5)
    t = time.time(); assert guard("stop").returncode == 0 and time.time() - t < 12 and not f.exists()
