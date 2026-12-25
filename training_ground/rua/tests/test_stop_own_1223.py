"""12-23 (an earlier check found it, an earlier check mended it): a stop ends only what was started for the run folder it is asked for.  Slots and ports are numbers that every run and every development
simulator shares, and all carry one owner tag: `stop_run.sh OLD_RUN` would have ended 40 of the running training's 60 simulators.  Played with the real guard, host_down.sh, fleet.py
and stop_run.sh on stand-ins (a small web server in the place of a simulator), in a guard folder of the test's own; the slots are above the real guard's last one."""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from rua.tests import needs

REPO = Path(__file__).resolve().parents[2]
GUARD, DOWN, FLEET, STOP = (REPO / "rua" / f for f in ("isaac_guard.sh", "rl_lab/host_down.sh", "rl_lab/fleet.py", "rl_lab/stop_run.sh"))
SIM = '''import http.server, json, os, sys, threading, time
def watch(t=time.time()):                      # 12-24: ends by itself with the test's process (a suite that is stopped tidies nothing up), after ten minutes at the latest
    while time.time() - t < 600 and os.path.exists("/proc/TEST_PID"): time.sleep(1)
    os._exit(0)
if "child" in sys.argv:
    watch()                                    # (before: after ten minutes it went on to the next line and started a child of its own, and that one again)
threading.Thread(target=watch, daemon=True).start()
import subprocess; subprocess.Popen([sys.executable, "-I", __file__, "child"])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        b = json.dumps({"ok": True, "ep": None}).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), H).serve_forever()
'''


def lives(pid) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class Lab:
    """Stand-in simulators behind a guard folder of its own."""

    def __init__(self, d):
        self.d, self.up, self.kept = d, [], []
        (d / "run_frozen.py").write_text(SIM.replace("TEST_PID", str(os.getpid())))
        (d / "launch.sh").write_text(f'#!/bin/bash\nmkdir -p "$1"\nsetsid "{sys.executable}" -I "{d}/run_frozen.py" --port "$2" --out "$1" > "$1/host.out" 2>&1 < /dev/null &\necho $! > "$1/host.pid"; echo $!\n')
        (d / "launch.sh").chmod(0o755)
        (d / "smi").write_text("4, 80000\n5, 80000\n6, 80000\n7, 80000\n0, 80000\n1, 80000\n")
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith(("RUA_GUARD_", "RL_"))}, "RUA_GUARD_TEST": "1", "RUA_GUARD_DIR": str(d / "guard"), "RUA_GUARD_SMI": str(d / "smi"),
                    "RUA_GUARD_LAUNCHER": str(d / "launch.sh"), "RUA_GUARD_MAX_SLOTS": "9999", "RUA_GUARD_WINDOW_S": "0", "RL_SIM_PY": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
        self.slots = self.free(8)

    def free(self, n):
        """n slots that no other test has: each is kept by a socket on 127.0.0.2 as long as this test runs (12-25: looking alone was not enough, two tests of the same second took each other's ports)."""
        out, s = [], 700 + os.getpid() * 8 % 5000                            # above the real guard's last slot
        while len(out) < n:
            keep = socket.socket()
            try:
                keep.bind(("127.0.0.2", 19100 + s))
                with socket.socket() as k:
                    free = k.connect_ex(("127.0.0.1", 19100 + s))
            except OSError:
                free = 0
            if free:
                out.append(s); self.kept.append(keep)
            else:
                keep.close()
            s += 1
        return out

    def sh(self, *cmd, **env):
        return subprocess.run([str(c) for c in cmd], env={**self.env, **env}, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, cwd=str(REPO))

    def start(self, run, slot, owner="RLLAB", **env):
        p = self.sh("bash", GUARD, "start", Path(run) / "hosts" / f"slot{slot}", 19100 + slot, RUA_GUARD_OWNER=owner, RUA_GUARD_SLOT=str(slot), **env)
        assert p.returncode == 0, p.stderr
        pid = int(p.stdout.split()[-1])
        t = time.time()
        while time.time() - t < 30:
            with socket.socket() as k:
                if not k.connect_ex(("127.0.0.1", 19100 + slot)):
                    break
            time.sleep(0.05)
        kid = int(Path(f"/proc/{pid}/task/{pid}/children").read_text().split()[0])
        self.up += [pid, kid]
        return pid, kid

    def start_all(self, *whats) -> list:
        """[(run, slot) or (run, slot, settings)] at the same time (each takes two seconds). -> [(its pid, its child's)]"""
        with ThreadPoolExecutor(len(whats)) as ex:
            return list(ex.map(lambda w: self.start(w[0], w[1], **(w[2] if len(w) > 2 else {})), whats))

    def record(self, slot) -> Path:
        return self.d / "guard" / f"slot{slot}" / "host.json"

    def end(self):
        for p in self.up:
            if lives(p):
                os.kill(p, signal.SIGKILL)
        for k in self.kept:
            k.close()


@pytest.fixture
def lab(tmp_path):
    x = Lab(tmp_path)
    yield x
    x.end()


def test_the_guard_ends_only_what_was_started_for_the_folder_that_asks(lab):
    a, b, exam, S = lab.d / "run3", lab.d / "run4", lab.d / "exam", lab.slots
    stop = lambda slot, run=None: lab.sh("bash", GUARD, "stop", RUA_GUARD_OWNER="RLLAB", RUA_GUARD_SLOT=str(slot), **({"RUA_GUARD_RUN": str(run)} if run else {}))      # noqa: E731
    P = [p for p, _ in lab.start_all((b, S[0]), (exam, S[1], {"RUA_GUARD_FOR": str(b)}), (exam, S[2], {"RUA_GUARD_FOR": str(b)}), (b, S[3]), (b, S[4]), (b, S[5], {"owner": "POOL"}))]
    for run in (None, a, str(b) + "x", lab.d):
        p = stop(S[0], run)
        assert p.returncode == 6 and lives(P[0]) and "LEFT ALONE" in p.stderr and str(b) in p.stderr and p.stderr.count("\n") == 1, (run, p.stderr)
    (lab.d / "link").symlink_to(b)                                             # the same folder under another name is the same folder
    assert stop(S[0], f"{a}:{lab.d / 'link'}").returncode == 0 and not lives(P[0]) and not lab.record(S[0]).exists()
    # an exam's simulators in the place of two of run4: the exam's, and run4's
    assert stop(S[1], a).returncode == 6 and lives(P[1])
    assert stop(S[1], exam).returncode == 0 and stop(S[2], b).returncode == 0 and not lives(P[1]) and not lives(P[2])
    # its number belongs to another process by now: not that one either
    d = json.loads(lab.record(S[3]).read_text())
    assert d["host_pid"] == P[3] and d["host_ticks"] > 0 and "for_run" not in d
    lab.record(S[3]).write_text(json.dumps(dict(d, host_ticks=d["host_ticks"] - 5)))
    p = stop(S[3], b)
    assert p.returncode == 6 and lives(P[3]) and "another time" in p.stderr
    old = {k: v for k, v in d.items() if k != "host_ticks"}                    # a record as the simulators of 12-23 have it: by the clock
    lab.record(S[3]).write_text(json.dumps(dict(old, started="2026-12-01 00:00:00")))
    assert stop(S[3], b).returncode == 6 and lives(P[3])
    lab.record(S[3]).write_text(json.dumps(old))
    assert stop(S[3], b).returncode == 0 and not lives(P[3])
    # one that is dead: nothing to stop, and another folder's record stays where it is
    os.kill(P[4], signal.SIGKILL)
    while lives(P[4]):
        time.sleep(0.05)
    assert stop(S[4], a).returncode == 0 and lab.record(S[4]).exists()
    assert stop(S[4], b).returncode == 0 and not lab.record(S[4]).exists()
    # other teams' tags (one tag a team): as before
    assert stop(S[5]).returncode == 5 and lives(P[5])
    assert lab.sh("bash", GUARD, "stop", RUA_GUARD_OWNER="POOL", RUA_GUARD_SLOT=str(S[5])).returncode == 0 and not lives(P[5])


def test_host_down_leaves_another_folders_simulator_and_its_children(lab):
    s, t = lab.slots[:2]
    a, b = lab.d / "run3", lab.d / "run4"
    (pa, ka), (pb, kb) = lab.start_all((a, s), (b, t))
    p = lab.sh(DOWN, s, t)
    assert p.returncode == 2 and "RL_ROOT" in p.stderr and all(map(lives, (pa, ka, pb, kb)))                        # whose?  Nothing is stopped
    p = lab.sh(DOWN, s, t, RL_ROOT=str(a))
    assert p.returncode == 6 and not lives(pa) and lives(pb) and lives(kb)
    one, two = p.stdout.strip().splitlines()
    assert "LEFT ALONE" not in one and "LEFT ALONE" in two and str(b) in two and f"slot {t}" in two
    time.sleep(0.2)
    assert not lives(ka)                                                                                            # its own simulator's child went with it
    p = lab.sh(DOWN, "--of", b, t, RL_ROOT=str(a))
    assert p.returncode == 0 and not lives(pb), p.stdout


def test_an_old_runs_folder_does_not_stop_the_running_ones(lab):
    """What an earlier check saw: run3's plan names slots 1-40, run4 stands on them now."""
    a, b = lab.d / "run3", lab.d / "run4"
    mine, *theirs = lab.slots[:3]
    pa, *pids = [p for p, _ in lab.start_all((a, mine), *[(b, s) for s in theirs])]
    a.joinpath("fleet.json").write_text(json.dumps({"slots": {str(s): {"card": 4, "port": 19100 + s} for s in (mine, *theirs)}, "driver": {}}))
    p = lab.sh(sys.executable, "-B", FLEET, "down", "--run", a)
    said, last = p.stdout.strip().splitlines()[0], json.loads(p.stdout.strip().splitlines()[-1])
    assert p.returncode == 0 and not lives(pa) and all(map(lives, pids)), p.stdout + p.stderr
    assert last["stopped"] == 1 and last["still_up"] == [] and last["left_alone"] == {str(b): theirs}
    assert said.startswith("LEFT ALONE: slots ") and str(b) in said and str(a) in said
    # an exam that names the run it stands on may (its own folder has no simulator)
    exam = lab.d / "exam"
    exam.mkdir()
    exam.joinpath("fleet.json").write_text(json.dumps({"slots": {str(s): {"card": 4, "port": 19100 + s} for s in theirs}, "driver": {}}))
    lab.sh(sys.executable, "-B", FLEET, "down", "--run", exam)
    assert all(map(lives, pids))
    p = lab.sh(sys.executable, "-B", FLEET, "down", "--run", exam, "--of", b)
    assert json.loads(p.stdout.strip().splitlines()[-1])["stopped"] == 2 and not any(map(lives, pids))


def test_stop_run_ends_its_own_and_takes_no_tools_that_stop_by_number(lab):
    a, b = lab.d / "run3", lab.d / "run4"
    s, t = lab.slots[:2]
    (pa, _), (pb, _) = lab.start_all((a, s), (b, t))
    a.joinpath("fleet.json").write_text(json.dumps({"slots": {str(x): {"card": 4, "port": 19100 + x} for x in (s, t)}, "driver": {}}))
    old = a / "code" / "rua"                                                   # the run's own copy of the code, from before the check
    (old / "rl_lab").mkdir(parents=True)
    (old / "isaac_guard.sh").write_text("# stops by number\n")
    (old / "rl_lab" / "fleet.py").write_text(f"open({str(lab.d / 'OLD_USED')!r}, 'w')\n")
    (a / "logs").mkdir()
    eyes = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(600)", "-m", "rua.host2.vision.raycast", "-", "18775", "x"])      # another port's picture program has the number run3's had
    lab.up.append(eyes.pid)
    (a / "logs" / "eyes_18774.pid").write_text(str(eyes.pid))
    p = lab.sh("bash", STOP, a)
    assert not lives(pa) and lives(pb) and lives(eyes.pid) and not (lab.d / "OLD_USED").exists(), p.stdout + p.stderr
    assert "stops simulators by number" in p.stdout and "LEFT ALONE" in p.stdout and str(b) in p.stdout
    (a / "logs" / "eyes_18775.pid").write_text(str(eyes.pid))
    p = lab.sh("bash", STOP, a)
    eyes.wait(10)
    assert "picture program eyes_18775 stopped" in p.stdout and lives(pb)


def test_an_exam_restarts_a_simulator_of_the_run_it_names_and_no_other(tmp_path, monkeypatch, capsys):
    from rua.rl_lab import evaluate as EV, fleet as F

    run4, exam, calls = tmp_path / "run4", tmp_path / "exam", []
    for d in (run4 / "hosts" / "slot7", exam / "drivers" / "slot7"):
        d.mkdir(parents=True)
    (run4 / "hosts" / "slot7" / "host.pid").write_text(str(os.getpid()))
    F.write(exam / "fleet.json", {"slots": {"7": {"card": 4, "port": 19107}}, "driver": {"task": "l6_lab1_gc_monitored_ester"}, "vision": {}})
    line = f"[guard] LEFT ALONE: slot 7: the simulator there (pid 5, since 2026-12-23 18:49:18) was started for {run4}, not for {exam}: not stopped"

    def run(cmd, **k):
        calls.append(([str(c) for c in cmd[1:]], {x: k["env"].get(x) for x in ("RL_ROOT", "RUA_GUARD_FOR")}))
        down = str(cmd[0]).endswith("host_down.sh")
        return types.SimpleNamespace(returncode=0, stdout=line if down and "--of" not in cmd else "[guard] lock released", stderr="")
    monkeypatch.setattr(F.subprocess, "run", run)
    monkeypatch.setattr(F, "silent_too_long", lambda *a, **k: True)
    monkeypatch.setattr(F, "driver_up", lambda *a, **k: None)
    monkeypatch.setattr(F, "driver_down", lambda *a, **k: True)

    def ensure(*more, ok, driver):
        calls.clear()
        monkeypatch.setattr(F, "health", lambda *a, **k: {"ep": "e"} if ok else None)
        monkeypatch.setattr(F, "driver_pid", lambda R, s: driver)
        monkeypatch.setattr(F, "hung", lambda *a, **k: "one verb for 90 min" if driver else "")
        F.main(["ensure", "--run", str(exam), "--hosts-only", *more])
        return json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    # its verb hangs in one of run4's simulators: not named, left alone and said; named, ended and started again, and run4 may end the new one
    out = ensure(ok=True, driver=1)
    assert [c[0] for c in calls] == [["7"]] and out["hosts_failed"] == [7] and str(run4) in out["why"]["7"] and "--of" in out["why"]["7"]
    out = ensure("--of", str(run4), ok=True, driver=1)
    assert calls[0][0] == ["--of", str(run4), "7"] and calls[0][1]["RL_ROOT"] == str(exam)
    assert calls[1][0][:2] == ["7", "4"] and calls[1][1] == {"RL_ROOT": str(exam), "RUA_GUARD_FOR": str(run4)}
    # it does not answer at all: the exam sees that only when it knows whose simulators they are
    ensure("--of", str(run4), ok=False, driver=None)
    assert calls[0][0] == ["--of", str(run4), "7"] and calls[1][0][:2] == ["7", "4"]
    ensure(ok=False, driver=None)
    assert [c[0][:2] for c in calls] == [["7", "4"]] and calls[0][1]["RUA_GUARD_FOR"] is None                       # a start, as for an empty place: the guard refuses it
    # evaluate.py hands the name on
    seen = []
    monkeypatch.setattr(EV.FL, "main", lambda argv: seen.append(argv) or 0)
    monkeypatch.setattr(EV, "full", lambda *a, **k: {})
    monkeypatch.setattr(EV, "table", lambda *a, **k: "")
    (tmp_path / "ev" / "x").mkdir(parents=True)
    F.write(tmp_path / "ev" / "x" / "fleet.json", {"slots": {}})
    for more in ([], ["--of", str(run4)]):
        EV.main(["run", "--run", str(tmp_path / "ev"), "--name", "x", "--slots", "7", *more])
    assert "--of" not in seen[0] and seen[1][-2:] == ["--of", str(run4)]


def test_a_start_that_would_end_at_once_says_so_before_anything_is_up(tmp_path):
    """12-23: "stop": true left in control.json brought simulators, servers and picture programs up, and then the loop ended."""
    (tmp_path / "control.json").write_text('{\n "lam": 0.85,\n "stop": true\n}\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_") and k not in ("TASK", "SLOTS", "STARTS", "NO_LOOP")}
    p = subprocess.run(["bash", str(REPO / "rua/rl_lab/start_run.sh"), str(tmp_path)], env=env, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    assert p.returncode == 1 and '"stop": true' in p.stdout and "nothing was started" in p.stdout and not (tmp_path / "code").exists() and not (tmp_path / "fleet.json").exists()


# ------------------------------------------------------------------------------------------------ drivers, policy servers, their processes: whose are they?
def test_no_driver_is_started_on_another_folders_simulator(lab, monkeypatch, capsys):
    """`fleet.py ensure` on an old run's folder: what answers on the port counted as its own, and a driver first closes the episode that is open there."""
    from rua.rl_lab import evaluate as EV, fleet as F
    a, b, exam = lab.d / "run3", lab.d / "run4", lab.d / "exam"
    s, t = lab.slots[:2]
    lab.start_all((a, s), (b, t))
    for k, v in lab.env.items():
        if k.startswith("RUA_GUARD_"):
            monkeypatch.setenv(k, v)
    up = []
    monkeypatch.setattr(F, "driver_up", lambda R, x, *_a: up.append((Path(R).name, x)))
    plan = {"slots": {str(x): {"card": 4, "port": 19100 + x} for x in (s, t)}, "driver": {"task": "l6_lab1_gc_monitored_ester"}, "vision": {}}
    monkeypatch.setattr(F, "other_lab", lambda *_a: "")
    monkeypatch.setattr(F.BB, "another_robot", lambda *_a: "")
    for R in (a, exam):
        R.mkdir(exist_ok=True)
        F.write(R / "fleet.json", plan)

    def ensure(R, *more):
        up.clear()
        rc = F.main(["ensure", "--run", str(R), *more])
        return rc, json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    rc, out = ensure(a)
    assert up == [("run3", s)] and rc == 1 and out["not_ours"] == {str(b): [t]} and str(b) in out["not_ours_why"] and str(b) in (a / "ALERT").read_text()
    rc, out = ensure(exam, "--of", str(b))                                      # an exam of run4: on run4's, not on run3's
    assert up == [("exam", t)] and out["not_ours"] == {str(a): [s]}
    # the same in one line before a start, and before an exam
    assert F.main(["whose", "--run", str(a)]) == 4 and str(b) in capsys.readouterr().out
    assert F.main(["whose", "--run", str(a), "--slots", str(s)]) == 0 and not capsys.readouterr().out
    more = {str(x): {"card": 4, "port": 19100 + x} for x in (s, *lab.slots[4:8])}
    F.write(a / "fleet.json", dict(plan, slots={**plan["slots"], **more}))
    assert F.main(["whose", "--run", str(a)]) == 3
    capsys.readouterr()
    assert EV.main(["run", "--run", str(lab.d / "ev"), "--name", "x", "--slots", str(t)]) == 2
    assert str(b) in json.loads(capsys.readouterr().out)["refused"] and not (lab.d / "ev").exists()
    assert not F.others(b / "exams" / "x", [t]) and F.others(lab.d / "run", [t]) == {str(b): [t]}      # laid inside the folder: its own; a name that only begins alike is not
    assert not F.others(exam, [t], b) and F.others(exam, [s, t], b) == {str(a): [s]}


def test_an_old_run_is_not_started_on_the_slots_of_another(lab):
    a, b, s = lab.d / "run3", lab.d / "run4", lab.slots[0]
    pid, _ = lab.start(b, s)
    (a / "code" / "rua" / "rl_lab").mkdir(parents=True)
    a.joinpath("fleet.json").write_text(json.dumps({"slots": {str(x): {"card": 4, "port": 19100 + x} for x in lab.slots[:5]}, "driver": {"task": "l6_lab1_gc_monitored_ester"}}))
    for n in ("fleet.py", "serve_policy.sh", "eyes_up.sh"):                    # its own copy of the code, older than the check: nothing of it is called
        (a / "code" / "rua" / "rl_lab" / n).write_text(f"#!/bin/bash\necho x > {lab.d / 'OLD_USED'}\n")
        (a / "code" / "rua" / "rl_lab" / n).chmod(0o755)
    (a / "code" / "CODE_ID").write_text("old\n")
    p = lab.sh("bash", REPO / "rua/rl_lab/start_run.sh", a)
    assert p.returncode == 1 and "nothing was started" in p.stdout and str(b) in p.stdout and not (lab.d / "OLD_USED").exists() and lives(pid), p.stdout + p.stderr


SERVER = '''import http.server, json, os, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        open(os.environ["RL_CKPT"] + "/asked", "a").write(self.path + "\\n")
        self.rfile.read(int(self.headers.get("Content-Length") or 0)); self.do_GET()
    def do_GET(self):
        b = json.dumps({"data": [], "success": True}).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''


def a_server(lab, run, port):
    run.mkdir(exist_ok=True)
    (lab.d / "server.py").write_text(SERVER)
    p = subprocess.Popen([sys.executable, "-I", str(lab.d / "server.py"), "-m", "sglang.launch_server", "--model-path", "x", "--port", str(port), "--log-level", "info"], env={**lab.env, "RL_CKPT": str(run)}, start_new_session=True)
    lab.up.append(p.pid)
    threading.Thread(target=p.wait, daemon=True).start()                       # taken off the list of processes when it ends, as a server nobody waits for
    t = time.time()
    while time.time() - t < 30:
        with socket.socket() as k:
            if not k.connect_ex(("127.0.0.1", port)):
                break
        time.sleep(0.05)
    return p


def test_a_policy_is_not_loaded_into_the_server_of_another_run_that_trains(lab, monkeypatch):
    """`serve_policy.sh load run3/it_0043` on the port of run4's server threw run4's policies of the same and of higher numbers out."""
    sys.path.insert(0, str(REPO / "rua/rl_lab"))
    import serving as SV
    monkeypatch.delenv("RL_SERVER_OF", raising=False)
    a, b, port = lab.d / "run3", lab.d / "run4", 19100 + lab.slots[0]
    a_server(lab, b, port)
    url = f"http://127.0.0.1:{port}/v1"
    loop = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(600)", "rua/rl_lab/loop.py", "--run", str(b), "--policy", url])
    lab.up.append(loop.pid)
    (b / "loop.pid").write_text(f"{loop.pid}\n")
    for r in (a, b):
        (r / "it_0043" / "adapter_srv").mkdir(parents=True)
        (r / "it_0043" / "adapter_srv" / "adapter_model.safetensors").write_text("x")
    monkeypatch.setattr(SV, "right_model", lambda u: None)
    monkeypatch.setenv("RL_CKPT", str(a))
    assert SV.whose(url) == str(b) and SV.trains(str(b)) and not SV.trains(str(a))
    for act in (SV.load, SV.pin):
        with pytest.raises(SystemExit, match="policy server of .*run4, which is training"):
            act(url, a / "it_0043")
    assert not (b / "asked").exists()

    def passes(act, folder):
        (b / "asked").unlink(missing_ok=True)
        try:
            act(url, folder)
        except (RuntimeError, IndexError):                                     # (the stand-in never shows what was loaded)
            pass
        return "/load_lora_adapter" in (b / "asked").read_text()
    assert passes(SV.load, b / "it_0043")                                       # the loop's own: from its folder, whatever the shell says
    monkeypatch.setenv("RL_CKPT", str(b))
    assert passes(SV.load, a / "it_0043")                                       # said by name: RL_CKPT is the server's run, or
    monkeypatch.setenv("RL_CKPT", str(a))
    monkeypatch.setenv("RL_SERVER_OF", str(b))
    assert passes(SV.pin, a / "it_0043")
    monkeypatch.delenv("RL_SERVER_OF")
    loop.kill(), loop.wait()
    assert passes(SV.pin, a / "it_0043")                                        # an exam: its run's loop has ended, its policies are of other folders
    assert SV.whose("http://127.0.0.1:9/v1") is None and SV.whose("http://elsewhere:18980") is None


def test_a_server_is_stopped_by_what_it_is_not_by_its_number(lab):
    needs.model()
    run, port = lab.d / "run4", 19100 + lab.slots[0]
    d = run / f"server_{port}"
    d.mkdir(parents=True)
    sh = lambda what: lab.sh("bash", REPO / "rua/rl_lab/serve_policy.sh", what, RL_CKPT=str(run), QWEN_PORT=str(port))      # noqa: E731
    other = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(600)", "multiprocessing"], start_new_session=True)      # it has the number the server had
    lab.up.append(other.pid)
    (d / "server.pid").write_text(f"{other.pid}\n")
    assert "not running" in sh("status").stdout
    p = sh("stop")
    assert p.returncode == 0 and "another program" in p.stdout and lives(other.pid) and not (d / "server.pid").exists(), p.stdout + p.stderr
    # the server itself, as those of 12-23 are noted (no server.began), and as the later ones are
    srv = a_server(lab, run, port)
    (d / "server.pid").write_text(f"{srv.pid}\n")
    began = Path(f"/proc/{srv.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    assert sh("status").stdout.startswith("running")
    (d / "server.began").write_text(f"{srv.pid} {int(began) - 7}\n")           # the same command, begun at another time: not the noted one
    assert "not running" in sh("status").stdout
    (d / "server.began").write_text(f"{srv.pid} {began}\n")
    p = sh("stop")
    assert p.returncode == 0 and not lives(srv.pid) and "stopped pid" in p.stdout and not (d / "server.pid").exists()
