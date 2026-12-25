"""12-22 "robust": a simulator that does not come back is noticed, ended by itself and started again without a person."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

CHILD = '''
import ctypes, os, sys, threading, time
sys.path.insert(0, sys.argv[2])
from rua.host2 import watchdog as W
W.TIMER = W.Timer(sys.argv[1], hard=sys.argv[3] != "soft")
class Sim:
    def step(self, how=0):
        if how == "native": ctypes.PyDLL(None).sleep(1000)          # keeps the interpreter lock, like a physics step that does not end
        time.sleep(0.01)
W.count_steps(Sim)
s = Sim(); W.begin("Session._act_main {'control': 'move'}")
for _ in range(20): s.step()
W.end(); time.sleep(1.2)                                           # no job: no limit
W.begin("Session._act_main {'control': 'tuck'}"); s.step()
print("last", flush=True); s.step("native") if sys.argv[3] != "none" else time.sleep(0.1)
W.end(); print("end", flush=True)
'''


def child(tmp_path, how, **env):
    f = tmp_path / "child.py"
    f.write_text(CHILD)
    t = time.time()
    r = subprocess.run([sys.executable, "-B", str(f), str(tmp_path), str(REPO), how], env=dict(os.environ, **env), capture_output=True, text=True, timeout=60)
    return r, time.time() - t


def test_a_physics_step_that_never_ends_ends_the_process_and_the_next_start_says_so(tmp_path):
    from rua.host2 import watchdog as W

    r, took = child(tmp_path, "hang", HOST2_STEP_LIMIT_S="1")
    assert r.returncode == -14 and "last" in r.stdout and "end" not in r.stdout and took < 20, (r.returncode, r.stderr[-500:])
    assert "tuck" in (tmp_path / "job.txt").read_text() and "in step" in (tmp_path / "hang_stacks.txt").read_text()
    said = []
    row = W.last_hang(tmp_path, said.append)
    assert row and "tuck" in row["job"] and "tuck" in said[0] and json.loads((tmp_path / "hangs.jsonl").read_text())["job"] == row["job"]
    assert W.last_hang(tmp_path, said.append) is None and len(said) == 1          # said once


def test_a_step_that_ends_and_an_idle_simulator_are_left_alone(tmp_path):
    r, _ = child(tmp_path, "none", HOST2_STEP_LIMIT_S="1")
    assert r.returncode == 0 and "end" in r.stdout and not (tmp_path / "hang_stacks.txt").read_text() and not (tmp_path / "job.txt").read_text(), r.stderr[-500:]


def test_limits_of_the_jobs(monkeypatch):
    from rua.host2 import watchdog as W

    for k in ("HOST2_WATCH_S", "HOST2_STEP_LIMIT_S", "HOST2_CTRL_LIMIT_S", "HOST2_JOB_LIMIT_S"):
        monkeypatch.delenv(k, raising=False)
    lim = W.limits()
    assert 0 < lim["step_s"] <= 120 and lim["step_s"] < lim["control_s"] < lim["job_s"]
    monkeypatch.setenv("HOST2_CTRL_LIMIT_S", "0")
    assert W.limits()["control_s"] == 0.0

    class T:
        got = None

        def begin(self, *a):
            T.got = a

        def end(self):
            T.got = "off"
    monkeypatch.setattr(W, "TIMER", T())
    monkeypatch.delenv("HOST2_CTRL_LIMIT_S")
    W.begin("TwoHandSession._act_main {}")
    assert T.got[1:] == (lim["step_s"], lim["control_s"])
    W.begin("Host.build")
    assert T.got[1] == 5 * lim["step_s"] and T.got[2] == lim["job_s"]            # a scene being loaded: longer steps are normal
    W.end()
    assert T.got == "off" and W.STATE["job"] is None


def test_the_watch_says_what_runs_and_gives_up_at_the_limit():
    from rua.host2 import watchdog as W

    said, ended, lim = [], [], {"watch_s": 1.0, "step_s": 60.0, "control_s": 2.0, "job_s": 100.0}
    w = W.Watch(threading.get_ident(), said.append, None, limits=lambda: lim, exit=ended.append)
    W.STATE.update(job="Session._act_main {'control': 'base'}", t0=time.time() - 1.5, n=7001)
    try:
        assert "base" in w.look()[0] and "test_the_watch_says" in said[0] and not ended
        assert w.look() == []                                                    # once a minute, not every look
        W.STATE["t0"] -= 1.0
        w.look()
        assert ended == [W.EXIT_CODE] and any("gives up" in x for x in said)
        W.STATE.update(job="Session.open", t0=time.time() - 50.0, n=7002)          # another job may take longer
        ended.clear()
        w.look()
        assert not ended
        b = W.busy()
        assert b["job"] == "Session.open" and 49 < b["busy_s"] < 60
    finally:
        W.STATE.update(job=None, t0=None)
    assert W.busy()["busy_s"] == 0.0


def test_the_host_installs_the_watch_after_its_routes():
    s = (REPO / "rua/host2/host.py").read_text()
    assert "_WD.install(G, log, out=OUT)" in s and s.index("_RWR.install(") < s.index("_WD.install(") < s.rindex("RH.main()")


def test_a_start_that_stands_still_is_seen():
    from rua.host2.start_host2 import Stall, cpu_s

    cpu = {"v": 0.3}
    s = Stall(1, stall_s=30.0, least_s=0.5, cpu=lambda _p: cpu["v"])
    assert not any(s(t) for t in range(0, 30, 3)) and s(33.0)                       # 0.3 s of work and then nothing for 30 s
    s = Stall(1, stall_s=30.0, least_s=0.5, cpu=lambda _p: cpu["v"])
    for t in range(0, 200, 3):                                                     # a start that works, slowly
        cpu["v"] += 0.1
        assert not s(float(t))
    assert not Stall(1, cpu=lambda _p: None)(100.0)                                # gone: not a stall
    assert cpu_s(os.getpid()) > 0 and cpu_s(2 ** 22 + 5) is None


def test_a_silent_simulator_is_given_time_while_its_scene_loads(tmp_path):
    from rua.rl_lab import fleet as F

    d = tmp_path / "hosts/slot3"
    d.mkdir(parents=True)
    (d / "host.pid").write_text("77")
    os.utime(d / "host.pid", (1000.0, 1000.0))
    far = 1000.0 + 5000.0
    run, load, lim = {"state": "running"}, {"state": "opening"}, F.HANG
    assert not F.silent_too_long(tmp_path, 3, run, lim, now=far)                     # the first look only starts the clock
    assert not F.silent_too_long(tmp_path, 3, run, lim, now=far + 80) and F.silent_too_long(tmp_path, 3, run, lim, now=far + 95)
    assert not F.silent_too_long(tmp_path, 3, load, lim, now=far + 240) and F.silent_too_long(tmp_path, 3, load, lim, now=far + lim["silent_loading_s"] + 1)
    (d / "host.pid").write_text("78")                                              # another process: its own clock, and it has only just started
    os.utime(d / "host.pid", (far + 500, far + 500))
    assert not F.silent_too_long(tmp_path, 3, run, lim, now=far + 510) and not F.silent_too_long(tmp_path, 3, run, lim, now=far + 700)


def test_a_repair_pass_waits_for_nobody_and_restarts_what_is_dead(tmp_path, monkeypatch, capsys):
    from rua.rl_lab import fleet as F

    F.write(tmp_path / "fleet.json", {"slots": {str(s): {"card": "7", "port": 19100 + s} for s in (1, 2, 3)}, "driver": None})
    for s in (1, 2, 3):
        (tmp_path / f"hosts/slot{s}").mkdir(parents=True)
        (tmp_path / f"hosts/slot{s}/host.log").write_text("x")
        (tmp_path / f"hosts/slot{s}/host.pid").write_text("1")
    up, down = [], []
    monkeypatch.setattr(F, "host_state", lambda R, s: {1: ("ok", {}), 2: ("silent", None), 3: ("dead", None)}[int(s)])
    monkeypatch.setattr(F, "host_up", lambda R, s, c, env=None, again=False: up.append((s, again)) or True)
    monkeypatch.setattr(F, "host_down", lambda R, s: down.append(s))
    monkeypatch.setattr(F, "health", lambda *a, **k: {})
    t = time.time()
    F.main(["ensure", "--run", str(tmp_path)])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["silent"] == [2] and out["hosts_restarted"] == [3] and up == [(3, True)] and not down and time.time() - t < 30
    monkeypatch.setattr(F, "silent_too_long", lambda *a, **k: True)
    F.main(["ensure", "--run", str(tmp_path)])
    assert down == [2] and (2, True) in up


def test_a_robot_whose_place_is_no_number_ends_the_verb_as_the_simulators_fault(monkeypatch):
    import types
    import torch
    from rua.host2 import scene as SC

    ex = types.ModuleType("matterix_tasks.chemlab_embodied.executor")
    ex._t, ex.DIVERGED_M = (lambda v: v), 100.0
    ex.SimDiverged = type("SimDiverged", (RuntimeError,), {})
    pk = types.ModuleType("matterix_tasks.chemlab_embodied")
    pk.executor = ex
    for n, m in (("matterix_tasks", types.ModuleType("matterix_tasks")), ("matterix_tasks.chemlab_embodied", pk), ("matterix_tasks.chemlab_embodied.executor", ex)):
        monkeypatch.setitem(sys.modules, n, m)

    class Scene(dict):
        env_origins = torch.zeros(1, 3)

    def env(p, q=(0.0, 1.0)):
        d = types.SimpleNamespace(root_link_pos_w=torch.tensor([list(p)]), joint_pos=torch.tensor([list(q)]))
        return types.SimpleNamespace(scene=Scene({SC.BODY_KEY: types.SimpleNamespace(data=d)}))
    nan = float("nan")
    assert SC.body_diverged(env((3.0, 2.0, 0.1))) is None and SC.body_diverged(types.SimpleNamespace(scene=Scene())) is None
    assert "body" in SC.body_diverged(env((nan, 2.0, 0.1))) and "body" in SC.body_diverged(env((300.0, 2.0, 0.1))) and "joints" in SC.body_diverged(env((3.0, 2.0, 0.1), (0.0, nan)))
    # the proxy raises what the session turns into DIVERGED (infra: no reward, the task opened again)
    e = env((nan, 0.0, 0.0))
    e.semantic_manager, e.episode_length_buf, e.common_step_counter = types.SimpleNamespace(step=lambda **k: None), 0, 0
    inner = types.SimpleNamespace(_diverged_now=lambda: None)
    s = SC.SimProxy.__new__(SC.SimProxy)
    s.env, s.inner, s.env_steps, s.on_env_step, s.diverged = e, inner, 0, None, None
    try:
        s._post()
        raise AssertionError("not raised")
    except ex.SimDiverged as exc:
        assert "body" in str(exc) and s.diverged == inner.diverged


def test_prisms_keep_the_round_within_a_twentieth_of_a_millimetre(monkeypatch):
    import math
    from rua.host2 import prisms as P

    monkeypatch.delenv(P.ENV, raising=False)
    assert not P.on()
    monkeypatch.setenv(P.ENV, "1")
    assert P.on()
    for r in (0.0019, 0.0065, 0.0085, 0.010):
        n = P.sides(r)
        assert P.N_MIN <= n <= P.N_MAX and r * (1 - math.cos(math.pi / n)) <= P.SAG_M * 1.0001


def test_children_of_a_dead_simulator_are_found_and_a_living_one_is_left_alone(tmp_path):
    from rua.host2 import start_host2 as SH

    run, proc = tmp_path / "slot4", tmp_path / "proc"
    run.mkdir()
    (run / "host.pid").write_text("100")

    def p(pid, ppid, *args):
        d = proc / str(pid)
        d.mkdir(parents=True)
        (d / "cmdline").write_bytes(b"\0".join(str(a).encode() for a in args) + b"\0")
        (d / "stat").write_text(f"{pid} (py) S {ppid} 1 1 0")
    p(100, 1, "python", "/x/run_frozen.py", "/x", run, "19104")
    p(101, 100, "python", "/x/run_frozen.py", "/x", run, "19104")
    p(200, 1, "python", "/x/run_frozen.py", "/x", tmp_path / "slot40", "19140")             # another slot's
    p(300, 1, "vim", run)
    assert SH.leftovers(run, proc) == []                                           # its simulator lives
    import shutil
    shutil.rmtree(proc / "100")
    assert SH.leftovers(run, proc) == [101]


def test_a_failed_start_says_why(tmp_path):
    from rua.rl_lab import fleet as F
    (tmp_path / "logs").mkdir()
    assert F.start_error(tmp_path, 3) == ""
    (tmp_path / "logs" / "start_slot3.err").write_text("Traceback\n  File x\nrua.isaac.pool.NoFreeCores: no free physical core for slot 3\n\n")
    assert F.start_error(tmp_path, 3).endswith("no free physical core for slot 3")
    (tmp_path / "logs" / "start_slot3.err").write_text("")
    (tmp_path / "logs" / "start_slot3.json").write_text('{"guard_rc": 3, "guard": ["a", "[guard] card 6 has 9 GB free: refused"]}')
    assert "card 6" in F.start_error(tmp_path, 3)


def test_a_picture_program_that_died_is_started_again(tmp_path, monkeypatch):
    """Without it every verb of a card's simulators ends as an infrastructure failure until a person comes (12-22: nobody looked after it)."""
    import http.server
    import threading
    import time
    from rua.rl_lab import fleet as F
    (tmp_path / "logs").mkdir()
    started = []
    monkeypatch.setattr(F.subprocess, "Popen", lambda cmd, **k: started.append((cmd[1:], k["env"]["RL_ROOT"])))

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200), self.end_headers(), self.wfile.write(b"{}")

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    plan = {"vision": {"7": f"http://127.0.0.1:{port}"}}
    assert F.eyes_up(tmp_path, plan) == {} and not started
    srv.shutdown(), srv.server_close()
    assert F.eyes_up(tmp_path, plan) == {"started": [port]}
    assert started == [([str(F.HERE / "eyes_up.sh"), "7", str(port), "-"], str(tmp_path))]
    # its process runs and is not up yet: left alone; silent for minutes: ended and started again
    (tmp_path / "logs" / f"eyes_{port}.pid").write_text("4242")
    killed, t = [], time.time()
    monkeypatch.setattr(F, "alive", lambda pid, *w: pid == 4242 and not killed)
    monkeypatch.setattr(F.os, "kill", lambda pid, sig: killed.append(pid))
    assert F.eyes_up(tmp_path, plan, t) == {"silent": [port]} and F.eyes_up(tmp_path, plan, t + 100) == {"silent": [port]} and len(started) == 1
    assert F.eyes_up(tmp_path, plan, t + F.EYES_SILENT_S + 1) == {"started": [port]} and killed == [4242] and len(started) == 2


def test_a_verb_waits_for_its_picture_program(monkeypatch):
    """A picture program that died is back after half a minute: the verb goes on; one that never comes, or that says no, ends the wait."""
    import urllib.error
    from rua.host2.vision import eyes as E
    clock, calls = [0.0], []
    monkeypatch.setattr(E.time, "time", lambda: clock[0])
    monkeypatch.setattr(E.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    class Ok:
        def read(self):
            return b'{"images": {}}'

    def answer(back_at, exc):
        def f(req, timeout=None):
            calls.append(clock[0])
            if clock[0] < back_at:
                raise exc
            return Ok()
        return f
    gone = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    monkeypatch.setattr(E.urllib.request, "urlopen", answer(38.0, gone))
    assert E.Eyes("http://127.0.0.1:1")._ask("/render", {}) == {"images": {}} and 38.0 <= clock[0] <= 46.0
    clock[0] = 0.0
    monkeypatch.setattr(E.urllib.request, "urlopen", answer(1e9, gone))
    with pytest.raises(E.EyesError):
        E.Eyes("http://127.0.0.1:1")._ask("/render", {})
    assert E.GONE_WAIT_S <= clock[0] <= E.GONE_WAIT_S + 6.0
    clock[0], calls[:] = 0.0, []
    monkeypatch.setattr(E.urllib.request, "urlopen", answer(1e9, urllib.error.HTTPError("u", 500, "no", {}, None)))
    with pytest.raises(E.EyesError):
        E.Eyes("http://127.0.0.1:1")._ask("/render", {})
    assert len(calls) == 3


def test_a_driver_nobody_hears_from_is_noticed_after_45_minutes(tmp_path):
    from rua.rl_lab import fleet as F
    d = F.driver_dir(tmp_path, 3)
    d.mkdir(parents=True)
    lim, t = dict(F.HANG), 1.8e9
    for f, age in (("progress.json", 5000), ("driver.log", 2600), ("model_calls.jsonl", 2650)):
        (d / f).write_text("{}")
        os.utime(d / f, (t - age, t - age))
    run = {"state": "running"}
    assert F.quiet(tmp_path, 3, run, lim, now=t) == ""                                  # a line 43 minutes ago: it may wait for the server
    assert "45 min" in F.quiet(tmp_path, 3, run, lim, now=t + 101)
    assert F.quiet(tmp_path, 3, {"state": "waiting"}, lim, now=t + 9999) == ""            # between two rounds nothing is written
    assert lim["quiet_s"] > 1800 + 240                                                    # longer than a reply (policy.py) and a control may take


def test_a_simulator_without_room_for_contacts_starts_again(tmp_path, monkeypatch):
    """PhysX dropped contacts (host.out says so): the simulator starts again, its driver stays and books an infrastructure failure; old lines are not counted twice."""
    from rua.rl_lab import fleet as F
    said = "[Error] [omni.physx.plugin] Reached maximum number of allocated blocks so 16k block allocation will fail!\n"
    for s in (3, 4):
        (tmp_path / "hosts" / f"slot{s}").mkdir(parents=True)
        (tmp_path / "hosts" / f"slot{s}" / "host.out").write_text("all is well\n" * 50)
        (tmp_path / "hosts" / f"slot{s}" / "host.log").write_text("x")
    assert F.contacts_lost(tmp_path, 3) == 0
    with open(tmp_path / "hosts" / "slot3" / "host.out", "a") as f:
        f.write(said * 7)
    F.write(tmp_path / "fleet.json", {"slots": {"3": {"card": 7, "port": 1}, "4": {"card": 7, "port": 2}}, "driver": {}, "vision": {}})
    did = []
    monkeypatch.setattr(F, "host_state", lambda R, s: ("ok", {}))
    monkeypatch.setattr(F, "driver_pid", lambda R, s: 1)
    monkeypatch.setattr(F, "driver_down", lambda R, s: did.append(("driver_down", s)))
    monkeypatch.setattr(F, "host_down", lambda R, s: did.append(("host_down", s)))
    monkeypatch.setattr(F, "host_up", lambda R, s, *a, **k: did.append(("host_up", s, k.get("again"))) or True)
    out = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: out.append(a[0]))
    F.main(["ensure", "--run", str(tmp_path)])
    first = json.loads(out[-1])
    F.main(["ensure", "--run", str(tmp_path)])
    monkeypatch.undo()
    assert did == [("host_down", 3), ("host_up", 3, True)], did
    assert first["contacts_lost"] == {"3": 7} and first["hosts_restarted"] == [3] and "contacts_lost" not in json.loads(out[-1])
    (tmp_path / "hosts" / "slot3" / "host.out").write_text(said)                              # the new start's file is shorter: counted from its beginning
    assert F.contacts_lost(tmp_path, 3) == 1 and F.contacts_lost(tmp_path, 3) == 0


def test_five_rooms_in_turn_are_loaded_once_each(monkeypatch):
    """Five labs on one card: with three rooms kept, first come first out, every picture loaded its room anew (4-11 s each, measured 12-22)."""
    pytest.importorskip("warp")
    import urllib.request
    from rua.host2.vision import raycast as R
    loads, srv = [], {}

    class Room:
        n_static = n_dynamic = 0
        bodies, load_s = [], 0.0

        def __init__(self, p):
            loads.append(p)
            self.n = 0

        def render(self, poses, cams, ss=2, marks=()):
            self.n += 1
            return {}
    real = R.ThreadingHTTPServer
    monkeypatch.setattr(R, "Scene", Room)
    monkeypatch.setattr(R, "ThreadingHTTPServer", lambda addr, h: srv.setdefault("s", real(addr, h)))
    monkeypatch.setattr(R, "KEEP", 6)
    threading.Thread(target=R.serve, args=("-", 0), daemon=True).start()
    t = time.time()
    while "s" not in srv and time.time() - t < 10:
        time.sleep(0.02)
    url = f"http://127.0.0.1:{srv['s'].server_port}/render"

    def ask(p):
        q = urllib.request.Request(url, json.dumps({"geom": p, "cams": []}).encode())
        return json.loads(urllib.request.urlopen(q, timeout=10).read())
    rooms = [f"/run/vision/geom_{k:016x}.npz" for k in range(5)]
    for _ in range(3):
        for p in rooms:
            ask(p)
    assert loads == rooms
    ask("/other/run/vision/" + rooms[0].rsplit("/", 1)[1])                       # the same room of another run
    assert loads == rooms
    ask("/run/vision/geom_00000000000000a1.npz"), ask("/run/vision/geom_00000000000000a2.npz")       # seven: the one not asked for longest went, room 0 was just asked for
    ask(rooms[0])
    assert len(loads) == 7
    ask(rooms[1])
    assert len(loads) == 8
    srv["s"].shutdown()


def test_a_lost_training_signal_is_said_and_teaches_nothing():
    """An error of /rua/x/reward left no trace: the turns after it were worth 0 and the last one got everything (2 of 223 verbs)."""
    from types import SimpleNamespace
    from rua.host2 import step_session as SS
    from rua.rl_lab import reward as RW
    link = SS.HostLink.__new__(SS.HostLink)
    link._post = lambda path, body=None: (_ for _ in ()).throw(SS.InfraError(f"{path}: 500: ImportError in_a_hand"))
    r = link.reward()
    assert "ImportError" in r["lost"]
    link._post = lambda path, body=None: (_ for _ in ()).throw(SS.InfraError(f"{path}: 404: no route"))
    assert link.reward() is None                                                             # a host that does not serve it: as before
    s = SimpleNamespace(link=SimpleNamespace(reward=lambda: r), phis=[], calls=3)
    assert SS.StepSession.reward_mark(s) == "" and s.phis == [{"turn": 3, "lost": r["lost"]}]
    row = {"verb_class": "pick", "turns": 2, "verdict": {"success": True}, "reward": [{"turn": 0, "phi": 0.1}, {"turn": 1, "phi": 0.4}, {"turn": 2, "phi": 0.9}]}
    good, bad = RW.verb_of(dict(row)), RW.verb_of(dict(row, reward=row["reward"][:2] + s.phis))
    assert not good["infra"] and good["blind"] == [] and bad["infra"] and bad["blind"]
