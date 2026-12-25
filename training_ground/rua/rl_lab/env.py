"""env.py - the training ground as one environment: a whole lab task in the whole lab room, one model reply per step.  For any trainer.

    from rua.rl_lab.env import RuaLabEnv
    with RuaLabEnv(port=19101) as env:                          # a running simulator (rua/rl_lab/host_up.sh SLOT CARD PORT)
        obs = env.reset("l6_lab1_gc_monitored_ester")           # start_command=0, on_fail="assist"
        while obs is not None:
            obs, reward, done, info = env.step(my_model(obs["messages"]))

obs     {"messages": the chat messages, pictures as data URLs, exactly as the step session builds them for the local model,
         "verb": {key, n, command, verb_class, instruction, station, turn, turns_left}}
reward  of that one reply: the change of the verb's potential phi (0 at worst, 1 = the lab judges it done) times the verb's weight, minus
        what the reply cost (nothing ran; something knocked over, dropped, spilled) - rua/rl_lab/reward.py; over a verb it adds up to
        phi_end - phi_start.  Another function of the verb's row: reward="module:name"
info    {"turn": what the reply did: phi before / after, stage, refused block, error,
         "verb": the judged verb's row when this reply ended one (fields: rua/host2/labtask/gate.py), else None,
         "between": the verbs that ran without the model since the last reply: automatic walks, assisted verbs, verbs with nothing to ask,
         "episode": at the end only: how it ended, the task's own score, what was asked / done / assisted}
done    the task is over: obs is None, info["episode"]["end"] says why

reset() opens the scene afresh (4-6 min); start_command=C / start_verb=N: what comes before is carried out by assistance, without the
model; hand_over="off": the item of a failed pick stays with the helper and its place, pour ... are not asked (default: the helper sets it
into the robot's hand, the pick itself stays failed).  reset() in the middle of a task gives the task up.  The driver (rua/host2/labtask/run.py) is the one of our own training loop;
it runs in a process of its own per environment (the lab's inventory switch and working folder are per process), so this class needs
the standard library only and any Python can use it.

The same over HTTP, one process for many simulators:
    python -m rua.rl_lab.env serve --ports 19101-19140 [--listen 18900] [--out DIR]
        GET  /envs                                                  -> {"envs": [{"env": 19101, "busy", "verb"}, ...]}
        POST /reset {"env": 19101, "task", "start_command", "on_fail", ...}   -> {"obs"}
        POST /step  {"env": 19101, "reply": "..."}                  -> {"obs", "reward", "done", "info"}
        POST /close {"env": 19101}                                  -> {"closed": true}
"""
from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SIM_PY = WH.SIM_PY
TASK = "l6_lab1_gc_monitored_ester"
RESET_KEYS = ("start_command", "start_verb", "on_fail", "walk", "doable", "turns", "max_verbs", "max_commands", "start_seed", "hand_over")


class EnvError(RuntimeError):
    """The simulator or the driver could not serve the call (the message says what)."""


# ------------------------------------------------------------------------------------------------ what a trainer uses
class RuaLabEnv:
    def __init__(self, port=19101, out_dir=None, *, vision_url=None, reward="rua.rl_lab.env:turn_reward", worker=None):
        """port: the simulator's; out_dir: where the episodes' records go (default ./rua_env_<port>); worker: another command line for the
        driver's process (tests)."""
        self.port, self.out = int(port), Path(out_dir or f"rua_env_{port}").resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.obs, self.info = None, {}
        a, b = socket.socketpair()
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", **({"RUA_VISION_URL": vision_url} if vision_url else {}))
        cmd = list(worker or [SIM_PY, "-B", "-m", "rua.rl_lab.env", "worker"]) + [str(b.fileno()), str(self.port), str(self.out), reward]
        with open(self.out / "driver.log", "a") as log:
            self.proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, pass_fds=[b.fileno()])
        b.close()
        self._sock, self._f = a, a.makefile("rwb")

    def _ask(self, **msg):
        try:
            self._f.write(json.dumps(msg).encode() + b"\n")
            self._f.flush()
            line = self._f.readline()
        except (OSError, ValueError) as exc:
            line, msg = b"", exc
        if not line:
            raise EnvError(f"the driver's process is gone (see {self.out / 'driver.log'})")
        r = json.loads(line)
        if r.get("error"):
            raise EnvError(r["error"])
        self.obs, self.info = r.get("obs"), r.get("info") or {}
        return r

    def reset(self, task=TASK, start_command=0, on_fail="assist", **opts):
        """-> the first observation.  opts: start_verb, walk ("auto" | "model"), doable (a body's name / file: verbs marked impossible are
        assisted; default "auto" = the simulator's body), turns (model replies per verb; the step session's TURNS), start_seed (room/starts.py), max_verbs, max_commands."""
        bad = set(opts) - set(RESET_KEYS)
        if bad:
            raise TypeError(f"reset() has no option {sorted(bad)}; it has {RESET_KEYS}")
        obs = self._ask(cmd="reset", task=task, start_command=start_command, on_fail=on_fail, **opts)["obs"]
        e = self.info.get("episode") or {}
        if obs is None and (e.get("error") or e.get("infra_at")):
            raise EnvError(f"the task did not open: {str(e.get('error') or e.get('infra_at'))[-600:]}")
        return obs                                     # None without an error: there was nothing to ask the model in the stretch

    def step(self, reply: str):
        if self.obs is None:
            raise EnvError("no verb is waiting for a reply: reset() first")
        r = self._ask(cmd="step", reply=str(reply))
        return r["obs"], r["reward"], r["done"], r["info"]

    def close(self):
        """Ends the episode (the simulator stays up for the next one)."""
        if self.proc.poll() is None:
            try:
                self._f.write(b'{"cmd": "close"}\n')
                self._f.flush()
                self.proc.wait(timeout=300)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.proc.terminate()
        self.obs = None
        for x in (self._f, self._sock):
            try:
                x.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ------------------------------------------------------------------------------------------------ the driver's process
def turn_reward(row) -> float:
    """What the last turn of a verb earned; row: a verb's row as in verbs.jsonl, also of a verb still open."""
    from rua.rl_lab import reward as RW

    v = RW.verb_of(row)
    t = v["turns"]
    return v["w"] * (v["phi"][t] - v["phi"][t - 1]) - RW.turn_costs(v, {})[t - 1] if t else 0.0


def last_turn(session):
    """This reply is the verb's last one, so that a done() in it counts (a done() before any robot call is left out while turns are left)."""
    if session is not None and getattr(session, "calls", None) is not None:
        session.turns = session.calls


class _Outside:
    """The model's place in the driver (step_session.StepSession calls generate once per turn): the messages go out, the reply comes in."""
    provider, model, verb_wall_s, waited_s = "outside", "outside", None, 0.0

    def __init__(self, talk, turns):
        self.talk, self.verb_calls, self.session, self.about, self._tag = talk, int(turns), None, {}, {}

    def context(self, **kw):
        self.about = dict(kw)

    def tag(self, **kw):
        self._tag = dict(kw)

    def generate(self, contents, *, system=None, purpose=None, **_):
        from rua.vlm import local_openai as LO                      # the same three steps as the local model's client
        messages, _n = LO.elide_images(LO.normalize(contents), LO.MAX_IMAGES)
        chat = LO.chat_messages(messages, str(system or "You are a careful assistant. Answer in the format asked for."))
        turn = int(self._tag.get("turn") or 1)
        verb = dict(self.about, verb_class=self._tag.get("verb_class"), step_task=self._tag.get("step_task"), turn=turn, turns_left=int(getattr(self.session, "turns", None) or self.verb_calls) - turn + 1)
        return type("Reply", (), {"text": self.talk.ask(chat, verb, self.session)})()


class _Talk:
    """One episode's side of the pipe."""

    def __init__(self, send, inbox, reward):
        self.send, self.inbox, self.reward = send, inbox, reward
        self.left = None                               # a reset / close that came while the task was running
        self.ex, self.ended, self.between, self.rows, self.asked = None, None, [], [], 0

    def ask(self, chat, verb, session) -> str:
        if self.left is not None:
            return "```python\ndone()\n```"
        r, info = self.result(session)
        now = time.time()
        if self.ex is not None:                        # the trainer's own time is not the verb's
            self.ex.paused_since = now
        self.send({"obs": {"messages": chat, "verb": verb}, "reward": r, "done": False, "info": info})
        self.asked += 1
        c = self.inbox.get()
        if self.ex is not None:
            self.ex.paused_s, self.ex.paused_since = self.ex.paused_s + time.time() - now, None
        if c.get("cmd") == "step":
            return str(c.get("reply") or "")
        self.left = c                                  # given up: the open verb ends here, the gate below stops the task
        last_turn(session)
        return "```python\ndone()\n```"

    def gate(self, ex, spec, ctx) -> bool:
        self.ex = ex
        return self.left is None

    def verb(self, e):
        """Every verb when it is over (executor.on_verb)."""
        row = {**{k: e.get(k) for k in ("n", "k", "verb_class", "instruction", "item", "target", "station", "verdict", "reward", "turns", "timing", "controls",
                                        "because", "by", "event", "assist", "wall_s") if e.get(k) is not None},
               "key": f"{e.get('step')}|{e.get('instruction')}", "command": e.get("step"), "assisted": bool(e.get("assisted"))}
        if e.get("because") == "start_command":
            return
        self.rows.append(dict(row, ep="0"))
        if row["assisted"] or e.get("by") == "auto":
            self.between.append({k: row[k] for k in ("key", "n", "verb_class", "assisted", "because", "by", "event", "assist") if k in row})
        elif not row.get("turns"):                     # no turn was asked (already done, not possible in this scene, never opened): the last reply's verb and reward stay
            self.between.append({k: row[k] for k in ("key", "n", "verb_class", "assisted", "verdict") if k in row})
        else:
            self.ended = row

    def result(self, session=None) -> tuple:
        """(reward, info) of the last reply."""
        row, between = self.ended, self.between
        self.ended, self.between = None, []
        turns = row
        if row is None and session is not None:        # the verb goes on: its row so far
            turns = {"verb_class": session.start.get("verb_class"), "reward": list(session.phis), "timing": list(session.timing), "turns": session.calls,
                     "verdict": {"success": bool((session.phis or [{}])[-1].get("success"))}}
        phis, tm = (turns or {}).get("reward") or [], (turns or {}).get("timing") or []
        n = int((turns or {}).get("turns") or 0)
        r = float(self.reward(turns)) if self.asked and n else 0.0
        info = {"verb": row, "between": between, "turn": None if not n else {
            "turn": n, "phi_before": (phis[-2] if len(phis) > 1 else {}).get("phi"), **{k: (phis[-1] if phis else {}).get(k) for k in ("phi", "stage", "success", "code", "events")},
            **{k: (tm[-1] if tm else {}).get(k) for k in ("rejected", "error", "n_prims")}}}
        return r, info


def _episode(c, talk, port, out):
    """One lab task by the driver of rua/host2/wholetask.py, with the outside model in its place."""
    from rua.host2 import step_session as SS
    from rua.host2.client import Client
    from rua.host2.labtask import doable as DO
    from rua.host2.labtask import gate as GT
    from rua.host2.labtask import places as PL
    from rua.host2.labtask import run as LR
    from rua.host2.wholetask import body_of_host

    client = Client(port)
    left = (client.get("/rua/health") or {}).get("ep")
    if left:                                           # this simulator is this environment's: what an earlier run left open is closed
        client.post("/rua/close", {"ep": left})
    turns = int(c.get("turns") or SS.TURNS)
    model = _Outside(talk, turns)
    body = c.get("doable") or "auto"
    body = None if body == "off" else body_of_host(client) if body == "auto" else body
    alive = GT._Alive(client)

    def marks(spec, ctx, start):
        return {"key": f"{ctx.step}|{spec.get('instruction')}", "n": PL.number(spec.get("k"), talk.ex.n_verb + 1), "command": ctx.step, "instruction": spec.get("instruction"),
                "item": spec.get("item"), "target": spec.get("target"), "station": spec.get("station")}

    def on_start(s):
        def up(ep):
            alive.ep = ep
        talk.ex, r = s.executor, s.executor.runner
        s.executor.places = PL.of_task(c.get("task") or TASK)        # a verb's number is its place in the list, also behind a refused command
        r.on_open = up
        up(r.ep)
    try:
        return LR.run_labtask(client, c.get("task") or TASK, lambda _start: model, out_dir=str(out), turns=turns, on_fail=c.get("on_fail") or "assist",
                              start_command=int(c.get("start_command") or 0), start_verb=int(c.get("start_verb") or 0), walk=c.get("walk") or "auto",
                              impossible=DO.impossible(body, c.get("task") or TASK) if body else None, gate=talk.gate, on_verb=talk.verb, max_verbs=c.get("max_verbs"),
                              max_commands=c.get("max_commands"), host_runner={"marks": marks}, on_start=on_start, start_seed=c.get("start_seed"),
                              hand_over=c.get("hand_over") not in (False, "off"))
    finally:
        alive.stop()


def _S(rows, score):
    """The share of the hand verbs passed that the model did (reward.episode_return: weights, partial credit), and the return with the task's score."""
    from rua.rl_lab import reward as RW

    return RW.episode_return([RW.verb_of(r) for r in rows], score=score)


def episode_info(rec, talk) -> dict:
    vs = [v for v in rec.get("verbs") or [] if v.get("because") != "start_command"]
    mine = [v for v in vs if not v.get("assisted") and v.get("by") != "auto"]
    return {**{k: rec.get(k) for k in ("ep", "end", "task_finished", "task_success", "score", "failed_at", "infra_at", "walks", "wall_s", "error")},
            "S": _S(talk.rows, (rec.get("score") or {}).get("score")), "replies": talk.asked, "verbs_asked": len(mine), "verbs_done": sum(1 for v in mine if (v.get("verdict") or {}).get("success")),
            "verbs_assisted": sum(1 for v in vs if v.get("assisted"))}


def worker(fd, port, out, reward, episode=_episode):
    import importlib

    f, inbox = socket.socket(fileno=int(fd)).makefile("rwb"), queue.Queue()

    def send(msg):
        f.write(json.dumps(msg, default=str).encode() + b"\n")
        f.flush()

    def read():
        try:
            for line in f:
                inbox.put(json.loads(line))
        except (OSError, ValueError):
            pass
        inbox.put({"cmd": "close"})                    # the trainer is gone
    threading.Thread(target=read, daemon=True).start()
    mod, _, name = reward.partition(":")
    k, c = 0, inbox.get()
    while c.get("cmd") != "close":
        if c.get("cmd") != "reset":
            send({"error": "no task is running: reset first"})
            c = inbox.get()
            continue
        talk = None
        try:
            talk = _Talk(send, inbox, getattr(importlib.import_module(mod), name))
            while (Path(out) / f"ep_{k + 1:04d}").exists():
                k += 1
            k += 1
            rec = episode(c, talk, int(port), Path(out) / f"ep_{k:04d}")
            r, info = talk.result()
            msg = {"obs": None, "reward": r, "done": True, "info": dict(info, episode=episode_info(rec, talk))}
        except Exception as exc:  # noqa: BLE001 - said to the trainer, the process stays for the next reset
            import traceback
            traceback.print_exc()
            msg = {"error": f"{type(exc).__name__}: {exc}"[:800]}
        if talk is not None and talk.left is not None:
            c = talk.left                              # nobody waits for this answer: the trainer asked for something else
            continue
        try:
            send(msg)
        except OSError:
            return
        c = inbox.get()


# ------------------------------------------------------------------------------------------------ over HTTP
def serve(ports, listen=18900, out=None, bind="127.0.0.1", make=RuaLabEnv, block=True):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    out = Path(out or "rua_envs").resolve()
    envs, locks = {}, {int(p): threading.Lock() for p in ports}

    def call(path, q):
        p = int(q.get("env") or 0)
        if p not in locks:
            return 404, {"error": f"no env {q.get('env')!r}; there are {sorted(locks)}"}
        if not locks[p].acquire(blocking=False):
            return 409, {"error": f"env {p} is answering another call"}
        try:
            if path == "/close":
                e = envs.pop(p, None)
                e.close() if e is not None else None
                return 200, {"closed": e is not None}
            if path == "/reset":
                if p not in envs or envs[p].proc.poll() is not None:
                    envs[p] = make(p, out / f"env_{p}")
                kw = {k: v for k, v in q.items() if k in ("task",) + RESET_KEYS}
                return 200, {"obs": envs[p].reset(**kw)}
            if p not in envs:
                return 409, {"error": f"env {p}: reset first"}
            obs, r, done, info = envs[p].step(q.get("reply") or "")
            return 200, {"obs": obs, "reward": r, "done": done, "info": info}
        except (EnvError, TypeError) as exc:
            return 500, {"error": str(exc)}
        finally:
            locks[p].release()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code, obj):
            b = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path != "/envs":
                return self._send(404, {"error": "GET /envs"})
            self._send(200, {"envs": [{"env": p, "busy": lk.locked(), "verb": ((envs[p].obs or {}).get("verb") if p in envs else None)} for p, lk in sorted(locks.items())]})

        def do_POST(self):
            try:
                q = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._send(400, {"error": "the body is not JSON"})
            self._send(*(call(self.path, q) if self.path in ("/reset", "/step", "/close") else (404, {"error": "POST /reset, /step or /close"})))

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer((bind, int(listen)), H)
    srv.daemon_threads = True
    srv.envs = envs
    if not block:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
    print(json.dumps({"listen": f"http://{bind}:{srv.server_address[1]}", "envs": sorted(locks), "records": str(out)}), flush=True)
    try:
        srv.serve_forever()
    finally:
        for e in envs.values():
            e.close()


def main(argv=None):
    import argparse

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["worker"]:
        return worker(*argv[1:5])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("serve",))
    ap.add_argument("--ports", required=True, help="the simulators' ports: 19101-19140 or 19101,19105")
    ap.add_argument("--listen", type=int, default=18900)
    ap.add_argument("--out", help="where the episodes' records go (default ./rua_envs)")
    a = ap.parse_args(argv)
    from rua.rl_lab.fleet import slots_of
    return serve(slots_of(a.ports), a.listen, a.out)


if __name__ == "__main__":
    sys.exit(main())
