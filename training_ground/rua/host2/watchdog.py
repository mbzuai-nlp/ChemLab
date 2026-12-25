"""The simulator's own watch over itself (agent "robust").

One thread of a host steps the physics; every robot control, read-out and scene build is a job on that thread's queue (RH.Q), and an
HTTP request waits for its job.  When a job does not end, everything else waits.  Seen 12-22: ONE PhysX step that never comes back (a
pipette that fell on the chassis, ordinary speeds; the physics worker runs on at 90 % CPU for more than ten minutes and the waiting thread
keeps the interpreter, so even /rua/health is silent).  This module makes a host say what it is doing, and gives a hopeless one up:

  * the job on the simulation thread and the HTTP requests in flight are written down when they start (a few microseconds each);
  * a job or a request older than HOST2_WATCH_S (60 s) gets the python stack of its thread written into host.log, again once a minute,
    with the physics steps done since the last look (0 = one single step, or no physics at all; many = slow, not stuck);
  * /rua/health and /health carry "busy_s" and "job" (and "waiting_s", "request": the oldest request that has not been answered);
  * one physics step longer than HOST2_STEP_LIMIT_S (60 s; five times that while a scene is being built), a robot control (/rua/act) older
    than HOST2_CTRL_LIMIT_S (900 s; a healthy regrip turn of 8000 steps took 244 s) or any other job older than HOST2_JOB_LIMIT_S (1800 s) ends the process.  The caller's request fails
    at once, the driver books an infrastructure failure (no verdict, no row), fleet.py starts a fresh simulator through the guard and the
    driver opens the task again at the same verb.  0 = never; HOST2_STEP_LIMIT_S=-60: the stacks are written after 60 s, again and again, and
    the process stays (a development host whose stuck step somebody wants to look at).

A step's limit is the kernel's own timer (setitimer, 0.4 us a step) with faulthandler's C handler behind it: it needs no interpreter, so it
works when native code keeps the interpreter to itself.  It writes the python stacks into OUT/hang_stacks.txt and ends the process by
SIGALRM.  OUT/job.txt names the job that ran; the next start of the same host says both in host.log and keeps them (OUT/hangs.jsonl).
Nothing attaches to the process from outside."""
from __future__ import annotations

import faulthandler
import json
import os
import signal
import sys
import threading
import time
import traceback

EXIT_CODE = 75
CONTROL_JOBS = ("_act_main",)                      # the jobs that are one robot control
BUILD_JOBS = ("Host.build", "swap_in", "_warm", "close_scene", "_start_doors", "_start_valves")       # a scene is loaded: its first steps are long
STATE = {"job": None, "t0": None, "n": 0, "steps": 0}
REQUESTS = {}                                      # thread id -> (path, t0, what was asked)
_LOCK = threading.Lock()


def _num(name, default):
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return float(default)


def limits() -> dict:
    return {"watch_s": _num("HOST2_WATCH_S", 60), "step_s": _num("HOST2_STEP_LIMIT_S", 60), "control_s": _num("HOST2_CTRL_LIMIT_S", 900),
            "job_s": _num("HOST2_JOB_LIMIT_S", 1800)}


class Timer:
    """The kernel's timer over the simulation thread's native code (module doc).  set(s): fires in s seconds unless set again; set(0): off."""

    def __init__(self, out, hard=True):
        self.hard, self.on = bool(hard), False
        self.file = open(os.path.join(str(out), "hang_stacks.txt"), "a")
        self.job = os.open(os.path.join(str(out), "job.txt"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        faulthandler.register(signal.SIGALRM, file=self.file, all_threads=True, chain=self.hard)       # chain: then the signal's own default, the end
        self.step_s = self.rest_s = 0.0

    def set(self, s):
        signal.setitimer(signal.ITIMER_REAL, s, 0.0 if self.hard else (s and 60.0))

    def begin(self, name, step_s, rest_s):
        t = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name}\n".encode()
        os.pwrite(self.job, t, 0)
        os.ftruncate(self.job, len(t))
        self.step_s, self.rest_s, self.on = step_s, rest_s, True
        self.set(rest_s)

    def end(self):
        self.on = False
        self.set(0.0)
        os.ftruncate(self.job, 0)


TIMER = None


def last_hang(out, log=print):
    """What the process before this one on the same folder was ended in (its stacks and job files are not empty) -> OUT/hangs.jsonl, one line in the log."""
    f, j = os.path.join(str(out), "hang_stacks.txt"), os.path.join(str(out), "job.txt")
    try:
        stacks, job = open(f).read(), (open(j).read().strip() if os.path.exists(j) else "")
    except OSError:
        return None
    if not stacks.strip():
        return None
    main = stacks.rsplit("Current thread", 1)[-1]
    row = {"seen": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job, "stack": main[:3000]}
    with open(os.path.join(str(out), "hangs.jsonl"), "a") as h:
        h.write(json.dumps(row) + "\n")
    os.replace(f, f + ".last")
    inner = [x.strip() for x in main.splitlines()[1:4]]
    log(f"WATCH the process before this one was ended by its own time limit in the job: {job}; innermost: {' < '.join(inner)[:400]} (hang_stacks.txt.last)")
    return row


def _inner(fn):
    """The function a wrapper of ours carries (phase_timer's run, this module's), for its name."""
    for _ in range(4):
        code, cells = getattr(fn, "__code__", None), getattr(fn, "__closure__", None)
        if code is None or not cells or "fn" not in code.co_freevars:
            return fn
        try:
            fn = cells[code.co_freevars.index("fn")].cell_contents
        except ValueError:
            return fn
    return fn


def job_name(fn, args=()) -> str:
    f = _inner(fn)
    name = (getattr(f, "__qualname__", None) or getattr(f, "__name__", None) or type(f).__name__).replace(".<locals>.", ":")
    a = args[0] if args else None
    if isinstance(a, dict) and a.get("control"):
        name += " " + json.dumps({k: v for k, v in a.items() if k in ("control", "hand", "xyz", "shape", "value", "station", "steps", "max_steps")}, default=str)[:300]
    return name


def is_control(name) -> bool:
    return any(c in str(name) for c in CONTROL_JOBS)


def is_build(name) -> bool:
    return any(c in str(name) for c in BUILD_JOBS)


def begin(name):
    """A job starts on the simulation thread."""
    STATE.update(job=name, t0=time.time(), n=STATE["n"] + 1)
    if TIMER is not None:
        lim = limits()
        TIMER.begin(name, abs(lim["step_s"]) * (5 if is_build(name) else 1), lim["control_s"] if is_control(name) else lim["job_s"])


def end():
    if TIMER is not None:
        TIMER.end()
    STATE.update(job=None, t0=None)


def busy() -> dict:
    """{'busy_s', 'job', 'waiting_s', 'request'}: what the simulation thread has been at, and the oldest unanswered request."""
    now, j, t0 = time.time(), STATE["job"], STATE["t0"]
    out = {"busy_s": round(now - t0, 1) if j is not None and t0 else 0.0, "job": j}
    if STATE.get("longest_step_s"):
        out.update(longest_step_s=STATE["longest_step_s"], longest_step_in=STATE.get("longest_step_in"))
    rs = sorted(list(REQUESTS.values()), key=lambda r: r[1])
    if rs:
        out.update(waiting_s=round(now - rs[0][1], 1), request=rs[0][0])
    return out


def wrap_queue(q):
    """Every job of the main-thread queue is written down while it runs (submit is called on the waiting thread, the job runs on the project)."""
    if getattr(q, "_watched", False):
        return q
    submit = q.submit

    def watched(fn, *args, timeout=3600.0, **kw):
        if q.on_owner():
            return fn(*args, **kw)
        name = job_name(fn, args)

        def run(*a, **k):
            begin(name)
            try:
                return fn(*a, **k)
            finally:
                end()
        return submit(run, *args, timeout=timeout, **kw)
    q.submit, q._watched = watched, True
    return q


def wrap_handler(H):
    """Every request of the /rua/* routes is written down while it is answered."""
    if getattr(H, "_watched", False):
        return H
    rua = H._rua

    def _rua(self, fn, req):
        i = threading.get_ident()
        what = {k: v for k, v in (req or {}).items() if k in ("action", "spec", "task", "names")} if isinstance(req, dict) else {}
        REQUESTS[i] = (getattr(self, "path", "?"), time.time(), str(what)[:300])
        try:
            return rua(self, fn, req)
        finally:
            REQUESTS.pop(i, None)
    H._rua, H._watched = _rua, True
    return H


def stack(ident, limit=60) -> str:
    f = sys._current_frames().get(ident)
    return "".join(traceback.format_stack(f, limit=limit)) if f is not None else "(no such thread)"


def top(ident, n=3) -> list:
    """The innermost lines of a thread, short (for several looks at a running loop)."""
    f = sys._current_frames().get(ident)
    return [f"{os.path.basename(x.filename)}:{x.lineno} {x.name}" for x in (traceback.extract_stack(f)[-n:] if f is not None else [])]


def count_steps(sim_cls=None) -> bool:
    """The simulation context's step() counts itself (whether a long job steps the physics at all, and how fast) and is timed (TIMER)."""
    try:
        if sim_cls is None:
            from isaaclab.sim import SimulationContext as sim_cls
        step = sim_cls.step
        if getattr(step, "_counted", False):
            return True

        def counted(self, *a, **k):
            t = STATE["t_step"] = time.time()
            STATE["steps"] += 1
            if TIMER is None or not TIMER.on:
                return step(self, *a, **k)
            TIMER.set(TIMER.step_s)
            try:
                return step(self, *a, **k)
            finally:
                TIMER.set(TIMER.rest_s)
                d = time.time() - t
                if d > STATE.get("longest_step_s", 0.0):
                    STATE["longest_step_s"], STATE["longest_step_in"] = round(d, 3), STATE["job"]
        counted._counted = True
        sim_cls.step = counted
        STATE["counted"] = True
        return True
    except Exception:  # noqa: BLE001 - only a number in a log line
        return False


class Watch(threading.Thread):
    def __init__(self, owner, log, out=None, *, every_s=2.0, again_s=60.0, limits=limits, exit=os._exit):
        super().__init__(daemon=True, name="host2-watch")
        self.owner, self.log, self.out, self.every, self.again, self.lim, self.exit = owner, log, out, every_s, again_s, limits, exit
        self.said, self.stop = {}, threading.Event()

    def look(self, now=None):
        """One look: what is too old is said (and, over the hard limit, ends the process).  -> what was said."""
        now, lim, out = now or time.time(), self.lim(), []
        j, t0, n = STATE["job"], STATE["t0"], STATE["n"]
        if j is not None and t0 and lim["watch_s"] and now - t0 > lim["watch_s"]:
            key = ("job", n)
            hard = lim["control_s"] if is_control(j) else lim["job_s"]
            last = self.said.get(key)
            if last is None or now - last[0] >= self.again or (hard and now - t0 > hard):
                steps, t1 = STATE["steps"], time.time()
                looks = []
                for _ in range(5):
                    looks.append(" < ".join(reversed(top(self.owner))))
                    time.sleep(0.05)
                did = steps - (last[1] if last else steps)
                msg = (f"WATCH the simulation thread has been at one job for {now - t0:.0f} s: {j}; physics steps since the last look: "
                       f"{did if last else '-'}, last step {('%.0f s ago' % (t1 - STATE['t_step'])) if STATE.get('t_step') else '-'}\n"
                       + "stack:\n" + stack(self.owner) + "five looks, 50 ms apart:\n  " + "\n  ".join(looks))
                self.said = {key: (now, steps)}
                self.log(msg)
                out.append(msg)
                if hard and now - t0 > hard:
                    self.give_up(f"one job for {now - t0:.0f} s (limit {hard:.0f} s): {j}", msg)
        for i, (path, t0r, what) in list(REQUESTS.items()):
            if j is None and lim["watch_s"] and now - t0r > lim["watch_s"]:                    # nothing runs on the simulation thread and still no answer: a lock
                key = ("req", i, t0r)
                last = self.said.get(key)
                if last is None or now - last[0] >= self.again:
                    self.said[key] = (now, 0)
                    msg = (f"WATCH {path} has not been answered for {now - t0r:.0f} s and the simulation thread is idle: {what}\nits stack:\n" + stack(i)
                           + "the simulation thread:\n" + stack(self.owner, 8))
                    self.log(msg)
                    out.append(msg)
                if lim["job_s"] and now - t0r > lim["job_s"]:
                    self.give_up(f"{path} not answered for {now - t0r:.0f} s", "")
        return out

    def give_up(self, why, stacks):
        self.log(f"WATCH this simulator gives up: {why}; the process ends (exit {EXIT_CODE}), fleet.py starts a fresh one")
        try:
            if self.out:
                with open(os.path.join(str(self.out), "gave_up.jsonl"), "a") as f:
                    f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), "why": why, "stacks": stacks[-6000:],
                                        "requests": [list(r) for r in REQUESTS.values()]}, default=str) + "\n")
        finally:
            self.exit(EXIT_CODE)

    def run(self):
        while not self.stop.wait(self.every):
            try:
                self.look()
            except Exception:  # noqa: BLE001 - the watch never ends the host by a fault of its own
                self.log("WATCH: " + traceback.format_exc()[-800:])


def install(G, log, out=None):
    """G: the globals of rua/isaac/host.py (RH, RuaH, ROUTES_GET); out: the host's folder (None: no timer, only the watch)."""
    global TIMER
    RH = G["RH"]
    if out is not None:
        try:
            last_hang(out, log)
            TIMER = Timer(out, hard=limits()["step_s"] >= 0)
        except Exception as exc:  # noqa: BLE001 - a host without it is as it was before 12-22
            log(f"watch: no step timer ({type(exc).__name__}: {exc})")
    wrap_queue(RH.Q)
    wrap_handler(G["RuaH"])
    count_steps()
    for path in ("/rua/health",):
        f = G["ROUTES_GET"].get(path)
        if f is not None and not getattr(f, "_watched", False):
            def health(_req=None, _f=f):
                return dict(_f(_req), **busy())
            health._watched = True
            G["ROUTES_GET"][path] = health
    w = Watch(RH.Q.owner.ident, log, out)
    w.start()
    log(f"watch: on, limits {limits()}")
    return w
