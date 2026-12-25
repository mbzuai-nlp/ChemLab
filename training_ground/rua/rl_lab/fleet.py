"""fleet.py - the simulators and the lab-task drivers of a training run.

    fleet.py plan   --run RUN --slots 1-40 --cards 4,5,6,7 --vision 4=URL,5=URL,... [--policy URL[,URL]] [--task T[,T2,..]] [--starts 10] ...
                                    write RUN/fleet.json: which simulators there are, on which card, and how their drivers run
    fleet.py ensure --run RUN       one pass: what is planned and not alive is started, what hangs is restarted (through the guard, by
                                    slot, one at a time per card), then the drivers likewise.  Safe to call again and again, and in the
                                    background: while one runs, another returns at once ("busy")
    fleet.py status --run RUN       one line per simulator: host, driver, round, verbs, what it is doing
    fleet.py whose  --run RUN [--slots 1-20]       are the simulators on its slots its own?  nothing = yes
    fleet.py down   --run RUN | --slots 1-20       drivers stopped by PID, then the simulators through the guard, several at a time
                                    (ensure and down use and end only what was started for RUN: slots are numbers all runs share; --of OTHER: that run's too, an exam's word for the run it examines)
                    (--drivers-only: the simulators stay up)
    fleet.py up     --slots 1-20 --card 4 [--batch 6]                    simulators only (no plan, no drivers), a few at a time
    fleet.py list   --policy URL[,URL] --vision CARD=URL[,...]           the live simulators as JSON, for collect.py

RUN (or env RL_ROOT) is the run folder:
    fleet.json              the plan (hand-editable: change a value, run ensure)
    gate/gate.json          the rounds, written by the training loop (rua/host2/labtask/gate.py)
    hosts/slot<k>/          the simulator's own files; it serves on port 19100 + k
    drivers/slot<k>/        its driver's output: progress.json, verbs.jsonl, episodes.jsonl, the policy's samples, driver.log
Never a second start while one runs: up, ensure and down take one lock per run folder (fleet.lock)."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [] if str(HERE.parents[1]) in sys.path else [str(HERE.parents[1])]
import rua                                                                                             # noqa: E402
from rua.host2 import cores as CORES                                                                   # noqa: E402
from rua.rl_lab import bodybook as BB                                                                 # noqa: E402
REPO = HERE.parents[1]
PY = WH.SIM_PY
PORT0 = 19100
TASK = "l6_lab1_gc_monitored_ester"
VERBS = {TASK: REPO / "rua/host2/checks/room/lab1_gc_ester_verbs_v2.json",
         "l6_lab1_acetanilide_campaign": REPO / "rua/host2/checks/room/lab1_acetanilide_verbs.json",
         **{f"l6_{n}": REPO / f"rua/host2/checks/room/{n}_verbs.json" for n in ("lab2_icp_calibration", "lab2_water_panel", "lab3_cuo_reduction", "lab4_sensitiser_qc_photoox",
                                                                                 "lab4_plga_np_size", "lab5_spray_dried_mannitol", "lab3_calcination", "lab5_parr_hydrogenation")}}         # the tasks whose verb list is written down (compile.py)
# how a run's drivers work unless the plan says otherwise (budgets in verbs and model calls; the wall cap is a safety net); turns, verb_calls
# None = the one default of the step session (rua/host2/step_session.TURNS)
DRIVER = {"task": TASK, "on_fail": "assist", "model": "rl", "turns": None, "verb_calls": None, "verb_wall_s": 3600,
          "reply_tokens": 1500, "doable": "auto", "hand_over": "on", "terminal": "gold", "env": {}}
EYES_SILENT_S = 180.0                                                                   # a picture program that runs and does not answer
HANG = {"host_silent_s": 90.0, "silent_loading_s": 900.0, "verb_s": None, "opening_s": 1800.0, "quiet_s": 2700.0}      # verb_s None: 2 x the verb's wall cap + 10 min
# silent_loading_s: while a scene is read from disk the interpreter answers nobody for a minute or two (run1 killed a healthy
# simulator for that at 15:04, and its restart kept every other repair waiting for 240 s).  A step that never ends is ended by the simulator
# itself (rua/host2/watchdog.py), so this limit is only the last resort.
RESTART_WINDOW_S = "10"        # a simulator that ran on this card a moment ago: the guard looks at the card's memory for 10 s, not 60


def root(a=None):
    r = getattr(a, "run", None) or os.environ.get("RL_ROOT")
    if not r:
        raise SystemExit("fleet.py: which run?  Say --run RUN (or set RL_ROOT)")
    return Path(r).resolve()


def slots_of(spec):
    out = []
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def read(f):
    try:
        return json.loads(Path(f).read_text())
    except (OSError, ValueError):
        return {}


def write(f, obj):
    tmp = Path(f).with_name(f".{Path(f).name}.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, f)


def book(R):
    """fleet.json; the older form (slot -> card, port and nothing else) is read as a plan without drivers."""
    d = read(R / "fleet.json")
    return d if "slots" in d or not d else {"slots": d, "driver": None}


def health(port, timeout=5):
    try:
        return json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/rua/health", timeout=timeout).read())
    except Exception:      # noqa: BLE001
        return None


def alive(pid, *words) -> bool:
    """The process runs and is the one meant (its command line has every word)."""
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError, TypeError):
        return False
    return bool(cmd.strip()) and all(w in cmd for w in words)


def locked(R, wait_s=0.0):
    """The run's fleet lock, or None when another fleet command holds it."""
    R.mkdir(parents=True, exist_ok=True)
    f, t0 = open(R / "fleet.lock", "a+"), time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            if time.time() - t0 >= wait_s:
                f.close()
                return None
            time.sleep(1.0)


# ------------------------------------------------------------------------------------------------ the task's fixed verb list
def verbs_file(task=TASK, env=None):
    """The file of the task's verb list, None = not written down.  A room variant whose gold differs (HOST2_ROOM_INVENTORY=<task>=<variant> in env)
    has its own list and verb numbers: checks/room/<name>_<variant>_verbs.json."""
    f = VERBS.get(task)
    rooms = (env or {}).get("HOST2_ROOM_INVENTORY", os.environ.get("HOST2_ROOM_INVENTORY"))          # nobody names one: what the simulators get (settings.env), else a room's steps would be counted by another list
    v = dict(x.split("=", 1) for x in str(rooms or "").split(",") if "=" in x).get(task)
    g = f.with_name(f"{f.name.split('_verbs')[0]}_{v}_verbs.json") if f and v else None
    f = g if g is not None and g.is_file() else f
    # 12-22 (HOST2_HAND_PARTS, labtask/expand.py): with the instruments' lids / doors asked of the hand a task has more verbs and other numbers:
    # <name>_parts_verbs.json; a task none of whose parts is one has no such file and keeps its list
    # (value 2, the person's moves are verbs too: <name>_parts2_verbs.json where a task has such a list, else the parts list)
    hp = value("HOST2_HAND_PARTS", env)
    for tag in (("parts",) if hp == "1" else ("parts", "parts2") if hp == "2" else ()):
        p = VERBS[task].with_name(f"{f.name.split('_verbs')[0].replace('_parts', '')}_{tag}_verbs.json")
        f = p if p.is_file() else f
    # (the parts that expand.HAND_PARTS_WAIT keeps from the hand until their setting is on): with it they are verbs, the numbers are other ones, <name>_parts_<tag>_verbs.json:
    # told = the Litesizer's lid (HOST2_PARTS_TOLD), shield = the Autosorb's (HOST2_COVER_REPAIR names it), vent = the Parr's handle (HOST2_PARR_VENT),
    # xrd = the diffractometer's door (HOST2_XRD_DOOR=2)
    if f and "_parts" in f.name:
        for tag, there in (("told", setting("HOST2_PARTS_TOLD", env)), ("shield", "antonpaar_autosorb6100" in value("HOST2_COVER_REPAIR", env).split(",")), ("vent", setting("HOST2_PARR_VENT", env)), ("xrd", value("HOST2_XRD_DOOR", env) == "2")):
            p = f.with_name(f"{f.name.split('_verbs')[0]}_{tag}_verbs.json")
            f = p if there and p.is_file() else f
    # 12-22 (HOST2_GC_SAMPLER, rua/host2/gc_sampler.py): with the sampler on the GC a task that injects has no oven-door verbs and other numbers:
    # <name>[_parts]_sampler_verbs.json; a task without the GC has no such file and keeps its list
    s = f.with_name(f"{f.name.split('_verbs')[0]}_sampler_verbs.json") if f and setting("HOST2_GC_SAMPLER", env) else None
    f = s if s is not None and s.is_file() else f
    # (HOST2_RIGHT_LEAF, labtask/leaves.py): the units of the task that are opened leaf by leaf have two verbs a command: <the list>_leaves_verbs.json, made from the list chosen above
    s = f.with_name(f"{f.name.split('_verbs')[0]}_leaves_verbs.json") if f and setting("HOST2_RIGHT_LEAF", env) else None
    f = s if s is not None and s.is_file() else f
    # (HOST2_IKA_KNOBS, rua/host2/ika_knobs.py): the hot plate's four presses name the key under the knob, not the Menu key; the numbers are the same, the sentences are not:
    # <the list>_knobs_verbs.json, made from the list chosen above; a task without the plate has no such file and keeps its list
    s = f.with_name(f"{f.name.split('_verbs')[0]}_knobs_verbs.json") if f and setting("HOST2_IKA_KNOBS", env) else None
    f = s if s is not None and s.is_file() else f
    # (HOST2_ATR_SAMPLE, rua/host2/room/atr_unit.py): "load the sample" of the infrared spectrometer is a hand's step: one verb more: <the list>_atr_verbs.json
    s = f.with_name(f"{f.name.split('_verbs')[0]}_atr_verbs.json") if f and setting("HOST2_ATR_SAMPLE", env) else None
    return s if s is not None and s.is_file() else f


def start_script() -> str:
    """host_up.sh as text: the values a simulator starts with (rua/tests/conftest.py gives the tests of a frozen version the live repo's, all switches off)."""
    return (HERE / "host_up.sh").read_text()


def value(name, env=None) -> str:
    """A setting of the plan's simulators as written: the plan's own value, else what host_up.sh starts a simulator with."""
    v = (env or {}).get(name)
    if v is None:
        m = re.search(name + r"=\$\{" + name + r":-([\w,]*)\}", start_script().split("start_host2", 1)[-1])
        v = os.environ.get(name) or (m[1] if m else "0")
    return str(v)


def setting(name, env=None) -> bool:
    """A 0 / 1 setting of the plan's simulators: the plan's own value, else what host_up.sh starts a simulator with."""
    return value(name, env) == "1"


def hand_parts(env=None) -> bool:
    """HOST2_HAND_PARTS of the plan's simulators (1, or 2 = the person's moves too): the plan's own value, else what host_up.sh starts a simulator with."""
    return value("HOST2_HAND_PARTS", env) in ("1", "2")


def other_lab(task, env, h) -> str:
    """12-23: does the simulator (h = its health) have another room than the plan (env = its host_env), or settings that another verb list belongs to?  Then the driver would count
    and learn verbs under wrong numbers without a word: it is not started.  -> why, "" = the same, or a simulator that does not say (a stand-in, older code)."""
    if not isinstance(h, dict) or "room_inventory" not in h or task not in VERBS:
        return ""
    from rua.host2.room import port as PT

    env = env or {}
    mine, its = (PT.room_file(task, x).name for x in (env.get("HOST2_ROOM_INVENTORY", os.environ.get("HOST2_ROOM_INVENTORY")), h["room_inventory"]))
    if mine != its:
        return f"the simulator has the room {its}, the plan {mine} for {task}: HOST2_ROOM_INVENTORY belongs into the plan (fleet.py plan --host-env), not into host_up.sh"
    covers = [x for x in str(h.get("covers") or "").split(",") if x]
    said = {**env, **{f"HOST2_{k.upper()}": str(h[k]) for k in ("hand_parts", "parts_told", "right_leaf", "gc_sampler", "room_inventory") if h.get(k) is not None},
            "HOST2_COVER_REPAIR": ",".join(x for x in covers if x not in ("parr_4591:vent", "rigaku_miniflex600:door")), "HOST2_PARR_VENT": str(int("parr_4591:vent" in covers)),
            "HOST2_XRD_DOOR": "2" if "rigaku_miniflex600:door" in covers else "0"}
    a, b = verbs_file(task, env), verbs_file(task, said)
    if a != b and [(v["verb_class"], v["key"]) for v in verb_list(task, a)] != [(v["verb_class"], v["key"]) for v in verb_list(task, b)]:
        return f"the simulator's settings belong to the verb list {b.name}, the plan's to {a.name} for {task}"
    return ""


def verb_list(task=TASK, file=None) -> list:
    """The task's fixed verb list, walks included: [{n, command, verb_class, key, item}] (made by rua/host2/labtask/compile.py)."""
    d = json.loads(Path(file or VERBS[task]).read_text())
    vs = [(c["i"], v) for c in d["commands"] for v in c.get("verbs") or []]
    return [{"n": i, "k": i, "command": c, "verb_class": v["verb_class"], "item": v.get("item"), "key": f"{c}|{v.get('instruction')}"} for i, (c, v) in enumerate(vs, 1)]


def stretches(verbs, m) -> list:
    """[(first verb, verb to stop before)]: m stretches with about the same number of hand verbs, cut where nothing is in a hand."""
    held, free, hand = None, [], 0
    for v in verbs:
        if held is None and v["verb_class"] != "base":
            free.append((v["n"], hand))                # may start here, after so many hand verbs
        hand += v["verb_class"] != "base"
        held = v["item"] if v["verb_class"] == "pick" else None if v["verb_class"] == "place" else held
    m, cuts = max(1, min(int(m), len(free))), [free[0][0]]
    for i in range(1, m):
        n = min(free, key=lambda f: abs(f[1] - i * hand / m))[0]
        if n > cuts[-1]:
            cuts.append(n)
    return list(zip(cuts, cuts[1:] + [len(verbs) + 1]))


# ------------------------------------------------------------------------------------------------ simulators
def lab_env(task) -> dict:
    """The room of a whole-lab task (l6_lab3_... -> room:lab3), for its simulator and its driver; a --host-env HOST2_SCENE=... wins.  Without it
    every simulator of the plan stood in lab 1 whatever its task (12-22: 'no station ws_spray' in lab 5's task)."""
    m = re.match(r"l6_(lab\d+)_", str(task or ""))
    return {"HOST2_SCENE": f"room:{m[1]}"} if m else {}


def host_up(R, s, card, env=None, again=False, body=None, of=None) -> bool:
    """again: it ran here until a moment ago (a restart).  body: the slot's own (bodybook.py); None: the run's RL_BODY.  of: it stands in the place of one of that run's (an exam), which may end it too."""
    p = subprocess.run([str(HERE / "host_up.sh"), str(s), str(card), str(PORT0 + s), *[f"{k}={v}" for k, v in (env or {}).items()]],
                       stdin=subprocess.DEVNULL, env=dict(os.environ, RL_ROOT=str(R), **({"RL_BODY": body} if body else {}), **({"RUA_GUARD_FOR": str(of)} if of else {}), **({"RUA_GUARD_WINDOW_S": RESTART_WINDOW_S} if again and not os.environ.get("RUA_GUARD_WINDOW_S") else {})))
    return p.returncode == 0 and health(PORT0 + s) is not None


def eyes_up(R, plan, now=None) -> dict:
    """The picture programs of the plan put right: one that is gone is started again on its card, one of ours that runs and has not answered for
    EYES_SILENT_S is ended first.  Without it every verb of every simulator on that card ends as an infrastructure failure, all night.
    -> {"started": [ports], "silent": [ports]}, nothing in it when all answer"""
    now, out = now or time.time(), {}
    for card, url in (plan.get("vision") or {}).items():
        port = int(url.rsplit(":", 1)[1].split("/")[0])
        mark, pidf = R / "logs" / f"eyes_{port}.silent", R / "logs" / f"eyes_{port}.pid"
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=10) as r:
                r.read()
            mark.unlink(missing_ok=True)
            continue
        except Exception as exc:  # noqa: BLE001 - any failure: it is gone, or it does not answer
            gone = "refused" in str(exc)
        try:
            pid = int(pidf.read_text())
            pid = pid if alive(pid, "raycast", str(port)) else None
        except (OSError, ValueError):
            pid = None
        if not mark.is_file():
            write(mark, {"since": now})
        if pid and now - float(read(mark).get("since") or now) > EYES_SILENT_S:      # ours, and stuck
            os.kill(pid, signal.SIGKILL)
            pid, gone = None, True
        if pid is None and gone:
            with open(R / "logs" / "eyes_start.out", "a") as f:
                subprocess.Popen(["bash", str(HERE / "eyes_up.sh"), str(card), str(port), "-"], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, RL_ROOT=str(R)), start_new_session=True)
            mark.unlink(missing_ok=True)
            out.setdefault("started", []).append(port)
        else:                                                                        # starting, busy, or somebody else's
            out.setdefault("silent", []).append(port)
    return out


def start_error(R, s) -> str:
    """Why the start that just failed failed, in one line (no free core, the guard's refusal, ...); '' when nothing was written."""
    try:
        said = [x.strip() for x in (R / "logs" / f"start_slot{s}.err").read_text().splitlines() if x.strip()]
        return (said or [str(x) for x in read(R / "logs" / f"start_slot{s}.json").get("guard") or []] or [""])[-1][-200:]
    except (OSError, ValueError):
        return ""


def host_down(R, s, of=None):
    """Ends slot s's simulator when it was started for the folder R (or for the run `of`: an exam's plan stands on that run's simulators).  Another's is left alone (not_ours).  -> the last line of host_down.sh"""
    return subprocess.run([str(HERE / "host_down.sh"), *(["--of", str(of)] if of else []), str(s)], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          env=dict(os.environ, RL_ROOT=str(R))).stdout.strip()[-600:]


def not_ours(said) -> str:
    """host_down's line: the folder the simulator was started for when it was left alone; '' = it was not."""
    m = re.search(r"LEFT ALONE: .*? was started for ([^\s,]+)", str(said or ""))
    return m[1] if m else ""


def another(R, s, of=None) -> str:
    """The folder that slot s's living simulator was started for, when that is neither R nor the run `of` ('' = it is, or the guard has none written down).  Slots and ports are numbers that
    all runs share: what answers on R's port need not be R's (12-23: a driver of an old run would have closed the open episode of the running one's simulator)."""
    base = os.environ.get("RUA_GUARD_DIR") if os.environ.get("RUA_GUARD_TEST") == "1" else None                      # (the tests' own)
    d = read(Path(base or WH.SLOTS) / (f"slot{s}" if int(s) != 1 else "") / "host.json")
    try:
        cmd = Path(f"/proc/{int(d['host_pid'])}/cmdline").read_bytes().replace(b"\0", b" ").rstrip(b" ").decode(errors="replace")
        if str(d["port"]) != str(PORT0 + int(s)) or cmd != d["cmdline"]:
            return ""
        root = re.sub(r"/hosts/slot\d+$", "", os.path.realpath(d["run_dir"]))
    except (OSError, KeyError, TypeError, ValueError):
        return ""
    ours = [os.path.realpath(x) for x in (R, of) if x]                          # a folder inside the other is one's own too: an exam laid under the folder its simulators were started with
    return "" if d.get("for_run") in ours or any((root + "/").startswith(x + "/") or (x + "/").startswith(root + "/") for x in ours) else root


def others(R, slots, of=None) -> dict:
    """{folder: [slots]} of the slots whose living simulator was started for another folder."""
    out = {}
    for s in slots:
        if whose := another(R, s, of):
            out.setdefault(whose, []).append(int(s))
    return out


def host_state(R, s, of=None) -> tuple:
    """('ok' | 'dead' | 'silent', health): silent = its process runs and does not answer (starting, or hung).  of: that run's simulator counts as well (an exam's plan stands on it)."""
    h = health(PORT0 + s)
    if h is not None:
        return "ok", h
    for d in (R, of) if of else (R,):
        try:
            if alive((Path(d) / "hosts" / f"slot{s}" / "host.pid").read_text().strip()):
                return "silent", None
        except OSError:
            pass
    return "dead", None


def exiting(R, s, wait_s=90.0) -> float:
    """A simulator that has just ended is not gone yet: the kernel takes its memory back (40 s measured after a step that never ended), and
    the guard still calls it alive.  Waits until it is gone.  -> seconds waited"""
    t0 = time.time()
    try:
        pid = int((R / "hosts" / f"slot{s}" / "host.pid").read_text())
    except (OSError, ValueError):
        return 0.0
    while Path(f"/proc/{pid}").exists() and not alive(pid) and time.time() - t0 < wait_s:
        time.sleep(1.0)
    return round(time.time() - t0, 1)


def silent_too_long(R, s, prog, lim=None, now=None) -> bool:
    """A simulator that runs and does not answer: since when, over all passes (hosts/slotN/silent.json), and is that too long?  Asked only
    while it is silent; an answer clears the note (cmd_ensure)."""
    lim, now, d = lim or HANG, now or time.time(), R / "hosts" / f"slot{s}"
    note = read(d / "silent.json")
    try:
        pid = int((d / "host.pid").read_text())
        born = (d / "host.pid").stat().st_mtime
    except (OSError, ValueError):
        pid, born = None, 0.0
    if note.get("pid") != pid or not note.get("since"):
        note = {"pid": pid, "since": now}
        write(d / "silent.json", note)
    loading = prog.get("state") == "opening" or now - born < lim["silent_loading_s"]
    return now - note["since"] >= (lim["silent_loading_s"] if loading else lim["host_silent_s"])


# ------------------------------------------------------------------------------------------------ drivers
def driver_dir(R, s):
    return R / "drivers" / f"slot{s}"


def driver_pid(R, s):
    """The running driver's pid (the one this folder's progress / pid file names, and it is one of ours), or None."""
    d = driver_dir(R, s)
    try:
        pid = int((d / "driver.pid").read_text())
    except (OSError, ValueError):
        return None
    return pid if alive(pid, "rua.host2.wholetask", str(d)) else None


def driver_up(R, s, v, plan):
    c = {**DRIVER, **(plan.get("driver") or {}), **(v.get("driver") or {})}          # a simulator's own values win (several tasks in one run)
    d = driver_dir(R, s)
    d.mkdir(parents=True, exist_ok=True)
    pol, vis = plan.get("policy") or [], plan.get("vision") or {}
    order = sorted(plan["slots"], key=int).index(str(s))
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               **({"RUA_LOCAL_VERB_CALLS": str(c["verb_calls"])} if c["verb_calls"] else {}), RUA_LOCAL_VERB_WALL_S=str(c["verb_wall_s"]), RUA_LOCAL_REPLY_TOKENS=str(c["reply_tokens"]))
    if pol:
        env["RUA_LOCAL_URL"] = v.get("policy") or pol[order % len(pol)]
    env.pop("RL_MODEL", None)                                                        # a training's drivers take replies of the run's own model only (policy.py)
    if plan.get("model"):
        env["RL_MODEL"] = plan["model"]
    if vis.get(str(v["card"])):
        env["RUA_VISION_URL"] = vis[str(v["card"])]
    env.update({k: str(x) for k, x in {**lab_env(c["task"]), **(plan.get("host_env") or {}), **BB.host_env(v.get("body")), **(v.get("env") or {}), **(c.get("env") or {})}.items()})   # a room setting holds for both sides
    env.pop(BB.ENV, None)
    if BB.other(plan, s):
        env[BB.ENV] = v["body"]                                                      # its rows, rests and near starts are booked by themselves
    model = f"rl:{d}" if c["model"] == "rl" else c["model"].replace("{out}", str(d))
    cmd = [PY, "-B", "-m", "rua.host2.wholetask", "labtask", "--port", str(v["port"]), "--task", c["task"], "--model", model, "--out", str(d),
           "--gate", str(R / "gate"), "--on-fail", c["on_fail"], "--doable", c["doable"], "--hand-over", c["hand_over"],
           "--terminal", c["terminal"]]
    cmd += ["--turns", str(c["turns"])] if c["turns"] else []
    for k, f in (("start_verb", "--start-verb"), ("start_command", "--start-command"), ("stop_verb", "--stop-verb"), ("episodes", "--episodes"),
                 ("walk", "--walk"), ("start_seed", "--start-seed")):
        x = v.get(k) if v.get(k) is not None else c.get(k)
        if x or (x == 0 and k == "start_seed"):
            cmd += [f, str(x)]
    log = open(d / "driver.log", "a")
    log.write(f"\n== {time.strftime('%Y-%m-%d %H:%M:%S')} driver start\n")
    log.flush()
    p = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (d / "driver.pid").write_text(str(p.pid))
    return p.pid


# A driver is ended between two questions, not within one, and waits at most this long for its open answer (RL_ASK_S=0 = ended at once, as before): SGLang never takes a request back
# whose asker leaves while it waits in the queue, its policy stays in use, and the server is started again two versions later (run6 18:34 to 18:38, nine such requests; run4 12-23 22:23).
ASK_S = float(os.environ.get("RL_ASK_S") or 60)


def asking(pid, ports) -> bool:
    """Has this process a question open at a policy server: a connection that stands or is being made (one connection a question, vlm/local_openai.py)."""
    own = set()
    try:
        for x in os.listdir(f"/proc/{pid}/fd"):
            try:
                own.add(os.readlink(f"/proc/{pid}/fd/{x}"))
            except OSError:
                pass
        rows = [z.split() for z in Path(f"/proc/{pid}/net/tcp").read_text().splitlines()[1:]]
    except OSError:
        return False
    return any(r[3] in ("01", "02") and int(r[2].rsplit(":", 1)[1], 16) in ports and f"socket:[{r[9]}]" in own for r in rows)


def end_between(pid, ports, ask_s) -> bool:
    """SIGTERM between two questions.  Held still for the look, so that none begins between the look and the end; quiet twice: its last row is written.  -> False: still asking after ask_s, ended all the same."""
    t0, calm = time.time(), 0
    while True:
        late = time.time() - t0 > ask_s
        try:
            os.kill(pid, signal.SIGSTOP)
            try:
                t1 = time.time()
                while time.time() - t1 < 1 and Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in "TtZ":
                    time.sleep(0.01)
                calm = 0 if asking(pid, ports) else calm + 1
                if calm > 1 or late:
                    os.kill(pid, signal.SIGTERM)                                     # taken as soon as it goes on
            finally:
                os.kill(pid, signal.SIGCONT)
        except (OSError, IndexError):                                                # it ended by itself
            return True
        if calm > 1 or late:
            return calm > 1
        time.sleep(0.1 if calm else 0.3)


def driver_down(R, s, wait_s=10.0):
    pid = driver_pid(R, s)
    if pid is None:
        return False
    plan = book(R)
    ports = {int(m[1]) for u in [*(plan.get("policy") or []), ((plan.get("slots") or {}).get(str(s)) or {}).get("policy")] if u and (m := re.search(r":(\d+)(?:/|$)", u.split("//")[-1]))}
    if ASK_S <= 0 or not ports:
        os.kill(pid, signal.SIGTERM)
    elif not end_between(pid, ports, ASK_S):
        print(f"slot {s}: its question was still open after {ASK_S:.0f} s and is cut off", file=sys.stderr, flush=True)
    t0 = time.time()
    while alive(pid) and time.time() - t0 < wait_s:
        time.sleep(0.2)
    if alive(pid, "rua.host2.wholetask"):
        os.kill(pid, signal.SIGKILL)
    return True


def free_host(s) -> bool:
    """The episode a stopped driver left open on its simulator is closed: the next driver finds it free."""
    ep = (health(PORT0 + s) or {}).get("ep")
    try:
        q = urllib.request.Request(f"http://127.0.0.1:{PORT0 + s}/rua/close", json.dumps({"ep": ep}).encode(), {"Content-Type": "application/json"})
        return bool(ep) and urllib.request.urlopen(q, timeout=120).status == 200
    except Exception:  # noqa: BLE001 - the next driver of a gate closes it as well (labtask/gate.py)
        return False


def hung(plan, prog, now=None) -> str:
    """Why this driver's work is stuck ('' = it is not): one verb far over its wall cap, or a scene that never opens."""
    now, st = now or time.time(), prog.get("state")
    c = dict(DRIVER, **(plan.get("driver") or {}))
    lim = dict(HANG, **(plan.get("hang") or {}))
    verb_s = lim["verb_s"] or 2 * float(c["verb_wall_s"]) + 600
    if st == "running" and prog.get("t_verb") and now - max(prog["t_verb"], prog.get("t") or 0) > verb_s:
        return f"one verb for {(now - prog['t_verb']) / 60:.0f} min"
    if st == "opening" and prog.get("t") and now - prog["t"] > lim["opening_s"]:
        return f"scene opening for {(now - prog['t']) / 60:.0f} min"
    return ""


FLOOD = b"Reached maximum number of allocated blocks"


def contacts_lost(R, s, most=8 << 20) -> int:
    """How often PhysX has said since the last look that it had no room for more contacts (host.out).  Then contacts were dropped (things fall through each
    other, vials fly away) and the 1-6 GB it took stay taken: that simulator's verb is worth nothing, it starts again (12-22: six of run1's 32,
    an earlier check).  Only the new part of the file is read, at most `most` bytes of it."""
    f, mark = R / "hosts" / f"slot{s}" / "host.out", R / "hosts" / f"slot{s}" / "host_out.seen"
    try:
        size = f.stat().st_size
        at = int(read(mark).get("at") or 0)
        at = 0 if size < at else at                                          # a new start writes a new file
        with open(f, "rb") as h:
            h.seek(at)
            n = h.read(most).count(FLOOD)
        if size != at:
            write(mark, {"at": size})
        return n
    except OSError:
        return 0


def quiet(R, s, prog, lim, now=None) -> str:
    """A driver in the middle of a verb of which nothing has been heard for quiet_s: no reply, no line in its log, no progress ('' = all is well).  Before
 such a driver was only noticed after twice the verb's wall cap, more than two hours.  A reply may be waited for 30 minutes (policy.py)."""
    if prog.get("state") != "running":
        return ""
    now, t = now or time.time(), []
    for f in ("driver.log", "model_calls.jsonl", "progress.json"):
        try:
            t.append((driver_dir(R, s) / f).stat().st_mtime)
        except OSError:
            continue
    return f"nothing heard from the driver for {(now - max(t)) / 60:.0f} min" if t and now - max(t) > lim["quiet_s"] else ""


# ------------------------------------------------------------------------------------------------ commands
DRIVER_OWN = ("RUA_TURNS", "RUA_OLD_TURNS", "RUA_THOUGHT")           # a plan keeps these with its drivers


def with_settings(env=None) -> dict:
    """A new plan's host_env: the version's own settings (settings.env, or what the environment says for them), those of env over them."""
    return {**{k: os.environ[k] for k in rua.SETTINGS if k not in DRIVER_OWN and k in os.environ}, **(env or {})}


def cmd_plan(a):
    """Which simulators, on which cards, and where in the task each one starts: --starts S spreads them over S places of the task's verb
    list with the same number of hand verbs between them, none in the middle of a carry; the simulators that share a start do the same
    verbs in the same round (several tries of one verb to compare).  Several tasks (--task A,B,..): the simulators are shared out among
    them, each stays with its task (its room is loaded once), and the S places are shared out too (at least one per task).  A task
    named twice (A,A,B) gets twice as many of both."""
    R = root(a)
    for d in ("gate", "drivers", "hosts", "logs", "vision"):
        (R / d).mkdir(parents=True, exist_ok=True)
    plan = book(R) or {"slots": {}}
    cards = [int(c) for c in str(a.cards or a.card).split(",")]
    ids = slots_of(a.slots)
    tasks = [t.strip() for t in (a.task or (plan.get("driver") or {}).get("tasks") or (plan.get("driver") or {}).get("task") or TASK).split(",") if t.strip()]
    if len(tasks) > len(ids):
        raise SystemExit(f"{len(tasks)} tasks for {len(ids)} simulators: a simulator works on one task")
    env = dict(kv.split("=", 1) for kv in a.host_env) if a.host_env else plan.get("host_env")
    if "host_env" not in plan:
        env = with_settings(env) or None
    robots = BB.asked(getattr(a, "bodies", None) or os.environ.get("RL_BODIES")) or plan.get("bodies") or {}
    starts, i, k = {}, 0, 0
    for task in dict.fromkeys(tasks):
        w = tasks.count(task)
        mine, k = ids[len(ids) * k // len(tasks):len(ids) * (k + w) // len(tasks)], k + w
        for body, ours in BB.shared(mine, robots):                   # the tries of a verb that are compared are one robot's (no bodies asked for: once, all of them)
            n = max(1, min(len(ours), round((a.starts or len(ids)) * w / len(tasks) * (len(ours) / len(mine)))))
            first = [x for x, _ in stretches(verb_list(task, verbs_file(task, env)), n)] if task in VERBS else [1 + round(j * a.verbs / n) for j in range(n)]
            first[0], n = 1, len(first)
            for j, s in enumerate(ours):                             # neighbours on different cards, the same start on different cards
                plan["slots"][str(s)] = {"card": cards[i % len(cards)], "port": PORT0 + s, "start_verb": first[(j // max(1, len(ours) // n)) % n],
                                         **({"driver": {"task": task}} if len(tasks) > 1 else {}), **({"body": body} if body else {})}
                i += 1
            starts[BB.book(task, "" if not robots or body == BB.own(robots) else body)] = first
    if robots:
        plan.update(bodies=robots, body=BB.own(robots))
    a.task = tasks[0] if a.task else None
    drv = {k: getattr(a, k) for k in ("task", "on_fail", "model", "turns", "verb_calls", "verb_wall_s", "reply_tokens", "doable", "hand_over") if getattr(a, k) is not None}
    plan["driver"] = {k: v for k, v in dict(plan.get("driver") or {}, **drv, tasks=",".join(tasks)).items() if k != "tasks" or len(tasks) > 1}
    if a.policy:
        plan["policy"] = a.policy.split(",")
    if os.environ.get("RL_MODEL"):
        plan["model"] = os.environ["RL_MODEL"]
    told = {k: os.environ[k] for k in DRIVER_OWN if os.environ.get(k)}      # turns by verb class, older turns whole or cut, lines before the code (rua/host2/step_session.py)
    if told:
        plan["driver"]["env"] = dict(plan["driver"].get("env") or {}, **told)
    if a.vision:
        plan["vision"] = dict(kv.split("=", 1) for kv in a.vision.split(","))
    if env:
        plan["host_env"] = env
    write(R / "fleet.json", plan)
    print(json.dumps({"run": str(R), "simulators": len(plan["slots"]), "cards": cards, "starts": starts if len(tasks) > 1 else starts[tasks[0]], "driver": dict(DRIVER, **plan["driver"])}))


LISTS_OWN = ("HOST2_ROOM_INVENTORY", "HOST2_HAND_PARTS", "HOST2_PARTS_TOLD", "HOST2_RIGHT_LEAF", "HOST2_GC_SAMPLER", "HOST2_COVER_REPAIR", "HOST2_PARR_VENT", "HOST2_XRD_DOOR", "HOST2_DR6000_WIDE", "HOST2_TURBISCAN_MOUTH", "HOST2_UNCAP_SPILL", "HOST2_RECAP_SPILL", "HOST2_IKA_KNOBS", "HOST2_ATR_SAMPLE")


def cmd_slot_env(a):
    """12-23: the simulators of --slots, and their drivers, get --host-env over the plan's own settings (nothing named: back to the plan's), the others stay as they are.
    So half of a training can go back to the old value of a group of settings and be compared with the other half in the same round, with the same policy (next/culprit.py).  It holds from a simulator's next start:
    `down --slots ..` ends them, the run's keeper starts them again.  A setting that belongs to a verb list is refused: its verbs would be booked under other numbers."""
    R = root(a)
    env = dict(kv.split("=", 1) for kv in a.host_env or [])
    if set(env) & set(LISTS_OWN):
        raise SystemExit(f"{sorted(set(env) & set(LISTS_OWN))}: belongs to the verb lists, the whole lab has to change (a new plan)")
    lock = locked(R, 120)                                                              # not while the keeper reads the plan and starts simulators by it
    if lock is None:
        raise SystemExit("the plan is in use (an ensure runs): ask again")
    plan = book(R)
    ids = [str(s) for s in slots_of(a.slots)] if a.slots else []
    if not ids or [s for s in ids if s not in (plan.get("slots") or {})]:
        raise SystemExit("--slots: simulators of this plan")
    for s in ids:
        plan["slots"][s].pop("env", None)
        if env:
            plan["slots"][s]["env"] = env
    write(R / "fleet.json", plan)
    print(json.dumps({"run": str(R), "slots": [int(s) for s in ids], "env": env, "holds": "from their next start"}))


def cmd_ensure(a):
    R = root(a)
    lock = locked(R)
    if lock is None:
        print(json.dumps({"busy": True, "why": "another fleet command runs on this folder"}))
        return 0
    plan, t0 = book(R), time.time()
    slots = {int(s): v for s, v in (plan.get("slots") or {}).items()}
    of = {"of": Path(a.of).resolve()} if a.of else {}                            # an exam: the run whose simulators its plan stands on, named by who starts it
    done = {"hosts_started": [], "hosts_restarted": [], "hosts_failed": [], "drivers_started": [], "drivers_restarted": [], "hung": {}, "silent": []}
    lim = dict(HANG, **(plan.get("hang") or {}))
    want_drivers = plan.get("driver") is not None and not a.hosts_only and read(R / "gate" / "gate.json").get("state") != "stop"
    env = plan.get("host_env") or {}
    pics = eyes_up(R, plan)
    if pics:
        done["eyes"] = pics

    def one(s):
        """One simulator and its driver put right (its card's lane)."""
        v = slots[s]
        if a.owner:
            CORES.keep(R / "hosts" / f"slot{s}", s, a.owner)                     # its cores stay its own while the run's process (the loop, the exam) lives
        prog = read(driver_dir(R, s) / "progress.json")
        st, _h = host_state(R, s, **of)
        if st == "silent" and not silent_too_long(R, s, prog, lim):          # starting, loading or busy: the next pass looks again (nobody waits here)
            done["silent"].append(s)
            return
        if st == "ok":
            (R / "hosts" / f"slot{s}" / "silent.json").unlink(missing_ok=True)
        stuck = (hung(plan, prog) or quiet(R, s, prog, lim)) if st == "ok" and driver_pid(R, s) else ""
        if stuck:
            done["hung"][s] = stuck
        if st != "ok" or stuck or s in lost:                                 # lost: its driver books an infrastructure failure and opens the task again at the same verb
            driver_down(R, s) if stuck else None
            if st == "silent" or stuck or s in lost:
                whose = not_ours(host_down(R, s, **of))
                if whose:                                                    # slots are numbers: another folder's simulator stands there and keeps standing (its driver, which is ours, starts again in the next pass)
                    done["hosts_failed"].append(s)
                    done.setdefault("why", {})[s] = f"the simulator there was started for {whose} and is left alone" + ("" if of else f"; an exam of that run says so: --of {whose}")
                    return
            else:
                exiting(R, s)
            was = (R / "hosts" / f"slot{s}" / "host.log").is_file()
            task = {**DRIVER, **(plan.get("driver") or {}), **(v.get("driver") or {})}["task"]
            if not host_up(R, s, v["card"], {**lab_env(task), **env, **BB.host_env(v.get("body")), **(v.get("env") or {})}, **({"again": True} if was else {}), **({"body": v["body"]} if v.get("body") else {}), **of):
                done["hosts_failed"].append(s)
                done.setdefault("why", {})[s] = start_error(R, s)
                return
            done["hosts_restarted" if was else "hosts_started"].append(s)
        if s in foreign and driver_pid(R, s) is None:                       # no driver of ours on it: it would close the episode that is open there
            return
        if want_drivers and driver_pid(R, s) is None and prog.get("state") != "done":
            was = (driver_dir(R, s) / "driver.pid").is_file()
            its = health(PORT0 + s)
            why = other_lab({**DRIVER, **(plan.get("driver") or {}), **(v.get("driver") or {})}["task"], env, its) or BB.another_robot(v.get("body"), its)
            if why:
                done.setdefault("other_lab", {})[s] = why
                if not (R / "ALERT").is_file():
                    (R / "ALERT").write_text(f"{time.strftime('%m-%d %H:%M:%S')} fleet: slot {s}: {why}\n")
                return
            driver_up(R, s, v, plan)
            done["drivers_restarted" if was else "drivers_started"].append(s)

    # the living ones first (seconds: only a missing driver is started), then the rest, per card so many at a time
    up = [s for s in slots if host_state(R, s, **of)[0] == "ok"]
    if a_few := others(R, up, **of):
        done["not_ours"] = a_few
        whose, ss = next(iter(a_few.items()))
        done["not_ours_why"] = f"slots {','.join(map(str, ss))}: their simulators were started for {whose}: no driver of {R} is started on them" + ("" if of else f" (an exam of that run says so: --of {whose})")
        if not (R / "ALERT").is_file():
            (R / "ALERT").write_text(f"{time.strftime('%m-%d %H:%M:%S')} fleet: {done['not_ours_why']}\n")
    foreign = {s for ss in a_few.values() for s in ss}
    lost = {s: n for s in up if (n := contacts_lost(R, s))}
    if lost:
        done["contacts_lost"] = lost
    prog_of = lambda s: read(driver_dir(R, s) / "progress.json")
    ok = [s for s in up if s not in lost and not (driver_pid(R, s) and (hung(plan, prog_of(s)) or quiet(R, s, prog_of(s), lim)))]
    for s in ok:
        one(s)
    lanes = {}
    for s in sorted(set(slots) - set(ok)):
        lanes.setdefault(slots[s]["card"], []).append(s)

    def lane(ss):
        with ThreadPoolExecutor(max(1, a.per_card)) as ex:
            list(ex.map(one, ss))
    with ThreadPoolExecutor(max(1, len(lanes))) as ex:
        list(ex.map(lane, lanes.values()))
    print(json.dumps(dict(done, planned=len(slots), alive=sum(1 for s in slots if health(PORT0 + s)), drivers=sum(1 for s in slots if driver_pid(R, s)),
                          wall_s=round(time.time() - t0, 1))))
    lock.close()
    return 1 if done["hosts_failed"] or done.get("other_lab") or foreign else 0


def cmd_status(a):
    R = root(a)
    plan, now = book(R), time.time()
    g = read(R / "gate" / "gate.json")
    rows = []
    for s, v in sorted((plan.get("slots") or {}).items(), key=lambda kv: int(kv[0])):
        st, h = host_state(R, int(s))
        p = read(driver_dir(R, int(s)) / "progress.json")
        pid = driver_pid(R, int(s))
        rows.append({"slot": int(s), "card": v["card"], **({"body": v["body"]} if v.get("body") else {}), "host": st, "ep": (h or {}).get("ep"), "driver": pid, "state": p.get("state"), "round": p.get("round"),
                     "verbs": p.get("verbs_in_round"), "assisted": p.get("assisted_in_round"), "total": p.get("verbs_total"), "episode": p.get("episode"),
                     "key": p.get("key"), "age_s": None if not p.get("t") else round(now - p["t"]), "hung": hung(plan, p, now) if pid else ""})
    if a.json:
        print(json.dumps({"gate": g, "rows": rows}))
        return 0
    n = lambda f: sum(1 for r in rows if f(r))
    print(f"gate round {g.get('round')} quota {g.get('quota_verbs')} {g.get('state')} | hosts ok {n(lambda r: r['host'] == 'ok')}/{len(rows)} | drivers {n(lambda r: r['driver'])} | "
          f"waiting {n(lambda r: r['state'] == 'waiting' and r['round'] in (g.get('round'), (g.get('round') or 0) + 1))} ahead {n(lambda r: r['round'] == (g.get('round') or 0) + 1)} running {n(lambda r: r['state'] == 'running')} opening {n(lambda r: r['state'] == 'opening')}")
    for r in rows:
        print(f"slot {r['slot']:>2} card {r['card']} host {r['host']:<6} driver {'up' if r['driver'] else '--'} {str(r['state']):<8} round {r['round']} verbs {r['verbs']} "
              f"(+{r['assisted']} assisted) total {r['total']} ep {r['episode']} {r['age_s']} s ago | {r['body'] + ' | ' if r.get('body') else ''}{str(r['key'] or '')[:70]}{'  HUNG: ' + r['hung'] if r['hung'] else ''}")
    return 0


def cmd_whose(a):
    """Are the simulators on this run's slots its own?  One line when not; exit code 4: half of them or more are another folder's, 3: some."""
    R = root(a)
    ids = slots_of(a.slots) if a.slots else [int(s) for s in book(R).get("slots") or {}]
    o = others(R, ids, **({"of": Path(a.of).resolve()} if a.of else {}))
    if not o:
        return 0
    n = sum(map(len, o.values()))
    print(f"{n} of its {len(ids)} slots hold simulators that were started for another folder (" + "; ".join(f"{','.join(map(str, ss))}: {whose}" for whose, ss in o.items()) + ")")
    return 4 if 2 * n >= len(ids) else 3


def cmd_down(a):
    R = root(a)
    lock = locked(R, wait_s=30.0)
    if lock is None:
        print("another fleet command runs on this folder (fleet.lock): not stopped")
        return 1
    plan = book(R)
    ids = slots_of(a.slots) if a.slots else [int(s) for s in plan.get("slots") or {}]
    t0 = time.time()
    with ThreadPoolExecutor(max(1, a.batch)) as ex:
        drv = list(ex.map(lambda s: driver_down(R, s), ids))
        of = {"of": Path(a.of).resolve()} if a.of else {}
        out = [] if a.drivers_only else list(ex.map(lambda s: host_down(R, s, **of), ids))
        [CORES.drop(R / "hosts" / f"slot{s}") for s in ids if not a.drivers_only]
        closed = list(ex.map(free_host, [s for s, d in zip(ids, drv) if d])) if a.drivers_only else []
    if a.drivers_only:
        print(json.dumps({"drivers_stopped": sum(map(bool, drv)), "episodes_closed": sum(closed), "wall_s": round(time.time() - t0, 1)}))
        lock.close()
        return 0
    if a.slots and plan.get("slots") and not a.keep_plan:
        for s in ids:
            plan["slots"].pop(str(s), None)
        write(R / "fleet.json", plan)
    others = {}                                                                        # slots are numbers that all runs share: what was started for another folder stands on
    for s, said in zip(ids, out):
        if not_ours(said):
            others.setdefault(not_ours(said), []).append(s)
    for whose, ss in others.items():
        print(f"LEFT ALONE: slots {','.join(map(str, ss))}: their simulators were started for {whose}, not for {R}")
    left = [s for s in ids if s not in sum(others.values(), []) and health(PORT0 + s, 2)]
    print(json.dumps({"stopped": len(ids) - len(left) - sum(map(len, others.values())), "still_up": left, **({"left_alone": others} if others else {}), "drivers_stopped": sum(map(bool, drv)), "wall_s": round(time.time() - t0, 1),
                      "last": out[-1] if out else None}))
    lock.close()
    return 1 if left else 0


def cmd_up(a):
    R = root(a)
    lock = locked(R)
    if lock is None:
        print("another fleet command runs on this folder (fleet.lock): nothing started")
        return 1
    plan = book(R) or {"slots": {}, "driver": None}
    todo = [s for s in slots_of(a.slots) if health(PORT0 + s) is None]
    for s in todo:
        plan["slots"][str(s)] = {"card": a.card, "port": PORT0 + s}
    write(R / "fleet.json", plan)
    with ThreadPoolExecutor(max(1, a.batch)) as ex:
        for s, ok in zip(todo, ex.map(lambda s: host_up(R, s, a.card), todo)):
            print(f"slot {s} card {a.card} port {PORT0 + s}: {'up' if ok else 'FAILED'}", flush=True)
    lock.close()
    return 0


def cmd_list(a):
    pol, out = (a.policy or "http://127.0.0.1:18980/v1").split(","), []
    vis = dict(kv.split("=", 1) for kv in a.vision.split(",")) if a.vision else {}
    for s, h in sorted((book(root(a)).get("slots") or {}).items(), key=lambda kv: int(kv[0])):
        hl = health(h["port"])
        if hl is None or (a.idle and hl.get("busy")):
            continue
        out.append({"slot": int(s), "card": h["card"], "port": h["port"], "policy": pol[len(out) % len(pol)], "vision": vis.get(str(h["card"]))})
    print(json.dumps(out, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plan", "ensure", "status", "whose", "down", "up", "list", "slot_env"))
    ap.add_argument("--run", help="the run folder (default: env RL_ROOT)")
    ap.add_argument("--slots")
    ap.add_argument("--card", type=int)
    ap.add_argument("--cards")
    ap.add_argument("--batch", type=int, default=12, help="down / up: so many at a time")
    ap.add_argument("--per-card", type=int, default=1, help="ensure: simulators started at a time on one card")
    ap.add_argument("--hosts-only", action="store_true")
    ap.add_argument("--owner", type=int, help="ensure: the process whose life is the run's (loop.py, evaluate.py): while it lives nobody else gets the cores of the run's simulators, also while one of them is down")
    ap.add_argument("--drivers-only", action="store_true", help="down: the simulators stay up")
    ap.add_argument("--of", help="ensure, down: also the simulators started for this other run folder are used and may be ended (an exam names the run it examines); without it only those started for --run, the others get no driver, are left alone and named")
    ap.add_argument("--keep-plan", action="store_true")
    ap.add_argument("--policy")
    ap.add_argument("--vision", default="")
    ap.add_argument("--idle", action="store_true", help="list: leave out hosts with an open episode")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--starts", type=int, help="plan: distinct places of the task's verb list the simulators start at")
    ap.add_argument("--verbs", type=int, default=407, help="plan: how many verbs the task has, when its list is not written down (VERBS)")
    ap.add_argument("--bodies", help="plan: the robots and their shares of every task's simulators, e.g. unitree_g1d_dex3=3,unitree_h2plus=1 (default: env RL_BODIES; not set: all are RL_BODY; bodybook.py)")
    ap.add_argument("--host-env", action="append", help="plan: VAR=VALUE for the simulators and their drivers (repeat)")
    for k, t in (("task", str), ("model", str), ("turns", int), ("verb-calls", int), ("verb-wall-s", int), ("reply-tokens", int), ("doable", str)):
        ap.add_argument(f"--{k}", type=t)
    ap.add_argument("--on-fail", choices=("refuse", "stop", "assist"))
    ap.add_argument("--hand-over", choices=("on", "off"), help="plan: after a failed pick the helper puts the item into the robot's hand (default on)")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "ensure": cmd_ensure, "status": cmd_status, "whose": cmd_whose, "down": cmd_down, "up": cmd_up, "list": cmd_list, "slot_env": cmd_slot_env}[a.mode](a) or 0


if __name__ == "__main__":
    sys.exit(main())
