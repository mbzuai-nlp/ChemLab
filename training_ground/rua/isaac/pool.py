"""RUA Isaac host pool: k embodied hosts on distinct guard slots / ports, spread over the cards, CPU-pinned, and a job queue
"reset to step task X (replay or snapshot) then run an episode" served by whichever host is free.  Stdlib only (harness venv or any
python 3).

    pool = Pool(k=8, out_dir=RESULTS / "1207_1500" / "pool8")        # slots 2..9, owner POOL, ports 19102..
    pool.start()                                                      # parallel starts through rua/isaac/pool_host.sh (guard only)
    rows = pool.run_jobs([{"step_task": "l4_acid_assay_ph_1/4/place", "snapshot": "use", "policy": "gold"}, ...])
    pool.stop()                                                       # guard stop of each own slot (owner POOL)

Rules kept: hosts start ONLY through rua/isaac_guard.sh (pool_host.sh: WATCHDOG_OFF wait as the round start scripts, guard retries);
slot 1 is never used or stopped; one card per host (RUA_GUARD_GPU -> the guard's RH_GPU -> CUDA_VISIBLE_DEVICES); before each start and
every POLL_S while running, nvidia-smi is read and any compute process that is not ours (not a guard-recorded host of any slot, not a
RUA server recorded in a pid file, or another user's) stops every pool host (`ForeignGPUProcess`).  A host whose /rua/health does not
answer after an infrastructure error is stopped through the guard and started again (HostKeeper style, <= MAX_RESTARTS per host);
the job then runs again from its reset (<= MAX_RERUNS).  Train steps only (`rua.splits.assert_train` + the round's test list).

Policies (scripted, no model): 'done' (immediate done), 'gold' (/rua/gold_call: the gold's own call n, then the final read-out),
'hold' (hold `hold_steps` env steps, then done: a pure physics-speed probe).
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
GUARD = REPO / "rua" / "isaac_guard.sh"
POOL_HOST = REPO / "rua" / "isaac" / "pool_host.sh"
GUARD_DIR = WH.SLOTS      # as rua/isaac_guard.sh
PORT_BASE = 19100                      # host of slot s listens on PORT_BASE + s
CARDS = tuple(range(8))
PHYS, HT = 96, 96                      # 2 x 48 physical cores, siblings c + 96; NUMA node 0 = cores 0-47 (+96-143)
POLL_S = 30.0
MAX_RESTARTS = 3
MAX_RERUNS = 2
R2 = WH.TRACES      # traces + checkpoint runs of rounds 2-4 (start_host.sh)
OWN_PIDFILES = ("rua/results/*/qwen/server.pid", "rua/perception/h200/run/server.pid",
                "rua/results/perception_h200/run/server.pid")   # 12-07: serve.sh writes its pid file under RUA_PERC_RUN (default)

OWN_JOBS = WH.CACHE / "own_jobs.tsv"     # 12-14: registered jobs of ours outside the guard (own_jobs())
OWN_JOB_PREFIX = str(WH.CACHE / "own_jobs") + "/"
REGISTER_GRACE_S = 60.0
_UNREGISTERED: dict = {}               # (pid, start time) -> when this process first saw it without a registry line


class ForeignGPUProcess(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ CPU pinning (gpu/pin_slot.sh scheme)
def core_slot(i: int, pin_cores: int = 2) -> tuple:
    """Pool host i -> (cpu list, numa node): pin_cores physical cores + their HT siblings, slots alternating node 0 / node 1 (as
    pin_slot.sh 'order'), counted from the top of each node so the low cores (system, unpinned processes) are the last used.
    pin_cores=1 (RUA_PIN_CORES=1; 96 slots): slot i < 48 gets the UPPER core of the pair the 2-core layout gives slot i (a
    subset of it, so 1- and 2-core hosts of the same slot never overlap), slots 48..95 the lower cores of the pairs of slots 0..47."""
    if pin_cores == 1:
        if not 0 <= i < 96:
            raise ValueError(f"no core slot {i} at 1 core per host (max 96)")
        hi_pair, lower = (i, 0) if i < 48 else (i - 48, 1)
        node = hi_pair % 2
        top = 47 if node == 0 else 95
        core = top - (hi_pair // 2) * 2 - lower
        return f"{core},{core + HT}", node
    half = 48 // pin_cores
    node = i % 2
    j = i // 2
    if j >= half:
        raise ValueError(f"no core slot {i} at {pin_cores} cores per host (max {2 * half})")
    top = 47 if node == 0 else 95
    hi = top - j * pin_cores
    cores = list(range(hi - pin_cores + 1, hi + 1))
    cpus = ",".join(f"{c},{c + HT}" for c in cores)
    return cpus, node


PIN_DIR = WH.CACHE / "pins"   # shared with the L6 launcher run.sh (pick.lock, cpus.*)
PIN_KEEP = PIN_DIR / "isolate.keep"   # slots under timing
EFFORT_DIR = WH.CACHE / "effort"   # pools of this effort: 1 core per host by default
PIN_WAIT_S = 30.0                     # no free place: wait this long and look again (the start waits; it is not a failed job)
PIN_MAX_CPUS = 16                     # a process whose affinity has at most this many cpus counts as pinned (run.sh's rule)


def _all_pids() -> list:
    return [p for p in os.listdir("/proc") if p.isdigit()]


def _pinned_cores() -> set:
    """Physical cores (0..95) held now: every pinned process (any user; affinity <= PIN_MAX_CPUS cpus, siblings folded), every
    reservation file PIN_DIR/cpus.* (L6 runs and our own starting hosts).  Our own reservations of a dead pool are dropped."""
    used = set()
    for p in _all_pids():
        try:
            if not Path(f"/proc/{p}/cmdline").read_bytes():
                continue
            a = os.sched_getaffinity(int(p))
        except OSError:
            continue
        if len(a) <= PIN_MAX_CPUS:
            used |= {c % HT for c in a}
    for f in PIN_DIR.glob("cpus.*"):
        n = f.name.split(".")
        if len(n) >= 4 and n[1] == "pool" and n[2].isdigit() and not os.path.exists(f"/proc/{n[2]}"):
            try:
                f.unlink()                    # cpus.pool.<pool pid>.<slot>: that pool process is gone
            except OSError:
                pass
            continue
        try:
            used |= {int(x) % HT for x in f.read_text().split(",") if x.strip()}
        except (OSError, ValueError):
            continue
    return used


class NoFreeCores(RuntimeError):
    pass


def _kept_slots() -> set:
    try:
        return set(PIN_KEEP.read_text().split())
    except OSError:
        return set()


def known_layout() -> bool:
    """Is this the machine core_slot's table is for: 96 cores in two sockets, thread c + 96 on the core of c, even and odd halves on nodes 0 and 1?"""
    try:
        return (os.cpu_count() == PHYS + HT and Path("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").read_text().strip() == f"0,{HT}"
                and Path("/sys/devices/system/node/node1/cpulist").read_text().startswith("48-95"))
    except OSError:
        return False


def pick_cores(pref: int, pin_cores: int, slot: int, prefer_node: int | None = None):
    """12-15 (21 of 42 simulators shared cores because each pool pinned host i + its own offset): the first core slot, from
    `pref` on in core_slot order, none of whose physical cores a running simulator, an L6 run or a starting host holds.  Chosen under
    PIN_DIR/pick.lock (the L6 launcher's lock) and reserved there as cpus.pool.<this pid>.<slot> until the host is up (release_cores).
    Nothing else running -> pref itself, i.e. the old layout.  No free pair (2 cores asked) -> one free physical core; none at all
    -> RuntimeError (the host is not started on shared cores).  -> (cpus, node, reservation file).
    12-16 (perf: hosts on NUMA node 1 run 15-20 % slower, foreign load there): prefer_node=N (the effort's pools: 0) looks
    at the places of node N first, in the same order and with the same fallbacks, and at the other node only when N has no free place."""
    import fcntl
    if not known_layout():
        raise NoFreeCores("the table of processors (core_slot) is not for this machine: simulators are not held on cores")
    n = 96 if pin_cores == 1 else 2 * (48 // pin_cores)
    PIN_DIR.mkdir(parents=True, exist_ok=True)
    with open(PIN_DIR / "pick.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            used = _pinned_cores()
            # 2 cores asked and no free pair: one free physical core (as fix/tools/isolate.py), the 1-core places from pref on;
            # not for a slot under timing (isolate.keep): it waits for the size it asked for
            keep = str(slot) in _kept_slots()
            passes = ((pin_cores, n, pref),) + (((1, 96, pref),) if pin_cores > 1 and not keep else ())
            nodes = (None,) if prefer_node is None else (prefer_node, 1 - prefer_node)
            for want in nodes:
              for pc, n_pc, start in passes:
                for k in range(n_pc):
                    cpus, node = core_slot((start + k) % n_pc, pc)
                    if want is not None and node != want:
                        continue
                    phys = {int(c) % HT for c in cpus.split(",")}
                    if not phys & used:
                        resv = PIN_DIR / f"cpus.pool.{os.getpid()}.{slot}"
                        resv.write_text(cpus)
                        return cpus, node, resv
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    raise NoFreeCores(f"no free physical core for slot {slot}: every core is held by a pinned simulator or a reservation")


def release_cores(resv) -> None:
    try:
        Path(resv).unlink()
    except (OSError, TypeError):
        pass


# ------------------------------------------------------------------------------------------------ process / GPU facts
def _children(pid: int) -> list:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        try:
            with open(f"/proc/{p}/task/{p}/children") as f:
                kids = [int(x) for x in f.read().split()]
        except OSError:
            kids = []
        out += kids
        todo += kids
    return out


def _ppid(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def _uid(pid: int) -> int | None:
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return None


def _start_ticks(pid: int) -> int | None:
    """Process start time, field 22 of /proc/<pid>/stat (clock ticks since boot): with the pid it names one process for good."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return int(f.read().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _under_prefix(pid: int) -> bool:
    """Our uid, and an argument of its command line is a path under OWN_JOB_PREFIX."""
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return False
    return _uid(pid) == os.getuid() and any(a.startswith(OWN_JOB_PREFIX) and ".." not in a for a in argv)


def own_jobs() -> set:
    """Pids registered in OWN_JOBS, one tab-separated line per job: pid, start time (_start_ticks), owner,
    card, path prefix.  A line counts only if the prefix is exactly OWN_JOB_PREFIX, the process is alive with that start time, has our
    uid and runs a path under the prefix; every other line is ignored, so its process stays foreign."""
    out = set()
    try:
        lines = OWN_JOBS.read_text().splitlines()
    except OSError:
        return out
    for ln in lines:
        c = [x.strip() for x in ln.split("\t")]
        if len(c) != 5 or not c[0].isdigit() or not c[1].isdigit() or c[4] != OWN_JOB_PREFIX:
            continue
        pid = int(c[0])
        if pid > 1 and _start_ticks(pid) == int(c[1]) and _under_prefix(pid):
            out.add(pid)
    return out


def _time_to_register(pid: int) -> bool:
    """An unregistered job under the prefix gets REGISTER_GRACE_S from when it was first seen, once; then it is foreign."""
    st = _start_ticks(pid)
    if st is None or not _under_prefix(pid):
        return False
    now = time.time()
    return now - _UNREGISTERED.setdefault((pid, st), now) < REGISTER_GRACE_S


HOST_START_GRACE_S = 60.0
_HOST_STARTING: dict = {}              # (pid, start time) -> when this process first saw it as an unrecorded Isaac host start of ours
L6_RUN_SH = str(WH.ROOMS) + "/"


def _argv(pid: int) -> list:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return []


def _is_host_start(pid: int) -> bool:
    """12-15 21:50 (cert2's hosts stopped by our own starting host 3825676): our uid, and the process or one of its 3 nearest ancestors
    (all our uid) has run_frozen.py or an l6 .../run.sh as an argument of its command line.  Nothing else of our uid qualifies."""
    me, p = os.getuid(), pid
    for _ in range(4):
        if p is None or p <= 1 or _uid(p) != me:
            return False
        for a in _argv(p):
            n = os.path.normpath(a) if a.startswith("/") else ""
            if os.path.basename(a) == "run_frozen.py" or (n.startswith(L6_RUN_SH) and n.endswith("/run.sh")):
                return True
        p = _ppid(p)
    return False


def _host_still_starting(pid: int) -> bool:
    """An Isaac host start of ours without a guard record yet is looked at again: it counts as foreign only once HOST_START_GRACE_S
    have passed since it was first seen (by then the guard has recorded it, or it is foreign)."""
    st = _start_ticks(pid)
    if st is None or not _is_host_start(pid):
        return False
    now = time.time()
    return now - _HOST_STARTING.setdefault((pid, st), now) < HOST_START_GRACE_S


def guard_hosts() -> dict:
    """{slot: host.json dict} of every guard slot with a record (slot 1 = GUARD_DIR itself)."""
    out = {}
    for f in [GUARD_DIR / "host.json"] + sorted(GUARD_DIR.glob("slot*/host.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        s = 1 if f.parent == GUARD_DIR else int(f.parent.name[4:])
        out[s] = d
    return out


def own_roots() -> set:
    pids = set()
    for d in guard_hosts().values():
        for k in ("host_pid", "holder_pid"):
            if d.get(k):
                pids.add(int(d[k]))
    for pat in OWN_PIDFILES:
        for f in REPO.glob(pat):
            try:
                pids.add(int(f.read_text().strip()))
            except (OSError, ValueError):
                pass
    return pids | own_jobs()


SMI_CACHED = REPO / "rua" / "smi_cached.sh"


def _smi(args: list, timeout: float = 60) -> str:
    """stdout of `nvidia-smi ARGS`: through the shared <=10 s cache rua/smi_cached.sh (one real call under flock,
    the others wait for it); if the helper fails, nvidia-smi itself, as before.  Decisions stay with the callers."""
    try:
        r = subprocess.run(["bash", str(SMI_CACHED), *args], capture_output=True, text=True, timeout=timeout + 130)
        if r.returncode == 0:
            return r.stdout
    except (OSError, subprocess.SubprocessError):
        pass
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout).stdout


def gpu_apps() -> list:
    """[(pid, card, used_mib)] of every compute process on the cards."""
    q = _smi(["--query-gpu=index,uuid", "--format=csv,noheader"])
    card = {}
    for ln in q.splitlines():
        if "," in ln:
            i, u = [x.strip() for x in ln.split(",", 1)]
            card[u] = int(i)
    a = _smi(["--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"])
    out = []
    for ln in a.splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                out.append((int(parts[0]), card.get(parts[1]), float(parts[2])))
            except ValueError:
                pass
    return out


def _foreign_now(cards=None) -> list:
    """One look (foreign_gpu_procs decides).  Compute processes that are not ours: another user's, or not descended from a guard host / a RUA server pid file.

    Only the cards RUA may use now are looked at (rua/gpu_policy.sh; `cards` overrides): the other cards are not ours, what runs
    there is none of the pool's business (12-08: another user's job on card 0 stopped a pool that only used cards 4-7).
    One of our own processes that is exiting (own uid, empty cmdline) is not counted: a restart removes the guard record a moment
    before the process is gone (12-08 00:15 false alarm)."""
    watch = set(allowed_cards() if cards is None else cards)
    # 12-15 22:23 (an earlier check KF65 lanes stopped): the records are read AFTER the driver list.  nvidia-smi took 60-80 s under load, and
    # records read before it missed hosts recorded meanwhile (slots 32/34/41, recorded 1-2 s after the read) -> false "foreign".
    apps = gpu_apps()
    roots, me = own_roots(), os.getuid()
    bad = []
    for pid, card, mib in apps:
        if card is not None and card not in watch:
            continue
        p, ours = pid, False
        for _ in range(64):
            if p is None or p <= 1:
                break
            if p in roots:
                ours = True
                break
            p = _ppid(p)
        if not ours or _uid(pid) not in (me, None):
            try:
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:200]
            except OSError:
                cmd = "?"
            if _uid(pid) == me and not cmd.strip():
                continue
            if _time_to_register(pid):
                continue
            if _host_still_starting(pid):
                continue
            bad.append({"pid": pid, "card": card, "mib": mib, "uid": _uid(pid), "cmd": cmd})
    return bad


GONE_RECHECK_S = (5.0, 10.0, 20.0)     # seconds after the first look
GONE_LOG = OWN_JOBS.parent / "gone_gpu_procs.log"


def foreign_gpu_procs(cards=None) -> list:
    """Foreign compute processes on our cards (_foreign_now); any of them stops the pool.

    A process that has just exited can still be in the driver's list when its /proc entry is gone (12-15 03:08: an l6 run that was killed
    stopped the pool).  Only such an entry (no /proc/<pid>) is looked at again after 5, 10 and 20 s: gone from the list = no
    stop, one log line; still there after 20 s = foreign (it may live in another pid namespace).  A foreign process with a /proc entry is
    returned at once, at the first look and at every later one."""
    bad = _foreign_now(cards)
    if not bad or any(os.path.exists(f"/proc/{b['pid']}") for b in bad):
        return bad
    first, t = bad, 0.0
    for at in GONE_RECHECK_S:
        time.sleep(at - t)
        t = at
        bad = _foreign_now(cards)
        if not bad or any(os.path.exists(f"/proc/{b['pid']}") for b in bad):
            break
    left = {b["pid"] for b in bad}
    for b in first:
        ln = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} pid {b['pid']} card {b['card']} {b['mib']} MiB without /proc entry: " + (
            f"still on the card after {t:.0f} s, foreign" if b["pid"] in left else f"gone from the card within {t:.0f} s, no stop")
        print("[pool] " + ln, file=sys.stderr, flush=True)
        try:
            with open(GONE_LOG, "a") as f:
                f.write(ln + "\n")
        except OSError:
            pass
    return bad


def proc_stats(pid: int) -> dict:
    """RSS (MiB) and CPU seconds of a host process and its children."""
    rss, cpu = 0.0, 0.0
    tck = os.sysconf("SC_CLK_TCK")
    for p in [pid] + _children(pid):
        try:
            for ln in open(f"/proc/{p}/status"):
                if ln.startswith("VmRSS:"):
                    rss += float(ln.split()[1]) / 1024.0
            f = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
            cpu += (int(f[11]) + int(f[12])) / tck
        except (OSError, ValueError, IndexError):
            continue
    return {"rss_mib": round(rss, 1), "cpu_s": round(cpu, 2)}


def meminfo() -> dict:
    d = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":", 1)
        d[k] = float(v.split()[0]) / 1024.0 / 1024.0
    return {"total_gib": round(d["MemTotal"], 1), "available_gib": round(d["MemAvailable"], 1)}


# ------------------------------------------------------------------------------------------------ HTTP
class HostCallError(RuntimeError):
    def __init__(self, status, code, message):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message


def call(url: str, route: str, body: dict | None = None, timeout: float = 3600.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + route, data=data, headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        try:
            d = json.loads(exc.read().decode() or "{}")
        except ValueError:
            d = {}
        raise HostCallError(exc.code, d.get("error", "HTTP"), str(d.get("message", ""))[:600]) from None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise HostCallError(None, "UNREACHABLE", f"{type(exc).__name__}: {exc}"[:300]) from None


def healthy(url: str, tries: int = 3) -> bool:
    for _ in range(tries):
        try:
            if call(url, "/rua/health", timeout=10).get("ok"):
                return True
        except HostCallError:
            pass
        time.sleep(2)
    return False


# ------------------------------------------------------------------------------------------------ step selection
def test_exclusions() -> set:
    """Step ids and tasks never to touch: the 1206_2200 test.sh steps, the 1206_1600 pick/place test list, every row recorded with
    split test.  Returned as a set of step ids AND task ids (a task with a test step is left out as a whole)."""
    import re

    out = set()
    pat = re.compile(r"l[0-9]_[a-z0-9_]+/[0-9]+/[a-z]+")
    srcs = list((REPO / "rua" / "results" / "1206_1600").glob("*.sh")) + [REPO / "rua" / "results" / "1206_2200" / "test.sh"]
    for f in srcs:
        try:
            out.update(pat.findall(f.read_text()))
        except OSError:
            pass
    try:   # test.sh writes some ids as $B/143/door
        t = (REPO / "rua" / "results" / "1206_2200" / "test.sh").read_text()
        for v, task in (("$B", "l5_photooxygenation_bleached"), ("$P", "l5_photooxygenation")):
            out.update(task + m for m in re.findall(re.escape(v) + r"(/[0-9]+/[a-z]+)", t))
    except OSError:
        pass
    for f in (REPO / "rua" / "results").glob("**/steps.jsonl"):
        try:
            for ln in open(f):
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                if d.get("split") == "test" and d.get("step_task"):
                    out.add(d["step_task"])
        except OSError:
            pass
    out |= {s.split("/")[0] for s in list(out)}
    return out


def assert_train_step(step_id: str, excl: set) -> None:
    import sys

    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from rua import splits as SPL

    if step_id in excl or step_id.split("/")[0] in excl:
        raise ValueError(f"{step_id}: a test step / a task with test steps (never reset in this work)")
    SPL.assert_train(step_id, "train")


# ------------------------------------------------------------------------------------------------ the pool
KEEP_ROOT = WH.STATES / "keep"


def keep_env(env: dict, owner: str, slot: int, effort: bool) -> dict:
    """12-16: pools of the lab-physics effort keep the gold calls' checkpoints by default (rua/isaac/launch.sh
    RUA_CKPT_KEEP): RUA_CKPT_KEEP=1, RUA_CKPT_KEEP_DIR = KEEP_ROOT/<build>/<switches>/<owner>_s<slot>, where <switches> is a short hash
    of EB_PHYS1214 and every EB_PHYS1214_* value (two switch settings never share a directory).  The caller's own values win;
    RUA_CKPT_KEEP=0 = off (e.g. timing).  Never offered for resuming automatically.  RUA's own pools: {} (unchanged)."""
    if not effort or "RUA_CKPT_KEEP" in env and env.get("RUA_CKPT_KEEP") != "1":
        return {}
    if env.get("RUA_CKPT_KEEP_DIR"):
        return {"RUA_CKPT_KEEP": "1"}       # the caller's directory (launch.sh checks it)
    import hashlib
    sw = "\n".join(f"{k}={env[k]}" for k in sorted(env) if k == "EB_PHYS1214" or k.startswith("EB_PHYS1214_"))
    tag = "sw" + hashlib.sha1(sw.encode()).hexdigest()[:8]
    build = re.sub(r"[^A-Za-z0-9_.-]", "_", env.get("RUA_OVERLAY") or "pt1214_c16d_balfront_s1")   # 12-19: launch.sh default
    who = re.sub(r"[^A-Za-z0-9_.-]", "_", str(owner))
    d = KEEP_ROOT / build / tag / f"{who}_s{slot}"
    try:
        d.mkdir(parents=True, exist_ok=True)
        (d.parent / "switches.txt").write_text((sw or "(EB_PHYS1214 unset: the build's defaults)") + "\n")
    except OSError:
        pass
    return {"RUA_CKPT_KEEP": "1", "RUA_CKPT_KEEP_DIR": str(d)}


class Host:
    def __init__(self, slot, port, gpu, cpus, node, run_root):
        self.slot, self.port, self.gpu, self.cpus, self.node = slot, port, gpu, cpus, node
        self.url = f"http://127.0.0.1:{port}"
        self.run_root = Path(run_root)
        self.run_dir = None
        self.pid = None
        self.start_s = None
        self.restarts = 0
        self.ok = False
        self.lock = threading.Lock()

    def tag(self):
        return {"slot": self.slot, "port": self.port, "gpu": self.gpu, "cpus": self.cpus, "node": self.node, "pid": self.pid}


def allowed_cards() -> tuple:
    """The cards RUA may use NOW (rua/gpu_policy.sh, the project's rule by time; 12-07: from 23:59:59 only 4-7).  No readable
    rule -> RuntimeError (nothing is started).  The policy's test variables are dropped so they cannot widen the list."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RUA_GPU_POLICY_")}
    q = subprocess.run(["bash", str(REPO / "rua" / "gpu_policy.sh"), "list"], capture_output=True, text=True, timeout=30, env=env)
    if q.returncode != 0 or not q.stdout.split():
        raise RuntimeError("no card rule readable (rua/gpu_policy.sh): " + q.stderr.strip()[:200])
    return tuple(int(x) for x in q.stdout.split())


def usable_cards(min_free_mib: float = 40960.0, cards=CARDS) -> list:
    """Allowed cards (allowed_cards) with at least min_free_mib free now (the guard's windowed 30 GB test still decides at each
    start, and the guard applies the same allow-list again)."""
    cards = tuple(c for c in cards if c in allowed_cards())
    q = _smi(["--query-gpu=index,memory.free", "--format=csv,noheader,nounits"])
    out = []
    for ln in q.splitlines():
        try:
            i, f = [float(x) for x in ln.split(",")]
        except ValueError:
            continue
        if int(i) in cards and f >= min_free_mib:
            out.append(int(i))
    return out


class Pool:
    def __init__(self, k, *, out_dir, slots=None, cards="auto", pin_cores=None, pin_offset=0, owner="POOL", traces=R2, log=print,
                 env_extra=None, host_args=None):
        effort = str(owner).startswith("PHYS") or str(Path(out_dir).resolve()).startswith(str(EFFORT_DIR) + "/")
        self.effort = effort
        # 12-16: the effort's pools take free cores of NUMA node 0 first (node 1 measured 15-20 % slower); RUA_PIN_NODE=0/1 sets it,
        # RUA_PIN_NODE=none turns it off; RUA's own pools keep the old order unless they set it
        pn = os.environ.get("RUA_PIN_NODE", "0" if effort else "none").strip().lower()
        self.prefer_node = int(pn) if pn in ("0", "1") else None
        if pin_cores is None:               # 12-15: the caller's choice wins; else RUA_PIN_CORES (1 or 2); else the default below
            # 12-15 23:5x (perf: 1 core vs 2 = +0.8 / +1.4 % wall, bit-identical results): pools of the lab-physics repair
            # (owner PHYS*, or out_dir under rua/results/1214_physsweep) get ONE physical core + its sibling; RUA's own pools keep 2
            # until the project decides.
            pin_cores = int(os.environ.get("RUA_PIN_CORES", "") or (1 if effort else 2))
            if pin_cores not in (1, 2):
                raise ValueError(f"RUA_PIN_CORES must be 1 or 2 (got {pin_cores})")
        self.pin_cores = pin_cores
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        slots = list(slots or range(2, 2 + k))
        if 1 in slots:
            raise ValueError("slot 1 is not the pool's")
        self.owner, self.log = owner, log
        self.host_args = [str(x) for x in (host_args or [])]     # 12-09: extra host.py args (e.g. --executor rua --executor_cfg JSON)
        if cards == "auto":
            self.cards = usable_cards()
        else:
            ok = allowed_cards()
            bad = [c for c in cards if int(c) not in ok]
            if bad:
                raise RuntimeError(f"cards {bad} are outside the cards RUA may use now {list(ok)}")
            self.cards = [int(c) for c in cards]
        if not self.cards:
            raise RuntimeError("no allowed card with 40 GB free")
        self.hosts = []
        for i, s in enumerate(slots[:k]):
            cpus, node = core_slot(i + pin_offset, pin_cores) if pin_cores else (None, None)
            self.hosts.append(Host(s, PORT_BASE + s, self.cards[i % len(self.cards)], cpus, node, self.out / "hosts"))
            self.hosts[-1].pin_pref = (i + pin_offset) if pin_cores else None     # 12-15: the place actually used is chosen at start
        self.env = dict(os.environ, RUA_GUARD_OWNER=owner, RH_TRACES=str(traces), RUA_CKPT_RUNS=str(Path(traces) / "ckpt_runs.json"))
        self.env.pop("RUA_GUARD_SLOT", None)
        self.env.update(env_extra or {})
        self.abort = None
        self.stop_ev = threading.Event()
        self.samples = []
        self.events = self.out / "pool_events.jsonl"
        self._mon = None

    # ---------------------------------------------------------------- events
    def event(self, **kw):
        kw = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), **kw)
        with open(self.events, "a") as f:
            f.write(json.dumps(kw, default=str) + "\n")
        self.log(f"[pool {kw['ts'][11:]}] " + " ".join(f"{k}={v}" for k, v in kw.items() if k != "ts")[:400])

    def check_foreign(self):
        bad = foreign_gpu_procs()
        if bad:
            self.abort = f"foreign GPU processes: {bad}"
            self.event(kind="foreign_gpu", procs=bad)
            raise ForeignGPUProcess(self.abort)

    # ---------------------------------------------------------------- start / stop
    def start_one(self, h: Host) -> bool:
        self.check_foreign()
        h.run_dir = h.run_root / f"s{h.slot:02d}_{time.strftime('%H%M%S')}"
        env = dict(self.env)
        resv = None
        if getattr(h, "pin_pref", None) is not None:      # 12-15: free cores of this moment (shared lock with the L6 launcher)
            waited = 0.0
            while True:
                try:
                    h.cpus, h.node, resv = pick_cores(h.pin_pref, self.pin_cores, h.slot, self.prefer_node)
                    break
                except NoFreeCores as exc:              # a wait, not a failed start: look again until a place is free
                    if waited % 600 == 0:
                        self.event(kind="wait_cores", slot=h.slot, waited_s=waited, why=str(exc)[:200])
                    if self.stop_ev.wait(PIN_WAIT_S):
                        raise
                    waited += PIN_WAIT_S
            if waited:
                self.event(kind="cores_free", slot=h.slot, waited_s=waited, cpus=h.cpus)
        if h.cpus:
            env.update(RUA_PIN_CPUS=h.cpus, RUA_PIN_NODE=str(h.node))
        env.update(keep_env(env, self.owner, h.slot, self.effort))
        t0 = time.time()
        try:
            r = subprocess.run(["bash", str(POOL_HOST), str(h.slot), str(h.port), str(h.gpu), str(h.run_dir)] + self.host_args,
                               capture_output=True, text=True,
                               env=env, timeout=3600)
        finally:
            release_cores(resv)                         # up: its own affinity holds the cores now; failed: free again
        h.start_s = round(time.time() - t0, 1)
        h.ok = r.returncode == 0
        rec = guard_hosts().get(h.slot) or {}
        h.pid = int(rec["host_pid"]) if rec.get("host_pid") and rec.get("owner") == self.owner else None
        self.event(kind="start", ok=h.ok, start_s=h.start_s, rc=r.returncode, out=(r.stdout + r.stderr).strip()[-300:], **h.tag())
        return h.ok

    def start(self, stagger_s: float = 2.0, hosts=None):
        """Start `hosts` (default all not running) in parallel threads; -> the running hosts."""
        th = []
        for h in (hosts if hosts is not None else [x for x in self.hosts if not x.ok]):
            t = threading.Thread(target=self.start_one, args=(h,), daemon=True)
            t.start()
            th.append(t)
            time.sleep(stagger_s)
        for t in th:
            t.join()
        if self._mon is None:
            self._mon = threading.Thread(target=self._monitor, daemon=True, name="pool-monitor")
            self._mon.start()
        return [h for h in self.hosts if h.ok]

    def stop_one(self, h: Host):
        env = dict(self.env, RUA_GUARD_SLOT=str(h.slot))
        r = subprocess.run(["bash", str(GUARD), "stop"], capture_output=True, text=True, env=env, timeout=300)
        self.event(kind="stop", slot=h.slot, rc=r.returncode, out=(r.stdout + r.stderr).strip()[-200:])
        h.ok = False

    def stop(self):
        self.stop_ev.set()
        th = [threading.Thread(target=self.stop_one, args=(h,), daemon=True) for h in self.hosts if h.slot in guard_hosts()]
        for t in th:
            t.start()
        for t in th:
            t.join()

    def restart(self, h: Host, why: str):
        if h.restarts >= MAX_RESTARTS:
            raise RuntimeError(f"slot {h.slot}: died again after {h.restarts} restarts: {why}")
        h.restarts += 1
        self.event(kind="restart", slot=h.slot, n=h.restarts, why=why[:300])
        self.stop_one(h)
        if not self.start_one(h):
            raise RuntimeError(f"slot {h.slot}: restart failed")

    # ---------------------------------------------------------------- monitoring
    def sample(self) -> dict:
        apps = {}
        try:
            for pid, card, mib in gpu_apps():
                apps[pid] = (card, mib)
        except Exception:  # noqa: BLE001
            pass
        per = {}
        for h in self.hosts:
            if not h.pid:
                continue
            st = proc_stats(h.pid)
            fam = [h.pid] + _children(h.pid)
            st["vram_mib"] = sum(apps[p][1] for p in fam if p in apps)
            per[h.slot] = st
        s = {"t": time.time(), "load1": float(open("/proc/loadavg").read().split()[0]), "mem": meminfo(), "hosts": per}
        self.samples.append(s)
        with open(self.out / "samples.jsonl", "a") as f:
            f.write(json.dumps(s) + "\n")
        return s

    def _monitor(self):
        while not self.stop_ev.wait(POLL_S):
            try:
                self.check_foreign()
            except ForeignGPUProcess:
                self.log("FOREIGN GPU PROCESS: stopping every pool host")
                self.stop()
                return
            except Exception as exc:  # noqa: BLE001
                self.event(kind="monitor_error", error=repr(exc)[:200])
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001
                self.event(kind="sample_error", error=repr(exc)[:200])

    # ---------------------------------------------------------------- jobs
    def episode(self, h: Host, job: dict) -> dict:
        """One job on host h: reset (job['snapshot'] or the old path), policy, close.  -> row."""
        row = {"job": job, **h.tag(), "t0": time.time()}
        body = {"step_task": job["step_task"], "split": "train"}
        if job.get("snapshot"):
            body["snapshot"] = job["snapshot"]
        t0 = time.time()
        r = call(h.url, "/rua/reset", body, timeout=job.get("reset_timeout_s", 7200))
        row["reset_client_s"] = round(time.time() - t0, 2)
        row["reset"] = r.get("reset")
        ep = r["ep"]
        try:
            t1 = time.time()
            if job.get("dump"):
                row["dump_start"] = call(h.url, "/rua/state_dump", {"ep": ep}, timeout=600)
            pol = job.get("policy", "done")
            if pol == "gold":
                g = call(h.url, "/rua/gold_call", {"ep": ep}, timeout=3600)
                row["gold"], row["readout"] = g.get("gold"), g.get("readout")
            elif pol == "hold":
                a = call(h.url, "/rua/act", {"ep": ep, "action": {"control": "hold", "steps": int(job.get("hold_steps", 120))}}, timeout=3600)
                row["hold"] = {k: a["outcome"].get(k) for k in ("status", "steps", "sim_s", "wall_s")}
                a = call(h.url, "/rua/act", {"ep": ep, "action": {"control": "done"}}, timeout=3600)
            else:
                call(h.url, "/rua/act", {"ep": ep, "action": {"control": "done"}}, timeout=3600)
            if job.get("dump"):
                row["dump_end"] = call(h.url, "/rua/state_dump", {"ep": ep}, timeout=600)
            row["episode_s"] = round(time.time() - t1, 2)
        finally:
            t2 = time.time()
            c = call(h.url, "/rua/close", {"ep": ep}, timeout=3600)
            row["close_s"] = round(time.time() - t2, 2)
        row["readout"] = row.get("readout") or c.get("readout")
        row["sim_s"] = c.get("sim_s")
        row["t1"] = time.time()
        return row

    def run_job(self, h: Host, job: dict) -> dict:
        for attempt in range(MAX_RERUNS + 1):
            if self.abort:
                return {"job": job, **h.tag(), "error": "POOL_ABORT", "message": self.abort}
            try:
                row = self.episode(h, job)
                row["attempt"] = attempt
                return row
            except HostCallError as exc:
                if exc.code == "BUSY":          # an episode left open by an interrupted client: close it, then the job again
                    try:
                        ep = call(h.url, "/rua/health", timeout=10).get("ep")
                        if ep:
                            call(h.url, "/rua/close", {"ep": ep}, timeout=1800)
                    except HostCallError:
                        pass
                    continue
                if healthy(h.url):
                    return {"job": job, **h.tag(), "error": exc.code, "message": exc.message, "attempt": attempt, "t1": time.time()}
                try:
                    self.restart(h, f"{job['step_task']}: {exc}")
                except Exception as e2:  # noqa: BLE001
                    return {"job": job, **h.tag(), "error": "HOST_DEAD", "message": str(e2)[:300], "attempt": attempt, "t1": time.time()}
        return {"job": job, **h.tag(), "error": "RERUNS_EXHAUSTED", "t1": time.time()}

    def run_jobs(self, jobs, rows_path=None, hosts=None) -> list:
        """Every job once, on whichever host is free (one worker thread per host).  Rows also appended to rows_path."""
        q = queue.Queue()
        for i, j in enumerate(jobs):
            q.put((i, j))
        rows, lock = [None] * len(jobs), threading.Lock()
        rows_path = Path(rows_path) if rows_path else self.out / "rows.jsonl"

        def worker(h):
            while not self.abort:
                try:
                    i, j = q.get_nowait()
                except queue.Empty:
                    return
                r = self.run_job(h, j)
                r["i"] = i
                with lock:
                    rows[i] = r
                    with open(rows_path, "a") as f:
                        f.write(json.dumps(r, default=str) + "\n")
                if r.get("error") == "HOST_DEAD":
                    h.ok = False
                    return
                self.log(f"[pool] slot {h.slot} job {i} {j['step_task']} {j.get('snapshot')}/{j.get('policy')}: "
                         f"{r.get('error') or (r.get('readout') or {}).get('code')} reset {r.get('reset_client_s')} s ep {r.get('episode_s')} s")

        th = [threading.Thread(target=worker, args=(h,), daemon=True) for h in (hosts or [h for h in self.hosts if h.ok])]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return rows
