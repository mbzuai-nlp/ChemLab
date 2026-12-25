"""Start ONE host2 simulator through rua/isaac_guard.sh, pinned by default.

    python -m rua.host2.start_host2 SLOT GPU PORT RUN_DIR BODY [--env RH_ENV_FILE] [--owner TAG] [--no-pin] [VAR=VALUE ...]

Why: rua/isaac/launch.sh pins a host only when its caller sets RUA_PIN_CPUS (the pool does; a direct guard start does not), so a
host2 host started by hand ran on every core of the machine.  This helper picks free physical cores the way the pool does -
rua.isaac.pool.pick_cores, imported and called (2 physical cores + their HT siblings, NUMA node 0 first), the reservation kept until
the host answers /rua/health - and then starts the host through the guard; every guard check applies unchanged (slot lock, card
allow-list, 30 GB window, watchdog).  Nothing else of the launch is set here: CPU PhysX, thread caps, cu13 path and the one card
are the launcher's.

    --no-pin   start without pinning (only to measure the difference)
Prints one JSON line: pid, cpus, node, affinity read back from the running host, health.

A start that locks up: now and then Kit's own start blocks itself in its first second (all its threads wait on a lock,
0.3 s of CPU time, then nothing; seen 12-22 17:23).  It never comes back, and this program waited 900 s for it.  Now: no answer yet and
less than STALL_CPU_S of CPU time in the last STALL_S seconds -> stopped through the guard and started again, up to STARTS times.
A start that works is never that quiet (it answers after 18-60 s with 15 s and more of CPU time)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rua import where as WH  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
STALL_S, STALL_CPU_S, STARTS = 30.0, 0.5, 3


def cpu_s(pid) -> float | None:
    """CPU seconds the process has used so far (all its threads), None = it is gone."""
    try:
        f = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def leftovers(run, proc="/proc") -> list:
    """Children of a dead simulator of this folder that live on (0.9 GB each; a simulator ended by its own time limit cannot take them along).
    A folder whose simulator is alive has none: the guard decides then.  -> pids"""
    me, got = os.getuid(), {}
    for d in Path(proc).iterdir():
        if d.name.isdigit():
            try:
                a = (d / "cmdline").read_bytes().split(b"\0")
                if d.stat().st_uid == me and any(x.endswith(b"/run_frozen.py") for x in a) and str(run).encode() in a:
                    got[int(d.name)] = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                pass
    try:
        main_pid = int((Path(run) / "host.pid").read_text())
    except (OSError, ValueError):
        return []
    return [] if main_pid in got else sorted(got)


class Stall:
    """Has the start stood still?  (asked every few seconds until the host answers)"""

    def __init__(self, pid, stall_s=STALL_S, least_s=STALL_CPU_S, cpu=cpu_s):
        self.pid, self.stall_s, self.least_s, self.cpu, self.seen = pid, stall_s, least_s, cpu, []

    def __call__(self, now) -> bool:
        c = self.cpu(self.pid)
        if c is None:
            return False
        self.seen = [x for x in self.seen if now - x[0] <= self.stall_s + 10] + [(now, c)]
        old = [x for x in self.seen if now - x[0] >= self.stall_s]
        return bool(old) and c - old[-1][1] < self.least_s


def known_layout() -> bool:
    """Simulators are held on processors of their own by a fixed table (rua/isaac/pool.py core_slot: two sockets of 48 cores, two threads each).  On any other machine they are not held at all."""
    from rua.isaac import pool as POOL
    return POOL.known_layout()


def widen() -> bool:
    """(pins.py: a training's own programs and our shells are held on cores of their own): numactl gives a simulator only processors its starter may use ("cpu argument is
    out of range"), so the starter lets go of its own hold first.  From a shell on all processors: nothing changes.  -> whether it had been held"""
    try:
        was = os.sched_getaffinity(0)
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
        return os.sched_getaffinity(0) != was
    except OSError:
        return False


def main(argv):
    pos = [a for a in argv if not a.startswith("--") and "=" not in a]
    env_file, owner, pin = str(REPO / "rua/host2/env_host2.sh"), "HOST2", True
    it = iter(argv)
    extra = {}
    for a in it:
        if a == "--env":
            env_file = next(it)
            pos.remove(env_file)
        elif a == "--owner":
            owner = next(it)
            pos.remove(owner)
        elif a == "--no-pin":
            pin = False
        elif "=" in a and not a.startswith("--"):
            k, v = a.split("=", 1)
            extra[k] = v
    if len(pos) != 5:
        raise SystemExit(__doc__)
    pin = pin and os.environ.get("HOST2_PIN_CORES") != "0" and known_layout()       # 12-22: 0 = --no-pin, for development hosts beside a training that holds every core (a program of the project shares out the rest)
    slot, gpu, port, run = int(pos[0]), pos[1], int(pos[2]), str(Path(pos[3]).resolve())
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", RUA_GUARD_OWNER=owner, RUA_GUARD_SLOT=str(slot),
               RUA_GUARD_GPU=str(gpu), **extra)
    for k in ("RUA_PIN_CPUS", "RUA_PIN_NODE", "RH_ENV", "RUA_BODY"):
        env.pop(k, None)
    env.update(RH_ENV=env_file, RUA_BODY=pos[4])
    if WH.missing():
        raise SystemExit(WH.missing())
    if not WH.licence(env):
        return 1
    out = {"slot": slot, "gpu": gpu, "port": port, "run": run, "body": pos[4], "pinned": pin}
    resv = None
    if not pin:
        env.setdefault("RUA_PIN_DEFAULT", "0")              # the launcher pins by default since 12-19; --no-pin still means unpinned
    if pin:
        sys.path.insert(0, str(REPO))
        from rua.isaac import pool as POOL                  # the pool's own core picking, used as it is

        from rua.host2 import cores as CORES                # 12-22: a start in the same folder takes the cores of the last one (a run keeps them reserved)

        cpus, node, resv = CORES.choose(run, slot, int(os.environ.get("HOST2_PIN_CORES") or 2), P=POOL)   # HOST2_PIN_CORES=1: one physical core (development hosts beside a training)
        env.update(RUA_PIN_CPUS=cpus, RUA_PIN_NODE=str(node))
        out.update(cpus=cpus, node=node)
        widen()
    left = leftovers(run)
    for q in left:
        os.kill(q, 15)
    if left:
        out["leftovers_stopped"] = left
    try:
        for n in range(1, STARTS + 1):
            r = subprocess.run(["bash", str(REPO / "rua/isaac_guard.sh"), "start", run, str(port), "--executor", "scripted"], env=env, cwd=str(REPO),
                               capture_output=True, text=True)
            out["guard_rc"] = r.returncode
            out["guard"] = (r.stderr or "").strip().splitlines()[-2:]
            if r.returncode != 0:
                print(json.dumps(out))
                return r.returncode
            pid = int(r.stdout.strip().splitlines()[-1])
            out["pid"] = pid
            t0 = time.time()
            ok, stalled, stall = False, False, Stall(pid)
            while time.time() - t0 < float(os.environ.get("HOST2_HEALTH_S", "900")) and os.path.exists(f"/proc/{pid}"):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/rua/health", timeout=3) as h:
                        if json.loads(h.read() or b"{}").get("ok"):
                            ok = True
                            break
                except Exception:  # noqa: BLE001
                    pass
                stalled = stall(time.time())
                if stalled:
                    break
                time.sleep(3)
            if not stalled:
                break
            out.setdefault("stalled", []).append({"pid": pid, "after_s": round(time.time() - t0, 1), "cpu_s": cpu_s(pid)})
            subprocess.run(["bash", str(REPO / "rua/isaac_guard.sh"), "stop"], env=dict(env, RUA_GUARD_RUN=run), cwd=str(REPO), capture_output=True, text=True)
            env["RUA_GUARD_WINDOW_S"] = env.get("RUA_GUARD_WINDOW_S") or "10"          # the card was looked at for its whole window a minute ago
        out["healthy"], out["up_s"] = ok, round(time.time() - t0, 1)
        try:
            out["affinity"] = sorted(os.sched_getaffinity(pid))
        except OSError:
            out["affinity"] = None
    finally:
        if resv is not None:
            from rua.isaac import pool as POOL

            POOL.release_cores(resv)
    if out.get("affinity") and len(out["affinity"]) > 16:
        out["affinity"] = f"{len(out['affinity'])} cpus (not pinned)"
    print(json.dumps(out))
    return 0 if out.get("healthy") else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
