"""cores.py - a simulator that starts again gets the processor cores it had.

At 18:08 all 96 physical cores were held by test simulators, and one that had ended for a moment found none: it waited, and in a training its
place would have stood still.  Two parts, both on top of the pool's own rules (rua/isaac/pool.py: pinned processes and the files cpus.* in PIN_DIR
are taken; a file cpus.pool.<pid>.<slot> counts while the process <pid> lives and is dropped by anybody's next look):

choose(run, slot, want)   start_host2: the cores written down in RUN_FOLDER/cores.json (of the last start in this folder) when nobody else is on
                          them, else free ones by the pool's pick; writes cores.json.  A folder that had fewer than it wants looks for `want` first.
keep(run, slot)    fleet.py ensure, every pass: the cores of a run's simulator stay reserved while the process `owner` (the loop, the exam)
                          lives, also while the simulator itself is down.  drop(run) gives them back at once (fleet.py down).

12-24: share(slot) - no whole core free: a DEVELOPMENT simulator (slots 61 to 95) stands beside ONE other development simulator on its
core, each filling one of the core's two threads.  Never on a core of slots 1 to 60, of a reservation that is not a development start's, or of any
other pinned program; at most dev_max() development simulators in all.  HOST2_SHARE_CORE=0: only whole cores, as before.  Slots 1 to 60: unchanged.
The number stands in one shared file, PIN_DIR/DEV_MAX (first word; no file or no number: 24), read at every start.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

FILE = "cores.json"
DEV, DEV_MAX = range(61, 96), 24


def _pool():
    from rua.isaac import pool as POOL
    return POOL


def read(run) -> dict:
    try:
        return json.loads((Path(run) / FILE).read_text())
    except (OSError, ValueError):
        return {}


def _write(run, d) -> None:
    Path(run).mkdir(parents=True, exist_ok=True)
    tmp = Path(run) / f".{FILE}.{os.getpid()}"
    tmp.write_text(json.dumps(d))
    os.replace(tmp, Path(run) / FILE)


def phys(cpus, P=None) -> set:
    P = P or _pool()
    return {int(c) % P.HT for c in str(cpus or "").split(",") if c.strip()}


def others_on(run, cpus, P=None) -> list:
    """Who else is on these cores: simulators of other folders pinned to them, and reservations of others.  The folder's own ending simulator and
    its left-over children do not count."""
    P = P or _pool()
    mine, who, run = phys(cpus, P), [], str(Path(run).resolve())
    for p in P._all_pids():
        try:
            cmd = Path(f"/proc/{p}/cmdline").read_bytes().decode(errors="replace").replace("\0", " ")
            if "/hosts/slot" not in cmd or run in cmd.split():
                continue
            a = os.sched_getaffinity(int(p))
        except OSError:
            continue
        if len(a) <= P.PIN_MAX_CPUS and mine & {c % P.HT for c in a}:
            who.append(f"process {p}")
    kept = read(run).get("kept")
    for f in P.PIN_DIR.glob("cpus.*"):
        n = f.name.split(".")
        if str(f) == kept or (len(n) >= 4 and n[1] == "pool" and n[2].isdigit() and not os.path.exists(f"/proc/{n[2]}")):
            continue
        try:
            if mine & phys(f.read_text(), P):
                who.append(f.name)
        except (OSError, ValueError):
            continue
    return who


def dev_max(P) -> int:
    """How many development simulators may be up at once, now: the first word of PIN_DIR/DEV_MAX, else DEV_MAX"""
    try:
        return max(0, min(len(DEV), int((P.PIN_DIR / "DEV_MAX").read_text().split()[0])))
    except (OSError, ValueError, IndexError):
        return DEV_MAX


def _dev_slot(cmd: str):
    """The development slot a simulator's arguments name (--port 19161 .. 19195), else None"""
    m = re.search(r"--port[ =]19(\d{3})(?:\s|$)", cmd)
    n = int(m.group(1)) - 100 if m and "/hosts/slot" in cmd else 0
    return n if n in DEV else None


def table(P) -> tuple:
    """-> ({physical core: development slots on it}, the physical cores of everybody else, all development slots up or starting).  What a
    simulator has started itself (its shells) counts as the simulator."""
    dev, other, slots, all_ = {}, set(), set(), {}
    for p in P._all_pids():
        try:
            cmd = Path(f"/proc/{p}/cmdline").read_bytes().decode(errors="replace").replace("\0", " ")
            up = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()[1]
            all_[str(p)] = (_dev_slot(cmd), up, os.sched_getaffinity(int(p)) if cmd else ())
        except (OSError, IndexError):
            continue
    for s, up, a in all_.values():
        if s:
            slots.add(s)
        if not a or len(a) > P.PIN_MAX_CPUS:
            continue
        for _ in range(8):
            if s or up not in all_:
                break
            s, up, _a = all_[up]
        cores = {c % P.HT for c in a}
        if s and len(cores) == 1:
            dev.setdefault(min(cores), set()).add(s)
        else:
            other |= cores
    for f in P.PIN_DIR.glob("cpus.*"):
        n = f.name.split(".")
        pool = len(n) >= 4 and n[1] == "pool" and n[2].isdigit() and n[3].isdigit()
        if pool and not os.path.exists(f"/proc/{n[2]}"):
            continue
        try:
            cores = phys(f.read_text(), P)
        except (OSError, ValueError):
            continue
        if pool and int(n[3]) in DEV and len(cores) == 1:
            slots.add(int(n[3]))
            dev.setdefault(cores.pop(), set()).add(int(n[3]))
        else:
            other |= cores
    return dev, other, slots


def share(slot, P=None):
    """The core of one other development simulator, both threads (the kernel gives each simulator one of them), reserved for this start; None when
    there is none, dev_max() are up, the slot is a training's, or HOST2_SHARE_CORE=0"""
    import fcntl
    P = P or _pool()
    if int(slot) not in DEV or os.environ.get("HOST2_SHARE_CORE") == "0":
        return None
    P.PIN_DIR.mkdir(parents=True, exist_ok=True)
    with open(P.PIN_DIR / "pick.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            dev, other, slots = table(P)
            if len(slots - {int(slot)}) >= dev_max(P):
                return None
            for c in sorted(dev, key=lambda c: (c >= 48, -c)):              # socket 0 (the cards' side) first, as the pool
                if c not in other and len(dev[c] - {int(slot)}) == 1:
                    cpus = f"{c},{c + P.HT}"
                    resv = P.PIN_DIR / f"cpus.pool.{os.getpid()}.{int(slot)}"
                    resv.write_text(cpus)
                    return cpus, int(c >= 48), resv
            return None
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _own(run, slot, P):
    """The cores of the last start in this folder, reserved for this start; None when there are none or somebody else is on them."""
    import fcntl
    d = read(run)
    if not d.get("cpus"):
        return None
    P.PIN_DIR.mkdir(parents=True, exist_ok=True)
    with open(P.PIN_DIR / "pick.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if others_on(run, d["cpus"], P):
                return None
            resv = P.PIN_DIR / f"cpus.pool.{os.getpid()}.{slot}"
            resv.write_text(d["cpus"])
            return d["cpus"], int(d.get("node") or 0), resv
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def choose(run, slot, want=2, P=None) -> tuple:
    """-> (cpus, node, reservation file), as the pool's pick_cores."""
    P = P or _pool()
    had = len(phys(read(run).get("cpus"), P))
    got = _own(run, slot, P) if had == want else None
    if got is None:
        try:
            got = P.pick_cores(0, want, slot, prefer_node=0)
        except P.NoFreeCores:
            got = (_own(run, slot, P) if had else None) or share(slot, P)
            if got is None:
                raise
        else:
            own = _own(run, slot, P) if 0 < len(phys(got[0], P)) <= had else None          # no more than it had: then its own
            if own is not None:
                if own[2] != got[2]:
                    P.release_cores(got[2])
                got = own
    _write(run, dict({k: v for k, v in read(run).items() if k == "kept"}, cpus=got[0], node=got[1]))
    return got


def keep(run, slot, owner, P=None):
    """The run's own reservation of its simulator's cores, in the name of the process `owner`.  -> its file, None when the folder has no cores"""
    P = P or _pool()
    d = read(run)
    if not d.get("cpus") or not os.path.exists(f"/proc/{owner}"):
        return None
    f = P.PIN_DIR / f"cpus.pool.{int(owner)}.{int(slot)}"
    if d.get("kept") not in (None, str(f)):
        Path(d["kept"]).unlink(missing_ok=True)
    try:
        same = f.read_text() == d["cpus"]
    except OSError:
        same = False
    if not same:
        P.PIN_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(d["cpus"])
    if d.get("kept") != str(f):
        _write(run, dict(d, kept=str(f)))
    return f


def drop(run) -> None:
    d = read(run)
    if d.get("kept"):
        Path(d["kept"]).unlink(missing_ok=True)
        _write(run, {k: v for k, v in d.items() if k != "kept"})
