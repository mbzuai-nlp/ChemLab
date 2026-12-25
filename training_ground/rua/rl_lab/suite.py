"""suite.py: the offline test suite of rua/ (started by suite.sh, which says how to use it).

Four things make it quick without leaving a check out:
1. A PICTURE.  The tests run in a private copy of the repo (reflinks: 0.2 s, own bytes, nobody's open file), taken again until no file changed while it was copied.  What
   is written in the live repo afterwards cannot fail a running test, and what a test writes cannot reach the live repo.
2. WHAT A TEST LOOKED AT.  suite_rec.c notes every file a test process and its children open, ask for or list.  A test file that passed is not run again while all of
   that is unchanged (contents, not times), whoever ran it; `--full` runs everything all the same, `--mine FILE ...` only what can reach these files.
3. WARM WORKERS.  suite_worker.py has pytest, numpy (and torch, pxr for those who use them) loaded and forks one process a job.
4. ONE BUDGET for all suites on the machine: 18 cores less what others use there, shared equally among the suites that run (never fewer than 1 each).  Long files are cut
   into parts at their tests, the longest first."""
import argparse
import ast
import collections
import ctypes
import datetime
import fcntl
import glob
import hashlib
import json
import math
import os
import pickle
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = os.environ.get("SUITE_ROOT") or str(HERE.parents[1])
SHARED = os.environ.get("RUA_CACHE") or os.path.expanduser("~/.cache/rua")
STORE = Path(os.environ.get("SUITE_STORE") or f"{SHARED}/suite")
WHOLE_RUN = 60                                 # more files than this to run = a whole suite (two at a time)
NOT_OURS = {"rua/tests/test_pool_pick_cores.py", "rua/tests/test_smi_cached.py"}                    # they need the pool's own machine
LEFT_OUT = ["--deselect", "rua/tests/test_gpu_policy.py::test_pool_cards_follow_the_policy"]
WHERE = ("rua/skills", "rua/tests", "rua/xh", "rua/perception/tests")
COPIED = ("rua", "robot_harness", "third_party")
SPLIT_S, PART_S, EXTRA = 12.0, 7.0, 0.35       # a file longer than the first (s) is cut into parts of about the second, while that costs at most this share more
WHOLE = set()                                  # files that must not be cut (their tests lean on each other); none is known
FICLONE = 0x40049409
WHERE_NAMES = {"RL_ROOT", "RL_SIM_PY", "RL_TRAIN_PY", "RL_MODEL", "RUA_CACHE", "CHEMLAB_LAB", "RUA_FROZEN_LAB", "CHEMLAB_ROOT", "CHEMLAB_L6_ROOT", "RH_TRACES", "RUA_SLOTS_DIR"}      # rua/where.py: folders, no switches
SKIP_DIR = re.compile(r"^(__pycache__|_parked|\.git|.*\.lock)$")
JUNK = re.compile(r"(\.bak|\.lock$|\.pyc$|\.part$|\.swp$|~$|\.orig$)")
ENV_OUT = re.compile(r"^(_|_?CONDA.*|_CE_.*|CLAUDE.*|AI_AGENT|VSCODE.*|SSH_.*|XDG_.*|TMUX.*|TERM.*|LS_COLORS|LESS.*|BROWSER|BUNDLED.*|COLORTERM|COPILOT.*|COREPACK.*|DBUS.*|GIT_.*|"
                     r"HF_.*|HUGGING.*|.*(TOKEN|SECRET|KEY|PASS).*|PIP_.*|PWD|OLDPWD|PYDEVD.*|SHLVL|SHELL|TMPDIR|TORCH_HOME|TRITON.*|NoDefault.*|PATH|LANG|LC_.*|LOGNAME|USER|HOME|MAIL|"
                     r"SUITE_.*|LD_PRELOAD|PS1|HIST.*|NVM.*|HOSTNAME|DISPLAY|EDITOR|VISUAL|PAGER|MOTD.*|PYTHONPATH)$")
OURS = re.compile(r"^(HOST2|RUA|RL|EB|EYES|PRIM|PHYS|MATTERIX|R3|CHEMLAB|CHEMISTRY|LOOP|H2|L6)_?")


def digest(b):
    return hashlib.blake2b(b, digest_size=12).hexdigest()


def locked(path, wait=True):
    f = open(path, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except OSError:
        f.close()
        return None
    return f


# ---------------------------------------------------------------- the picture
def inventory(root):
    """{path in the tree: (size, mtime, inode)} of what the picture holds: code and data of the repo without results, locks and caches."""
    out, todo = {}, [d for d in COPIED if os.path.isdir(f"{root}/{d}")]
    while todo:
        d = todo.pop()
        try:
            it = list(os.scandir(f"{root}/{d}"))
        except FileNotFoundError:
            continue
        for e in it:
            rel = f"{d}/{e.name}"
            if rel == "rua/results" or SKIP_DIR.match(e.name) and e.is_dir(follow_symlinks=False):
                continue
            if e.is_symlink():
                out[rel] = ("->", os.readlink(e.path))
            elif e.is_dir(follow_symlinks=False):
                todo.append(rel)
            elif not JUNK.search(e.name):
                try:
                    s = e.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(s.st_mode):
                    out[rel] = (s.st_size, s.st_mtime_ns, s.st_ino)
    return out


def clone(src, dst):
    a = os.open(src, os.O_RDONLY)
    try:
        s = os.fstat(a)
        b = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o755 if s.st_mode & 0o100 else 0o644)
        try:
            try:
                fcntl.ioctl(b, FICLONE, a)
            except OSError:
                shutil.copyfileobj(open(a, "rb", closefd=False), open(b, "wb", closefd=False))
        finally:
            os.close(b)
        os.utime(dst, ns=(s.st_atime_ns, s.st_mtime_ns))
        return (s.st_size, s.st_mtime_ns, s.st_ino)
    finally:
        os.close(a)


class Picture:
    """A place of the store (…/slots/NN/code) brought to the state of the tree: only what differs from the last time is copied."""

    def __init__(self, root):
        self.root = root
        (STORE / "slots").mkdir(parents=True, exist_ok=True)
        def of(i):
            try:
                return (STORE / "slots" / f"{i:02d}.of").read_text()
            except OSError:
                return ""

        have = {i: of(i) for i in range(100)}
        for i in sorted(have, key=lambda i: (have[i] != root, have[i] != "", i)):          # a place that held this tree before, else a new one, else any
            self.lock = locked(STORE / "slots" / f"{i:02d}.lock", wait=False)
            if self.lock:
                break
        else:
            raise SystemExit("suite: 100 pictures are in use")
        (STORE / "slots" / f"{i:02d}.of").write_text(root)
        self.dir = STORE / "slots" / f"{i:02d}"
        self.code = str(self.dir / "code")
        self.note = self.dir / "holds.pickle"
        self.here = re.compile(re.escape(root.encode()) + rb"(?![-A-Za-z0-9_])")
        os.makedirs(self.code, exist_ok=True)

    def take(self):
        """Copies until a whole look at the tree finds nothing newer than the copy; returns the files that changed while it was taken."""
        try:
            held = pickle.load(open(self.note, "rb"))
        except (OSError, EOFError, pickle.PickleError):
            held = {}
        if held.get("root") != self.root:
            held = {"root": self.root, "files": {}}
        files, ours = held["files"], inventory(self.code)
        for rel in list(files):                                                          # what somebody (a test) did to the place since
            if rel not in ours or files[rel][1] != ours[rel][:2]:
                del files[rel]
        for rel in ours:
            if rel not in files:
                os.unlink(f"{self.code}/{rel}")
        moved, t = set(), time.time()
        for turn in range(8):
            want = inventory(self.root)
            todo = [r for r, k in want.items() if r not in files or files[r][0] != k]
            gone = [r for r in files if r not in want]
            if turn:
                moved |= set(todo) | set(gone)
            if not todo and not gone and turn:
                break
            for r in gone:
                self.drop(r)
                del files[r]
            for r in todo:
                files.pop(r, None)
                k = self.put(r, want[r])
                if k:
                    files[r] = k
            pickle.dump(held, open(self.note, "wb"))
        links = {top: f"{self.root}/{top}" for top in os.listdir(self.root) if top not in COPIED}
        links.update({d: f"{self.root}/{d}" for d in ("rua/results",) if os.path.isdir(f"{self.root}/{d}")})
        for d in {*os.listdir(self.code), "rua/results"} - set(COPIED):                  # a place kept the links of the tree it served before (HOST_UP_LIVE.txt of another cut)
            q = f"{self.code}/{d}"
            if os.path.islink(q) and os.readlink(q) != links.get(d):
                os.unlink(q)
        for d, to in links.items():
            if not os.path.lexists(f"{self.code}/{d}"):
                os.symlink(to, f"{self.code}/{d}")
        self.files, self.when, self.took = {r: k[0] for r, k in files.items()}, time.time(), time.time() - t
        return moved

    def drop(self, rel):
        p = f"{self.code}/{rel}"
        for q in [p, *glob.glob(f"{glob.escape(os.path.dirname(p))}/__pycache__/{glob.escape(os.path.basename(p)[:-3])}.*.pyc") * rel.endswith(".py")]:
            try:
                os.unlink(q)
            except FileNotFoundError:
                pass

    def put(self, rel, key):
        src, dst = f"{self.root}/{rel}", f"{self.code}/{rel}"
        self.drop(rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if key[0] == "->":
            os.symlink(key[1], dst)
            return key, ("->", key[1])
        try:
            key = clone(src, dst)
        except FileNotFoundError:
            return None
        if rel.endswith((".py", ".sh", ".json")) and not re.fullmatch(r"rua/isaac/[^/]*\.py", rel):      # as freeze_code.sh: the tree's own path becomes the copy's
            b = open(dst, "rb").read()
            if self.here.search(b):
                b, mode = self.here.sub(self.code.encode(), b), os.stat(dst).st_mode
                with open(dst, "wb") as f:
                    f.write(b)
                os.chmod(dst, mode), os.utime(dst, ns=(key[1], key[1]))
        s = os.stat(dst)
        return key, (s.st_size, s.st_mtime_ns)

    def broken(self):
        """.py files that do not compile: somebody writes them just now."""
        out = []
        for r, k in self.files.items():
            if r.endswith(".py") and k[1] > (self.when - 900) * 1e9:
                try:
                    ast.parse(open(f"{self.code}/{r}", "rb").read())
                except (SyntaxError, ValueError) as e:
                    out.append(f"{r}:{getattr(e, 'lineno', '?')}")
        return out


# ---------------------------------------------------------------- what a test looked at
class Contents:
    """Short names for contents: files of the picture by their bytes (the tree's own path neutral, so that a frozen copy has the same), files outside by size and time."""

    def __init__(self, pic, root):
        self.pic, self.root, self.now, self.name = pic, root.encode(), {}, STORE / "contents.pickle"
        try:
            self.known = pickle.load(open(self.name, "rb"))
        except (OSError, EOFError, pickle.PickleError):
            self.known = {}
        self.fresh = {}

    def file(self, rel):
        k = self.pic.files.get(rel)
        if k is None:
            return None
        if k[0] == "->":
            return "->" + k[1]
        key = (self.root, rel, *k)
        h = self.known.get(key) or self.fresh.get(key)
        if h is None:
            b = open(f"{self.pic.code}/{rel}", "rb").read()
            if rel.endswith((".py", ".sh", ".json")):
                b = b.replace(self.pic.code.encode(), b"@TREE@").replace(self.root, b"@TREE@")
            h = self.fresh[key] = digest(b)
        return h

    def token(self, kind, path):
        """What stands at `path` for a question of this kind now."""
        if (kind, path) not in self.now:
            self.now[kind, path] = self._token(kind, path)
        return self.now[kind, path]

    def _token(self, kind, path):
        inside = not path.startswith("/")
        full = f"{self.pic.code}/{path}" if inside else path
        if kind == "D":
            try:
                return digest("\n".join(sorted(n for n in os.listdir(full) if not JUNK.search(n) and not SKIP_DIR.match(n))).encode())
            except OSError:
                return None
        if kind == "R":
            if inside and not path.startswith("rua/results/") and path.split("/")[0] in COPIED:
                return self.file(path)
            try:
                s = os.stat(full)
                return f"{s.st_size} {s.st_mtime_ns}"
            except OSError:
                return None
        return "there" if os.path.lexists(full) else None                                 # S, N

    def save(self):
        if self.fresh:
            with locked(STORE / "contents.lock"):
                try:
                    known = pickle.load(open(self.name, "rb"))
                except (OSError, EOFError, pickle.PickleError):
                    known = {}
                known.update(self.fresh)
                if len(known) > 60000:
                    known = dict(list(known.items())[-30000:])
                pickle.dump(known, open(f"{self.name}.new", "wb"))
                os.replace(f"{self.name}.new", self.name)


def looked_at(recs, pic, tmp):
    """{(kind, path)} from the records of a file's parts: paths in the picture relative to it, what the test itself wrote and its scratch folders left out."""
    seen, wrote = set(), set()
    for rec in recs:
        try:
            lines = open(rec, errors="surrogateescape").read().split("\n")
        except OSError:
            return None
        for line in lines:
            kind, _, p = line.partition("\t")
            if not p:
                continue
            p = os.path.normpath(p)
            if kind == "W":
                wrote.add(p)
            else:
                seen.add((kind, p))
    out = set()
    for kind, p in seen:
        if p in wrote or p.startswith((tmp, f"{STORE}/memo", f"{STORE}/run", os.path.expanduser("~/."))) or p.endswith(".lock") or p == str(HERE):
            continue
        q = p[len(pic.code) + 1:] if p.startswith(pic.code + "/") else p
        if p == pic.code or p == str(STORE) or p.startswith(str(pic.dir)) and q == p or pic.code.startswith(p + "/"):
            continue
        m = re.fullmatch(r"(.*)/__pycache__/([^/]+?)\.cpython-\d+(?:-pytest-[\d.]+)?\.pyc(?:\.\d+)?", q)
        if m:                                                                               # compiled code stands for its source
            q, kind = f"{m[1]}/{m[2]}.py", "R" if kind == "R" else "S"
        elif "__pycache__" in q:
            continue
        if kind == "S" and ("R", q) in out:
            continue
        if q.startswith("/") and not os.path.lexists(q) and kind != "N":
            continue
        out.add((kind, q))
    return {(k, p) for k, p in out if k != "S" or ("R", p) not in out}


class Memo:
    """The last passes of each test file: what it looked at, how long its tests took."""

    def __init__(self, env):
        self.env, self.day, self.dir = env, time.strftime("%Y-%m-%d"), STORE / "memo"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.all = {}

    def of(self, f):
        if f not in self.all:
            try:
                self.all[f] = json.load(open(self.dir / (f.replace("/", "_") + ".json")))
            except (OSError, ValueError):
                self.all[f] = {"passes": [], "times": {}, "heavy": [], "looked": []}
        return self.all[f]

    def unchanged(self, f, now):
        for p in reversed(self.of(f)["passes"]):
            if p["env"] == self.env and p["day"] == self.day and all(now.token(k, q) == t for k, q, t in p["looked"]):
                return p
        return None

    def add(self, f, res, looked, now, passed):
        m = self.of(f)
        m["times"] = {**m["times"], **{n.split("::", 1)[-1]: r[1] for n, r in res["tests"].items()}} if res["tests"] else m["times"]
        if res["whole"]:
            m["times"] = {n.split("::", 1)[-1]: r[1] for n, r in res["tests"].items()}
        for k in ("heavy", "base", "setup", "wide"):
            m[k] = res[k]
        if looked is not None:
            m["looked"] = sorted(looked)
            if passed and ("R", f) in looked:                       # (a record without the test file itself is no record)
                counts = collections.Counter(r[0] for r in res["tests"].values())
                p = {"env": self.env, "day": self.day, "at": time.strftime("%H:%M"), "n": counts["passed"], "skipped": counts["skipped"], "s": res["s"],
                     "looked": sorted([k, q, now.token(k, q)] for k, q in looked)}
                m["passes"] = [q for q in m["passes"] if q["day"] == self.day and q["looked"] != p["looked"]][-7:] + [p]
        n = self.dir / (f.replace("/", "_") + ".json")
        with open(f"{n}.{os.getpid()}", "w") as h:
            json.dump(m, h)
        os.replace(f"{n}.{os.getpid()}", n)


# ---------------------------------------------------------------- one budget for all suites
def cores(n=18):
    """The n cores with the fewest pinned processes on them (pinned = held on 16 cores or fewer), both hardware threads free where there are such.  Never fewer than 18: a
    process held on 16 or fewer counts as the holder of its cores, and no simulator starts on them.  The cores of a training's or an exam's simulators (slots 1 to 60:
    ports 19101 to 19160) come after all others (12-23 21:32: a suite beside one made it 1.2 to 1.5 times slower)."""
    us, runs = collections.Counter(), set()
    for p in glob.glob("/proc/[0-9]*"):
        try:
            a = os.sched_getaffinity(int(p[6:]))
        except (OSError, ValueError):
            continue
        if len(a) <= 16:
            us.update(a)
            try:
                cmd = open(f"{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if (m := re.search(r"--port (\d+)", cmd)) and "/hosts/slot" in cmd and 19100 < int(m[1]) <= 19160:
                runs |= a

    def twin(c):
        try:
            return [int(x) for x in open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read().strip().replace("-", ",").split(",")]
        except (OSError, ValueError):
            return [c]

    return sorted(sorted(os.sched_getaffinity(0), key=lambda c: (bool(runs & {c, *twin(c)}), us[c], sum(us[t] for t in twin(c)), -c))[:n])


def held(f=Path(SHARED) / "SUITE_CORES"):
    """(COMMON8 point 50, an overloaded machine): '4 48-62,144-158' in this file = at most 4 tests of a suite at once, on these processors only.  No file, or SUITE_HELD=0: as before.
    -> (4, {processors}) or None"""
    if os.environ.get("SUITE_HELD") == "0":
        return None
    try:
        n, l = Path(f).read_text().split()[:2]
        on = {c for r in l.split(",") for a, _, b in [r.partition("-")] for c in range(int(a), int(b or a) + 1)} & set(range(os.cpu_count() or 1))
        return (max(1, int(n)), on) if on else None
    except (OSError, ValueError):
        return None


class Budget:
    """run/PID.json of every suite: how many it wants, how many it runs.  A suite starts a job while it holds fewer than its share."""

    def __init__(self, on, cap):
        self.on, self.cap, self.dir = on, cap, STORE / "run"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.me, self.last, self.others = self.dir / f"{os.getpid()}.json", None, 0.0
        self.suites = 1

    def busy(self):
        rows = {}
        for line in open("/proc/stat"):
            p = line.split()
            if re.fullmatch(r"cpu\d+", p[0]) and int(p[0][3:]) in self.on:
                v = list(map(int, p[1:9]))
                rows[p[0]] = (sum(v) - v[3] - v[4], sum(v))
        return rows

    def share(self, want, running, waiting=()):
        """Tells the others what this suite does and says which of the `waiting` jobs (their weights) may start now: its place, or None."""
        with locked(self.dir / "lock"):
            suites = {}
            for f in glob.glob(f"{self.dir}/*.json"):
                pid = int(os.path.basename(f)[:-5])
                if pid != os.getpid():
                    if not os.path.exists(f"/proc/{pid}") or time.time() - os.path.getmtime(f) > 60:
                        os.unlink(f)
                        continue
                    try:
                        suites[pid] = json.load(open(f))
                    except ValueError:
                        continue
            if self.last is None or time.time() - self.last[0] > 3:
                b, t = self.busy(), time.time()
                if self.last:
                    use = sum((b[c][0] - o[0]) / max(b[c][1] - o[1], 1) for c, o in self.last[1].items() if c in b)
                    self.others = max(0.0, use - self.last[2])
                self.last = (t, b, running + sum(s["running"] for s in suites.values()))
            total = max(6, int(len(self.on) - self.others + 0.5))
            left, wants = total, sorted([(s["want"], p) for p, s in suites.items()] + [(min(want, self.cap), os.getpid())])
            mine = 1
            for i, (w, p) in enumerate(wants):
                got = min(w, max(1, math.ceil(left / (len(wants) - i))))
                left = max(0, left - got)
                if p == os.getpid():
                    mine = got
            room = min(mine, total - sum(s["running"] for s in suites.values())) - running
            place = next((i for i, w in enumerate(waiting) if w <= room), 0 if waiting and not running else None)
            json.dump({"want": min(want, self.cap), "running": running + (waiting[place] if place is not None else 0)}, open(f"{self.me}.new", "w"))
            os.replace(f"{self.me}.new", self.me)
            self.suites, self.total = len(wants), total
            return place

    def end(self):
        try:
            os.unlink(self.me)
        except OSError:
            pass


# ---------------------------------------------------------------- running
class Workers:
    def __init__(self, env, out):
        self.env, self.out, self.all, self.jobs = env, out, {}, {}

    def give(self, heavy, job):
        w = self.all.get(heavy)
        if w is None:
            env = {**self.env, "LD_PRELOAD": " ".join(filter(None, (recorder(), os.environ.get("LD_PRELOAD"))))}          # (nocard.sh's stand-ins for the card driver)
            w = self.all[heavy] = subprocess.Popen([sys.executable, "-B", str(HERE / "suite_worker.py"), heavy], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                   stderr=open(f"{self.out}/worker_{heavy or 'plain'}.txt", "w"), env=env, cwd=job["root"], start_new_session=True)
            os.set_blocking(w.stdout.fileno(), False)
            w.buf = b""
        w.stdin.write((json.dumps(job) + "\n").encode())
        w.stdin.flush()
        self.jobs[job["id"]] = w

    def answers(self, wait):
        ready = select.select([w.stdout for w in self.all.values()], [], [], wait)[0]
        out = []
        for w in self.all.values():
            if w.stdout in ready:
                got = w.stdout.read()
                w.buf += got or b""
                while b"\n" in w.buf:
                    line, w.buf = w.buf.split(b"\n", 1)
                    out.append(json.loads(line))
                    self.jobs.pop(out[-1]["id"], None)
            if w.poll() is not None:
                for i in [i for i, v in self.jobs.items() if v is w]:
                    del self.jobs[i]
                    out.append({"id": i, "code": 98, "s": 0})
        return out

    def end(self):
        for w in self.all.values():
            w.send_signal(signal.SIGTERM)                  # it ends its jobs and itself
        for w in self.all.values():
            try:
                w.wait(5)
            except subprocess.TimeoutExpired:
                w.kill()


def recorder():
    """The library that notes what a test looks at, built once for every version of its source; "" where there is no compiler (then nothing is remembered)."""
    src = HERE / "suite_rec.c"
    so = STORE / f"suite_rec_{digest(src.read_bytes())}.so"
    if not so.exists():
        r = subprocess.run(["sh", "-c", 'exec gcc "$@"', "sh", "-O2", "-shared", "-fPIC", "-o", f"{so}.{os.getpid()}", str(src), "-ldl", "-lpthread"], capture_output=True, text=True)
        if r.returncode:
            print(f"suite: the recorder cannot be built here, so nothing is remembered: {r.stderr[:200]}")
            return ""
        os.replace(f"{so}.{os.getpid()}", so)
    return str(so)


def ticket(out):
    """At most two whole suites on this machine at a time: waits for one of two places; the place is free again when this process ends."""
    (STORE / "tickets").mkdir(exist_ok=True)
    t = time.time()
    while True:
        for i in (1, 2):
            f = locked(STORE / "tickets" / f"whole.{i}", wait=False)
            if f:
                if time.time() - t > 1:
                    print(f"suite: my turn after {time.time() - t:.0f} s", flush=True)
                return f
        if time.time() - t < 1:
            print("suite: two whole suites are running on this machine; waiting for a place", flush=True)
        time.sleep(2)


def run(files, root, memo, budget, out, env, a, tag=""):
    """Runs the test files in `root`; {file: {"code", "tests", "s", "heavy", "recs", "outs", ...}}."""
    jobs, res = [], {}
    for f in files:
        path = f.split("::")[0]
        m = memo.of(path)
        times = m["times"]
        t = sum(times.values()) if times else 4.0
        n, again = 1, m.get("setup", 0.0) + m.get("base", 0.5)                                 # what every part does once more
        if "::" not in f and t > SPLIT_S and path not in WHOLE and len(times) > 1 and not a.whole:
            n = max(1, min(round(t / PART_S), len(times), 24, 1 + int(EXTRA * t / again)))
        heavy = ",".join(x for x in m["heavy"] if x in ("torch", "pxr"))
        res[f] = {"parts": n, "done": []}
        for i in range(n):
            j = len(jobs)
            name = f"{out}/{tag}{f.replace('/', '_').replace('::', '__')[:150]}{f'.{i + 1}of{n}' if n > 1 else ''}"
            tmp = f"{out}/tmp/{tag}{j}"
            jobs.append((t / n + m.get("base", 0.3), heavy, f, m.get("wide", 1), {"id": f"{tag}{j}", "root": root, "args": [f, *(LEFT_OUT if path.endswith("test_gpu_policy.py") else [])],
                                                "out": name + ".txt", "rec": name + ".rec", "res": name + ".json", "shard": [i, n] if n > 1 else None, "times": times if n > 1 else {},
                                                "timeout": 900, "env": {"TMPDIR": tmp, "PYTHONPATH": root, "SUITE_REC": name + ".rec"}}))
    jobs.sort(key=lambda j: -j[0])
    by_id = {j[4]["id"]: j for j in jobs}
    workers, left, running = Workers(env, out), list(jobs), 0
    try:
        while left or running:
            while left:
                place = budget.share(sum(j[3] for j in left) + running, running, [j[3] for j in left])
                if place is None:
                    break
                _, heavy, f, wide, job = left.pop(place)
                os.makedirs(job["env"]["TMPDIR"], exist_ok=True)
                workers.give(heavy, job)
                running += wide
            for r in workers.answers(0.3 if left else 1.0):
                _, _, f, wide, job = by_id[r["id"]]
                running -= wide
                try:
                    got = json.load(open(job["res"]))
                except (OSError, ValueError):
                    got = {"tests": {}, "heavy": [], "s": r["s"], "cpu": 0, "code": r["code"]}
                    with open(job["out"], "a") as h:
                        print(f"\nno result: the test process ended with {r['code']} after {r['s']} s" + (" (900 s are the limit)" if r["s"] >= 900 else ""), file=h)
                got["code"] = r["code"]
                res[f]["done"].append((job, got))
                shutil.rmtree(job["env"]["TMPDIR"], ignore_errors=True)
                if len(res[f]["done"]) == res[f]["parts"] and a.verbose:
                    print(f"  {f} {sum(g['s'] for _, g in res[f]['done']):.1f} s")
            budget.share(sum(j[3] for j in left) + running, running)
    finally:
        workers.end()
    for f, r in res.items():
        done = [g for _, g in r["done"]]
        r["tests"] = {n: t for g in done for n, t in g["tests"].items()}
        r["s"], r["cpu"], r["whole"] = round(sum(g["s"] for g in done), 2), round(sum(g["cpu"] for g in done), 2), "::" not in f
        r["heavy"] = sorted({h for g in done for h in g["heavy"]})
        r["wide"] = min(4, max(1, round(max(g["cpu"] / max(g["s"], 0.5) for g in done))))                     # a file that starts programs of its own side by side
        r["setup"] = max(g.get("setup", 0.0) for g in done)
        r["base"] = round(max(0.05, (r["s"] - sum(t[1] for t in r["tests"].values())) / len(done)), 2)
        r["bad"] = [g["code"] for g in done if g["code"] not in (0, 5)]
        r["fails"] = sorted(n for n, t in r["tests"].items() if t[0] in ("failed", "error"))
        r["outs"], r["recs"] = [j["out"] for j, _ in r["done"]], [j["rec"] for j, _ in r["done"]]
    return res


# ---------------------------------------------------------------- the whole
def all_tests(tree):
    out = []
    for w in WHERE:
        for d, dirs, names in os.walk(f"{tree}/{w}"):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            out += [os.path.relpath(f"{d}/{n}", tree) for n in names if n.startswith("test_") and n.endswith(".py")]
    return sorted(set(out) - NOT_OURS)


def reaches(memo, f, mine, texts):
    """Can this test file see one of these files?  By what it looked at the last time; by names in the files it read when one of `mine` is new; unknown = yes."""
    if f in mine:
        return True
    looked = {(k, p) for k, p in memo.of(f)["looked"]}
    if not looked:
        return True
    paths = {p for k, p in looked if k == "R"}
    for m in mine:
        if m in paths or ("N", m) in looked:                                                       # read, or missed the last time
            return True
        if m not in texts["now"] and ({("S", m), ("D", os.path.dirname(m))} & looked):              # taken away
            return True
        if m not in texts["old"]:                                                                  # new: who lists its folder, who names it?
            if ("D", os.path.dirname(m)) in looked:
                return True
            stem = re.compile(rb"(?<![A-Za-z0-9_])" + re.escape(os.path.basename(m).split(".")[0].encode()) + rb"(?![A-Za-z0-9_])")
            if any(p.endswith(".py") and stem.search(texts["read"](p)) for p in paths):
                return True
    return False


def frozen_code():
    """The frozen code of the running version, to tell a failure that is known there from a new one: SUITE_FROZEN, or the one line in STORE/FROZEN."""
    p = os.environ.get("SUITE_FROZEN")
    if not p:
        try:
            p = (STORE / "FROZEN").read_text().split("\n")[0].strip()
        except OSError:
            return None
    return os.path.realpath(p) if p and os.path.isdir(f"{p}/rua") else None


CARDS = "rua/skills/test_skills.py::test_cards_are_current"


def clock(t):
    return time.strftime("%H:%M:%S", time.localtime(t))


def short(names, n):
    names = [str(x) for x in names]
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "") if names else "none"


def since(memo, f, now):
    """(when this file passed on the most similar tree, what it read then that is different now)"""
    ps = [p for p in memo.of(f)["passes"] if p["env"] == memo.env]
    if not ps:
        return None
    diffs = [(p["at"], sorted({q + "/ (its list)" * (k == "D") for k, q, t in p["looked"] if now.token(k, q) != t})) for p in ps]
    return min(reversed(diffs), key=lambda d: len(d[1]))                                       # the pass on the most similar tree says most about the cause


def frozen_name():
    p = frozen_code()
    return "/".join(p.split("/")[-2:]) if p else "no frozen code (none is named)"


def known_fails(left, budget, out, env, a):
    """{file: tests that fail in the frozen code of the running version as well}; each file is run there once and remembered with the number of that code."""
    p = frozen_code()
    if not p or p == ROOT:
        return {}
    try:
        number = open(f"{p}/CODE_ID").read().strip()
    except OSError:
        number = digest(p.encode())
    name = STORE / f"frozen_{number}.json"
    try:
        have = json.load(open(name))
    except (OSError, ValueError):
        have = {}
    todo = [f for f in left if f not in have and os.path.exists(f"{p}/{f.split('::')[0]}")]
    if todo:
        pic = Picture(p)
        pic.take()
        got = run(todo, pic.code, Memo("frozen"), budget, out, env, a, "frozen_")
        have.update({f: r["fails"] or ([f] if r["bad"] else []) for f, r in got.items()})
        json.dump(have, open(f"{name}.{os.getpid()}", "w"))
        os.replace(f"{name}.{os.getpid()}", name)
    return {f: set(have.get(f, ())) for f in left}


def main():
    ap = argparse.ArgumentParser(prog="suite.sh", description="the offline tests of rua/ on a private picture of the repo")
    ap.add_argument("tests", nargs="*", help="test files (or FILE::TEST); none = all")
    ap.add_argument("--full", action="store_true", help="run everything, also what passed on the same contents before (for the cut of a version)")
    ap.add_argument("--mine", nargs="+", default=[], metavar="FILE", help="only the tests that can reach these files (yours)")
    ap.add_argument("--jobs", type=int, default=0, help="at most so many at once (else: the share of the 18 cores)")
    ap.add_argument("--whole", action="store_true", help="do not cut long files into parts")
    ap.add_argument("--list", action="store_true", help="say what would run, run nothing")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    few = held()
    if few:
        os.sched_setaffinity(0, few[1])
    on = cores()
    os.sched_setaffinity(0, on)
    os.setpriority(os.PRIO_PROCESS, 0, max(15, os.getpriority(os.PRIO_PROCESS, 0)))
    STORE.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("TMPDIR") or "/tmp"
    out = subprocess.run(["mktemp", "-d", f"{base if os.path.isdir(base) else '/tmp'}/rua_suite.XXXXXX"], capture_output=True, text=True, check=True).stdout.strip()
    os.makedirs(f"{out}/tmp")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUITE_") and k not in ("LD_PRELOAD", "PYTHONPATH")}
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PXR_WORK_THREAD_LIMIT="4", SUITE_REC_SKIP=":".join(sorted({sys.prefix, sys.base_prefix, os.path.realpath(sys.prefix)})), CUDA_VISIBLE_DEVICES="")
    seen_env = {k: v for k, v in env.items() if not ENV_OUT.match(k)}
    switches = sorted(k for k in seen_env if OURS.match(k) and k not in WHERE_NAMES)
    if switches:
        print(f"suite: your environment sets {', '.join(switches[:8])}{' ...' if len(switches) > 8 else ''}: the tests expect the defaults")
    memo = Memo(digest(json.dumps(seen_env, sort_keys=True).encode()))
    pic = Picture(ROOT)
    moved = pic.take()
    for _ in range(10):
        bad = pic.broken()
        if not bad:
            break
        time.sleep(2)
        moved |= pic.take()
    if bad:
        print(f"suite: does not compile in the repo: {', '.join(bad)}")
    now = Contents(pic, ROOT)
    tests, narrowed = [], ""
    if a.tests:
        for t in a.tests:
            t = os.path.relpath(t.split("::")[0], ROOT) + "".join("::" + x for x in t.split("::")[1:]) if t.startswith("/") else os.path.normpath(t)
            tests.append(t)
    else:
        tests = all_tests(pic.code)
    if a.mine:
        mine = {os.path.relpath(os.path.realpath(m), ROOT) for m in a.mine}
        lost = sorted(m for m in mine if m not in pic.files)
        old = {p for f in all_tests(pic.code) for k, p in memo.of(f)["looked"] if k in "RS"}
        read = {}

        def text(p):
            if p not in read:
                try:
                    read[p] = open(f"{pic.code}/{p}", "rb").read()
                except OSError:
                    read[p] = b""
            return read[p]

        n = len(tests)
        tests = [t for t in tests if reaches(memo, t.split("::")[0], mine, {"old": old, "read": text, "now": pic.files})]
        narrowed = f" that can reach your {len(mine)} files (of {n})"
        if lost:
            print(f"suite: not in the repo: {', '.join(lost)}")
    todo, same = [], {}
    for t in tests:
        p = None if a.full or "::" in t else memo.unchanged(t, now)
        if p:
            same[t] = p
        else:
            todo.append(t)
    if a.list:
        print("\n".join(todo))
        print(f"suite: would run {len(todo)} of {len(tests)} files{narrowed}; {len(same)} are unchanged since they passed")
        return 0
    place = ticket(out) if len(todo) > WHOLE_RUN else None
    if place and time.time() - pic.when > 20:                          # waited: the tests see the repo as it is now
        moved |= pic.take()
        now = Contents(pic, ROOT)
    want = int(os.environ.get("SUITE_CORES") or 0)
    cap = a.jobs or (want + 2 if want else 18)
    cap = min(cap, few[0]) if few else cap
    budget = Budget(on, cap)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    first, res, notes, unsteady = pic.when, {}, [], []

    def go(files, now, tag=""):
        got = run(files, pic.code, memo, budget, out, env, a, tag)
        for f, r in got.items():
            r["looked"] = looked_at(r["recs"], pic, f"{out}/")
            r["before"] = None if "::" in f else since(memo, f, now)
            if "::" not in f:
                memo.add(f, r, r["looked"], now, not r["bad"])
        return got

    try:
        res = go(todo, now)
        fails = [f for f, r in res.items() if r["bad"]]
        if fails:                                                          # once more, on the repo as it is now: mended meanwhile? by chance? or really broken?
            moved |= pic.take()
            new = Contents(pic, ROOT)
            other = {f for f in fails if any(now.token(k, q) != new.token(k, q) for k, q in res[f]["looked"] or [])}
            again = go([f for f in fails if f in other or len(fails) <= 12], new, "again_")
            for f, r in again.items():
                if not r["bad"]:
                    names = ", ".join(n.split("::", 1)[-1] for n in res[f]["fails"]) or "the file"
                    if f in other:
                        notes.append(f"{f}: {names} failed on the repo of {clock(first)} and passes on that of {clock(pic.when)}: others were writing")
                    else:
                        unsteady.append(f"{f}: {names}")
                r["first"], res[f] = res[f]["outs"], r
            new.save()
        left = {f: r for f, r in res.items() if r["bad"]}
        known = known_fails(left, budget, out, env, a) if left else {}
    finally:
        budget.end()
        now.save()
    fresh, old = [], []
    with open(f"{out}/failures", "w") as h:
        for f, r in sorted(left.items()):
            names = r["fails"] or [f]
            fresh += [n for n in names if n not in known.get(f, ())]
            old += [n for n in names if n in known.get(f, ())]
            text = f"FAILED FILE {f} (exit {', '.join(map(str, r['bad']))})\n"
            for o in r["outs"]:
                text += "".join(x[:240].rstrip("\n") + "\n" for x in open(o, errors="replace") if x.startswith(("FAILED", "ERROR", "no result")))
            if r["before"]:
                text += f"  this file passed at {r['before'][0]}; what it reads and has changed since: {short(r['before'][1], 6)}\n"
            h.write(text)
            print(text, end="")
    keep = ("tests", "s", "cpu", "bad", "heavy", "parts", "base", "setup", "outs")
    json.dump({f: {k: r[k] for k in keep} for f, r in res.items()}, open(f"{out}/result.json", "w"))
    if CARDS in fresh + old:
        notes.append("the packs' cards are older than the packs; whoever changed a pack writes them: python -B -m rua.skills --write-cards  (the suite writes nothing in the repo)")
    for n in notes:
        print("suite: " + n)
    if unsteady:
        with open(STORE / "unsteady.tsv", "a") as h:
            for u in unsteady:
                print(time.strftime("%m-%d %H:%M"), u, out, sep="	", file=h)
        print("suite: failed once and passed at once afterwards on the same files (unsteady, kept in", f"{STORE}/unsteady.tsv):", "; ".join(unsteady))
    late = {r for r, k in inventory(ROOT).items() if pic.files.get(r) != k} | moved
    if late:
        print(f"suite: written in the repo while this ran: {short(sorted(late), 8)}")
    why = collections.Counter((t[2:] or ["no reason"])[0].removeprefix("Skipped: ")[:70] for r in res.values() for t in r["tests"].values() if t[0] == "skipped")
    if why:                                                            # (a file that cannot be read without it, tests/needs.py, counts as one)
        print(f"suite: {sum(why.values())} skipped: " + "; ".join(f"{n} {w}" for w, n in why.most_common(8)) + (f"; {len(why) - 8} more reasons" if len(why) > 8 else ""))
    passed = sum(t[0] == "passed" for r in res.values() for t in r["tests"].values()) + sum(p["n"] for p in same.values())
    n = sum(p["n"] for p in same.values())
    how = f"{len(tests)} files{narrowed}" + (f" ({len(todo)} run; {len(same)} with {n} tests read nothing that changed since they passed)" if same else "")
    why = [f"{len(fresh)} NEW: {short(fresh, 4)}"] * bool(fresh) + [f"{len(old)} known, also on {frozen_name()}: {short(old, 3)}"] * bool(old)
    why = f" ({'; '.join(why)})" if why else ""
    print(f"suite: {passed} passed, {len(fresh) + len(old)} failed{why}{f', {len(unsteady)} unsteady' if unsteady else ''}, {how}, {time.time() - t0:.0f} s, repo of {clock(pic.when)}, "
          f"{budget.suites} suites at work, on cores {','.join(map(str, on))}, outputs {out}")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
