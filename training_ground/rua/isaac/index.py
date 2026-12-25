"""B1: the step-task index builder -> rua/isaac/data/step_tasks.jsonl (CONTRACT.md section 1 fields) plus the split files
rua/isaac/data/steps_test.jsonl and steps_train.jsonl (Amendments, 12-05 B1).  CPU only, no Isaac, no GPU.

    $RL_SIM_PY -m rua.isaac.index [--runs DIR] [--out rua/isaac/data/step_tasks.jsonl]
        [--workers 8] [--tasks a,b]

Sources (all read-only):
  * recorded rows   RUNS/sweep*/B/batch_s*/rows.jsonl   (verbs = the executor calls of the gold, ok per call)
  * checkpoints     RUNS/sweep*/ckpt/B/<task>/step_NNNN.ckpt (resume points; their 'calls' also hold the instrument request and the
                    outcome's per-gesture record, which is how an instrument call's gesture is resolved offline)
  * accepted list   BOARD/acc_all_sweep1120b.txt  (config B tasks the embodied acceptance accepted up to the freeze's sweep)
  * registry        SNAP/chemsim/chemlab/chemlab/rl/data/task_registry.jsonl (chemlab split, level, template)
Split (Amendments 12-05 B1): test = the 10 acceptance tasks; train = other ACCEPTED L4 tasks whose template is not a test task's
template; everything else is not indexed.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
import time
import types
from pathlib import Path

from rua import where as WH

from .. import PKG
from .. import splits as SPL

E = WH.CACHE / "old_runs"                              # folders of accepted scripted runs (none in a release)
SNAP = WH.PLANNER                                      # the lab the DRIVER plans with
SNAP_NAME = SNAP.name
RUNS = E / "acceptance" / "sweep309" / "runs"
ACCEPTED = E / "board" / "acc_all_sweep1120b.txt"
REGISTRY = SNAP / "chemsim" / "chemlab" / "chemlab" / "rl" / "data" / "task_registry.jsonl"
DATA = PKG / "isaac" / "data"
OUT_DEFAULT = DATA / "step_tasks.jsonl"
CKPT_PER_STEP = 3

DOOR_WORDS = ("door", "drawer", "lid", "sash", "cover", "hatch", "window", "shield", "flap")
KNOB_WORDS = ("knob", "dial")
EXEC_CLASSES = {"pick": "pick", "place": "place", "uncap": "uncap", "recap": "recap", "pour": "pour", "pipette": "pipette"}
# 12-10 (amendment AR): the robot plug-in verbs that are physical arm work get classes of their own (step tasks in step_tasks_extra.jsonl)
EXTRA_EXEC_CLASSES = {"valve": "valve", "regulator": "regulator", "connect": "connect", "disconnect": "disconnect", "scrape": "scrape",
                      "swirl": "swirl"}                  # 12-10 (amendment SW)
EXTRA_DEFAULT = DATA / "step_tasks_extra.jsonl"


# ------------------------------------------------------------------------------------------------ lists
def registry() -> dict:
    return {r["id"]: r for r in (json.loads(x) for x in REGISTRY.read_text().splitlines() if x.strip())}


def accepted() -> set:
    return {ln.split()[1] for ln in ACCEPTED.read_text().splitlines() if ln.startswith("B ")}


def split_rule(tid: str, reg: dict, acc: set) -> str:
    """Amendments 12-05 B1: no L4 task has chemlab split 'train' (all are test_*), so the RUA training pool is the accepted L4 tasks
    that are not acceptance tasks and do not share a template with one."""
    if tid in SPL.test_tasks():
        return "test"
    test_templates = {(reg.get(t) or {}).get("template") for t in SPL.test_tasks()}
    r = reg.get(tid) or {}
    if tid in acc and str(r.get("level")) == "4" and r.get("template") not in test_templates:
        return "train"
    return "heldout"


# ------------------------------------------------------------------------------------------------ offline matterix (gestures)
_OPS = None


def _ops():
    """chemlab_embodied.instrument_ops.InstrumentOps(None) from the FROZEN snapshot (pure Python offline; no Isaac)."""
    global _OPS
    if _OPS is None:
        os.environ.setdefault("CHEMLAB_GESTURE_CLASS_TABLE", str(SNAP / "gestures" / "class_table.json"))
        os.environ.setdefault("MATTERIX_PATH", str(SNAP / "matterix_root"))
        os.environ.setdefault("CHEMISTRY_SIM_PATH", str(WH.CHEMSIM))
        if "matterix_tasks" not in sys.modules:
            pkg = types.ModuleType("matterix_tasks")
            pkg.__path__ = [str(SNAP / "matterix_root" / "source" / "matterix_tasks" / "matterix_tasks")]
            sys.modules["matterix_tasks"] = pkg
        p = str(WH.CHEMSIM / "chemlab")
        if p not in sys.path:
            sys.path.insert(0, p)
        import io
        import contextlib

        with contextlib.redirect_stdout(io.StringIO()):
            from matterix_tasks.chemlab_embodied import instrument_ops as IO
            _OPS = IO.InstrumentOps(None)
    return _OPS


def _ck():
    p = str(SNAP / "sweep_compat")
    if p not in sys.path:
        sys.path.insert(0, p)
    import eb_checkpoint as CK

    return CK


# ------------------------------------------------------------------------------------------------ recorded rows / checkpoints
def run_dirs(runs_root: Path) -> list:
    """Sweep runs only (resume_merge_* are copies the sweeps resumed from; _sysopt_* are tests)."""
    return sorted(p for p in Path(runs_root).iterdir() if p.is_dir() and p.name.startswith("sweep"))


def run_snap(run: Path) -> str:
    try:
        return Path((run / "SNAP").read_text().strip()).name
    except OSError:
        return ""


def scan_rows(runs_root: Path, tasks: set) -> dict:
    """{task: [{t_start, run, row_file, snap, verbs}]} newest first."""
    out = collections.defaultdict(list)
    for run in run_dirs(runs_root):
        snap = run_snap(run)
        for f in sorted(glob.glob(str(run / "B" / "batch_s*" / "rows.jsonl"))):
            for ln in open(f):
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                tid = r.get("task")
                if tid not in tasks or not r.get("verbs"):
                    continue
                out[tid].append({"t_start": str(r.get("t_start") or ""), "run": run.name, "run_dir": str(run), "row_file": f, "snap": snap,
                                 "verbs": r["verbs"]})
    for v in out.values():
        v.sort(key=lambda x: x["t_start"], reverse=True)
    return out


def ckpt_index(runs_root: Path, tid: str) -> list:
    """[(run name, run dir, same freeze, [steps])] of the task's checkpoint dirs."""
    out = []
    for run in run_dirs(runs_root):
        d = run / "ckpt" / "B" / tid
        if not d.is_dir():
            continue
        steps = sorted(int(m.group(1)) for m in (re.match(r"step_(\d+)\.ckpt$", p.name) for p in d.iterdir()) if m)
        if steps:
            out.append((run.name, str(run), run_snap(run) == SNAP_NAME, steps))
    return out


_CALLS = {}


def ckpt_calls(run_dir: str, tid: str, step: int) -> list:
    k = (run_dir, tid, step)
    if k not in _CALLS:
        try:
            doc = _ck().read_ckpt(Path(run_dir) / "ckpt" / "B" / tid / f"step_{step:04d}.ckpt")
            _CALLS[k] = doc.get("calls") or []
        except Exception:  # noqa: BLE001 - an unreadable file is just not a source
            _CALLS[k] = []
    return _CALLS[k]


def recorded_call(cks: list, tid: str, n: int, prefer_run: str, iid: str, phase: str):
    """The checkpoint record {sig, outcome} of instrument call n (any run whose newest checkpoint covers n; the source row's run first)."""
    order = sorted(cks, key=lambda c: (c[0] != prefer_run, not c[2]))
    for run, rdir, _same, steps in order:
        top = max(steps)
        if top < n:
            continue
        calls = ckpt_calls(rdir, tid, top)
        if len(calls) >= n:
            c = calls[n - 1]
            sig = c.get("sig") or {}
            if sig.get("kind") == "instrument" and sig.get("args") == [iid, phase]:
                return dict(c, run=run)
    return None


# ------------------------------------------------------------------------------------------------ classification
def classify_instrument(rec: dict, iid: str) -> tuple:
    """(verb class | None, gesture | None, why) of a recorded instrument 'before' call."""
    try:
        req = json.loads((rec.get("sig") or {}).get("kwargs") or "{}")
    except ValueError:
        req = {}
    det = ((rec.get("outcome") or {}).get("details") or {})
    phys = [g for g in (det.get("gestures") or []) if g.get("ok") and g.get("code") == "OK"]
    if not phys:
        return None, None, "no physical gesture recorded (a read / symbolic / remote call)"
    cap, args = req.get("capability"), req.get("arguments") or {}
    if len(phys) > 1:
        # 12-10 (amendment PR): several presses in one call (the XPR204E door.operate 'both' = left + right door key) = ONE press step
        # whose read-out needs every key of the call (in the call's order) and no other key
        specs = [resolve_spec(iid, cap, args, g) for g in phys]
        if not all(s is not None and s.get("kind") == "press" for s in specs):
            return None, None, f"{len(phys)} gestures in one call (multi-gesture steps only for presses)"
        cls, gest, why = gesture_of(specs[0], phys[0].get("post") if isinstance(phys[0].get("post"), dict) else {}, cap, args)
        gest = dict(gest, keys=[s.get("target") for s in specs], key_holds=[float(s.get("hold_s") or 0.0) for s in specs],
                    labels=[s.get("label") for s in specs])
        return cls, gest, why
    g = phys[0]
    try:
        specs, _notes = _ops().gestures_for(None, iid, [{"capability": cap, "arguments": args}])
    except Exception as exc:  # noqa: BLE001
        return None, None, f"offline gesture plan failed: {type(exc).__name__}: {exc}"
    spec = next((s for s in specs if s.get("label") == g.get("gesture")), None)
    if spec is None:
        spec = resolve_spec(iid, cap, args, g)
    post = g.get("post") if isinstance(g.get("post"), dict) else {}
    if spec is None and post.get("joint") and post.get("goal") is not None:
        # the offline plan depends on the runtime state before the call (unknown offline: a slide to where the part already 'is' plans
        # nothing); the recorded post-condition names the moving joint and its goal, the URDF joint type says slide or swing
        from matterix_tasks.chemlab_embodied import gestures as G

        ji = G.joint_info(iid, post["joint"]) or {}
        kind_ = {"prismatic": "slide", "revolute": "swing", "continuous": "swing"}.get(ji.get("type"))
        if kind_:
            spec = {"kind": kind_, "target": post["joint"], "goal": post["goal"], "label": g.get("gesture"), "from_record": True}
    if spec is None:
        return None, None, f"recorded gesture {g.get('gesture')!r} not in the offline plan {[s.get('label') for s in specs]}"
    return gesture_of(spec, post, cap, args)


# 12-10 (amendment PR): the offline gesture plan reads the instrument's runtime state before the call, which is unknown offline (world
# None = every door shut, standby off): a door key pressed to CLOSE the XPR204E doors, or the standby key pressed to leave standby,
# plans nothing and the recorded gesture had no class ('unresolved', 1094 train gestures).  The plan is re-made with these alternative
# states and the spec whose label is the recorded gesture's label is taken (the request and the gesture table decide; nothing guessed).
ALT_STATES = ({}, {"door.left.opening_m": 0.1, "door.right.opening_m": 0.1, "door.top.opening_m": 0.1, "device.standby": True,
                   "doors.open_fraction": 1.0, "scene.door_opening_m": 0.1},
              {"device.standby": False})


def resolve_spec(iid: str, cap, args: dict, g: dict):
    """The gestures_for spec of recorded gesture g (label match) under the alternative runtime states, or None."""
    ops = _ops()
    try:
        from matterix_tasks.chemlab_embodied import instrument_ops as IO
    except Exception:  # noqa: BLE001
        return None
    for st in ALT_STATES:
        fn = IO.OPS.get((iid, cap))
        try:
            if fn is None:
                if ops.classify(iid, cap) == "R":
                    return None
                if cap in IO.PANEL_CAPS:
                    fn = ops._panel_input(iid, cap, args)
                elif ops._power_switch(iid, cap) is not None:
                    fn = ops._power_switch(iid, cap)
            specs = list(fn(args or {}, st)) if fn is not None else []
        except Exception:  # noqa: BLE001
            specs = []
        s = next((x for x in specs if x.get("label") == g.get("gesture")), None)
        if s is not None:
            return dict(s, capability=cap, arguments=args, resolved_by="alternative runtime state %s" % (st or "{}"))
    return None


def gesture_of(spec: dict, post: dict | None = None, cap=None, args=None) -> tuple:
    """(verb class | None, index gesture | None, why) of an InstrumentOps.gestures_for spec.  gestures_for names the joint / key in
    'target' and the goal value in 'goal'; the index (and rua.isaac.checks) use joint = joint name, target = goal value, key = key
    name.  ``post``: the recorded post-condition (its goal / tol / key_joint win when present).  Shared by the index builder and the
    whole-task rua executor (robot_harness/executors/rua.py), so both build the same spec."""
    post = post or {}
    kind = spec.get("kind")
    if kind == "press":
        return "press", {"kind": "press", "part": None, "key": spec.get("target"), "target": spec.get("target"), "label": spec.get("label"),
                         "capability": cap, "arguments": args, "key_joint": post.get("key_joint"),
                         # 12-10 (amendment PR): a long press (standby key 2.2 s): the key held pressed that long
                         "hold_s": float(spec.get("hold_s") or 0.0)}, ""
    if kind in ("slide", "swing"):
        joint = spec.get("target")
        goal = post.get("goal", spec.get("goal"))
        part = re.sub(r"_joint$", "", str(joint))
        low = str(joint).lower()
        # 12-10 (amendment AR): any other moving part (tray, lift, basket, converter, rotor ...) is class 'part' (the door read-out)
        cls = "knob" if any(w in low for w in KNOB_WORDS) else ("door" if any(w in low for w in DOOR_WORDS) else "part")
        return cls, {"kind": kind, "part": part, "key": None, "target": float(goal) if goal is not None else None, "joint": joint,
                     "tol": post.get("tol"), "label": spec.get("label"), "capability": cap, "arguments": args}, ""
    return None, None, f"gesture kind {kind!r}"


# 12-17 (skill packs): each kind of step words its own sentence in its pack (rua/skills/<class>/instruction.py); the wording the three
# transfer packs share is rua/skills/_transfer.py.  The old names stay here for their callers (host.py, the executor, the tests).
from ..skills._transfer import _amount_mass, _amount_ml, transfer_instruction  # noqa: E402,F401


def instruction(cls: str, v: dict, held: str | None, gest: dict | None, plan: dict | None = None) -> str:
    """The one sentence of a step of class ``cls`` ("" for a class with no skill pack)."""
    from .. import skills as SK

    s = SK.instruction(cls, v, held, gest, plan) if cls in SK.NAMES else None
    return "" if s is None else s


def task_steps(tid: str, rows: list, cks: list, reg: dict, split: str, stats: collections.Counter) -> list:
    """Step tasks of one chemlab task (CONTRACT.md section 1 'Source rows')."""
    if not rows:
        stats["task_no_row"] += 1
        return []
    pre = []                                         # per row: number of leading ok calls
    for r in rows:
        k = 0
        for v in r["verbs"]:
            if not v.get("ok"):
                break
            k += 1
        pre.append(k)
    nmax = max(pre)
    out = []
    held = {}                                        # per row index: what the gold holds before call n
    st = {}
    rr = reg.get(tid) or {}
    for n in range(1, nmax + 1):
        i = next(j for j, k in enumerate(pre) if k >= n)    # newest row with calls 1..n all ok
        r = rows[i]
        # the held item / station before call n, tracked along THIS row
        h, s = None, None
        for v in r["verbs"][: n - 1]:
            vb, a = v.get("verb"), v.get("args") or []
            if v.get("call") == "goto" and a:
                s = str(a[0])
            elif vb == "pick" and a:
                h = str(a[0])
            elif vb == "place":
                h = None
        held[n], st[n] = h, s
        v = r["verbs"][n - 1]
        call, vb = v.get("call"), v.get("verb")
        gest, cls, why = None, None, ""
        if call == "goto":
            cls = "base"
        elif call == "execute":
            cls = EXEC_CLASSES.get(vb) or (EXTRA_EXEC_CLASSES.get(vb) if _EXTRA[0] else None)
            if cls is None:
                why = f"verb {vb} is not an arm verb class"
        elif call == "instrument":
            if v.get("phase") != "before":
                why = "instrument 'after' call (settle / check, no gesture)"
            else:
                rec = recorded_call(cks, tid, n, r["run"], v.get("instrument"), "before")
                if rec is None:
                    why = "no checkpoint holds this call's request (gesture unresolved)"
                else:
                    cls, gest, why = classify_instrument(rec, v.get("instrument"))
        if cls is None:
            stats["not_step:" + (why.split(":")[0] if why else "unknown")[:60]] += 1
            continue
        ck = []
        for run, rdir, same, steps in cks:
            for sn in steps:
                if sn <= n - 1:
                    ck.append({"run_dir": rdir, "run": run, "step": sn, "same_freeze": same})
        ck.sort(key=lambda c: (not c["same_freeze"], -c["step"]))
        sid = f"{tid}/{n}/{cls}"
        out.append({"id": sid, "task": tid, "n": n, "verb_class": cls, "call": call, "verb": vb, "args": [str(x) for x in v.get("args") or []],
                    "instrument": v.get("instrument"), "phase": v.get("phase"), "gesture": gest, "station": st[n], "held_before": held[n],
                    "container": ((str(v["args"][0]) if v.get("args") else held[n]) if cls == "pick" else held[n]) if cls in ("pick", "place") else None,
                    "instruction": instruction(cls, v, held[n], gest), "chemlab_split": rr.get("split"), "split": split,
                    "level": rr.get("level"), "template": rr.get("template"),
                    "source": {"run": r["run"], "row_file": r["row_file"], "snap": r["snap"], "t_start": r["t_start"]},
                    "ckpt": ck[:CKPT_PER_STEP], "gold_message": str(v.get("message") or "")[:300], "gold_skill": v.get("skill"),
                    "gold_sim_s": v.get("sim_s"), "e2e": cls in ("pick", "place", "press", "door")})
        stats["step:" + cls] += 1
    return out


def _work(args):
    tid, rows, reg_row, split, runs_root = args
    stats = collections.Counter()
    cks = ckpt_index(Path(runs_root), tid)
    steps = task_steps(tid, rows, cks, {tid: reg_row}, split, stats)
    return tid, steps, dict(stats)


def build(runs_root: str, out_path: str, workers: int = 8, only: list | None = None) -> dict:
    """-> counts per verb class and split."""
    t0 = time.time()
    reg, acc = registry(), accepted()
    tasks = {}
    for tid in sorted(set(SPL.test_tasks()) | acc):
        if only and tid not in only:
            continue
        sp = split_rule(tid, reg, acc)
        if sp in ("test", "train"):
            tasks[tid] = sp
    rows = scan_rows(Path(runs_root), set(tasks))
    jobs = [(tid, rows.get(tid, []), reg.get(tid) or {}, sp, str(runs_root)) for tid, sp in sorted(tasks.items())]
    allsteps, stats = [], collections.Counter()
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_work, jobs, chunksize=1)
    else:
        res = [_work(j) for j in jobs]
    per_task = {}
    for tid, steps, st in res:
        allsteps += steps
        stats.update(st)
        per_task[tid] = len(steps)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for s in allsteps:
            f.write(json.dumps(s) + "\n")
    for sp in ("test", "train"):
        with open(out.parent / f"steps_{sp}.jsonl", "w") as f:
            for s in allsteps:
                if s["split"] == sp:
                    f.write(json.dumps(s) + "\n")
    counts = collections.Counter((s["split"], s["verb_class"]) for s in allsteps)
    summary = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_s": round(time.time() - t0, 1), "snapshot": SNAP_NAME, "runs": str(runs_root),
               "accepted_list": str(ACCEPTED), "tasks": {sp: sorted(t for t, s in tasks.items() if s == sp) for sp in ("test", "train")},
               "steps_per_task": per_task, "counts": {f"{a}/{b}": c for (a, b), c in sorted(counts.items())},
               "with_ckpt": sum(1 for s in allsteps if s["ckpt"]), "no_ckpt": sum(1 for s in allsteps if not s["ckpt"]),
               "not_step_tasks": {k: v for k, v in sorted(stats.items()) if k.startswith("not_step") or k.startswith("task_")}}
    (out.parent / "index_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


_LOADED = {}
_EXTRA = [False]          # build_extra() switches the plug-in verb classes on for its own build only


def load(path: str | None = None) -> list:
    """The index rows.  A clean checkout has only the committed <name>.jsonl.gz (+ data/index_manifest.json with the sha256 of
    every index file): it is read when the .jsonl is absent."""
    p = str(path or OUT_DEFAULT)
    if p not in _LOADED:
        if not os.path.exists(p) and os.path.exists(p + ".gz"):
            import gzip
            with gzip.open(p + ".gz", "rt") as f:
                _LOADED[p] = [json.loads(x) for x in f if x.strip()]
        else:
            with open(p) as f:
                _LOADED[p] = [json.loads(x) for x in f if x.strip()]
        # 12-10 (amendment AR): the default index also serves the new classes' step tasks (an additive file; ids never collide)
        if path is None and EXTRA_DEFAULT.exists():
            have = {r["id"] for r in _LOADED[p]}
            with open(EXTRA_DEFAULT) as f:
                _LOADED[p] += [r for r in (json.loads(x) for x in f if x.strip()) if r["id"] not in have]
    return _LOADED[p]


def find(step_id: str, path: str | None = None) -> dict | None:
    return next((s for s in load(path) if s["id"] == step_id), None)


RH_TRACES = WH.TRACES


def merge_traces(dst) -> dict:
    """One --trace_dir for the host: the robot_harness traces (the acceptance tasks) + the traces of every sweep run on this freeze
    (a task's scene = its world trace; without it the host builds a different object set and every checkpoint is refused).
    Symlinks only; the first source holding a name wins.  -> {tasks, sources}."""
    dst = Path(dst)
    (dst / "_prepass").mkdir(parents=True, exist_ok=True)
    srcs = [RH_TRACES] + [d / "traces" for d in sorted(RUNS.glob("sweep*")) if (d / "SNAP").is_file()
                           and SNAP_NAME in (d / "SNAP").read_text() and (d / "traces").is_dir()]
    for src in srcs:
        for f in src.iterdir():
            if f.name in ("_prepass", "ids.txt"):
                continue
            if not (dst / f.name).exists():
                (dst / f.name).symlink_to(f)
        if (src / "_prepass").is_dir():
            for f in (src / "_prepass").iterdir():
                if not (dst / "_prepass" / f.name).exists():
                    (dst / "_prepass" / f.name).symlink_to(f)
    tasks = sorted(f.name[len("world_trace_"):-5] for f in dst.glob("world_trace_*.json"))
    (dst / "ids.txt").write_text("\n".join(tasks) + "\n")
    return {"tasks": len(tasks), "sources": [str(x) for x in srcs]}


def ckpt_run_traces(dst, base, tasks: dict) -> dict:
    """Round 2: a --trace_dir where each task in ``tasks`` ({task: run_dir}) takes its world trace (world_trace_,
    rewrite_, run_ and _prepass/run_ entries) from the sweep run whose checkpoints its steps resume from, every other entry
    from ``base`` (e.g. the merge_traces dir).  Reason: a task the merged dir has no trace for (or a trace of another sweep)
    builds a different object set, and every checkpoint of its own run is refused (press had no usable training step).
    Symlinks only; nothing is copied or edited.  -> {task: source run}."""
    dst, base = Path(dst), Path(base)
    (dst / "_prepass").mkdir(parents=True, exist_ok=True)
    names = lambda t: (f"world_trace_{t}.json", f"rewrite_{t}.json", f"run_{t}")  # noqa: E731
    own = {n for t in tasks for n in names(t)}
    done = {}
    for t, run in tasks.items():
        src = Path(run) / "traces"
        if not (src / f"world_trace_{t}.json").is_file():
            raise FileNotFoundError(f"{src} has no world trace of {t}")
        for n in names(t):
            for sub in ("", "_prepass"):
                f = src / sub / n
                if f.exists() and not (dst / sub / n).exists():
                    (dst / sub / n).symlink_to(f)
        done[t] = str(run)
    for sub in ("", "_prepass"):
        if not (base / sub).is_dir():
            continue
        for f in (base / sub).iterdir():
            # never ckpt_runs.json (12-07 round 3: a base that is itself a ckpt_run_traces dir would get its file linked here, and the
            # write below would go THROUGH the link into the base's own file)
            if f.name in ("_prepass", "ids.txt", "ckpt_runs.json") or f.name in own or (dst / sub / f.name).exists():
                continue
            (dst / sub / f.name).symlink_to(f.resolve() if f.is_symlink() else f)
    tasks_all = sorted(f.name[len("world_trace_"):-5] for f in dst.glob("world_trace_*.json"))
    for n in ("ids.txt", "ckpt_runs.json"):
        if (dst / n).is_symlink():
            raise RuntimeError(f"{dst / n} is a symlink: refusing to write through it")
    (dst / "ids.txt").write_text("\n".join(tasks_all) + "\n")
    (dst / "ckpt_runs.json").write_text(json.dumps(done, indent=1))     # host env RUA_CKPT_RUNS=<this file> (step_reset)
    return done


NEW_CLASSES = ("valve", "regulator", "connect", "disconnect", "scrape", "part", "knob",
               # 12-10 (amendment PR): presses resolved by resolve_spec / multi-key presses (their ids were not in step_tasks.jsonl)
               "press",
               "swirl")                          # 12-10 (amendment SW)


def build_extra(runs_root: str = str(RUNS), out_path: str = str(EXTRA_DEFAULT), workers: int = 8, only=None) -> dict:
    """12-10 (amendment AR): the step tasks of the new classes only (plug-in arm verbs; gestures on a moving part that is not a door),
    built with the same rules as build() into a separate file, so step_tasks.jsonl (and every id in it) stays as it is."""
    import tempfile

    _EXTRA[0] = True
    tmp = Path(tempfile.mkdtemp(prefix="rua_index_extra_")) / "all.jsonl"
    s = build(runs_root, str(tmp), workers, only)
    old = {r["id"] for r in load(str(OUT_DEFAULT))} if OUT_DEFAULT.exists() or Path(str(OUT_DEFAULT) + ".gz").exists() else set()
    rows = [r for r in (json.loads(x) for x in open(tmp) if x.strip()) if r["verb_class"] in NEW_CLASSES and r["id"] not in old]
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts = collections.Counter((r["split"], r["verb_class"]) for r in rows)
    return {"rows": len(rows), "counts": {f"{a}/{b}": c for (a, b), c in sorted(counts.items())}, "build_wall_s": s["wall_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--extra", action="store_true", help="build only step_tasks_extra.jsonl (the 12-10 classes)")
    a = ap.parse_args()
    if a.extra:
        print(json.dumps(build_extra(a.runs, str(EXTRA_DEFAULT), a.workers, [t for t in a.tasks.split(",") if t] or None), indent=1))
        return
    s = build(a.runs, a.out, a.workers, [t for t in a.tasks.split(",") if t] or None)
    print(json.dumps({k: s[k] for k in ("wall_s", "counts", "with_ckpt", "no_ckpt", "not_step_tasks")}, indent=1))


if __name__ == "__main__":
    main()
