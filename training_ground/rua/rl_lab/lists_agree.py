"""lists_agree.py RUN [--records] : do the drivers of a run number their verbs by the plan's own lists?

    python -B rua/rl_lab/lists_agree.py RUN              from RUN/fleet.json alone, before anything runs (start_run.sh asks it; exit 1 = nothing is started)
    python -B rua/rl_lab/lists_agree.py RUN --records    and every row RUN/drivers/*/verbs.jsonl has so far: does its number n belong to its own text?

run3 counted the sensitiser by the list of another room for an hour: the plan, rest.json and the starts go by fleet.verbs_file with the plan's settings, a driver looks the list up in its own process
(rua/host2/labtask/places.py), and nothing compared the two.  Here each task's driver is started by fleet.driver_up itself up to the program (a stand-in takes the command and the environment, nothing runs, nothing is
written in RUN), and a process with exactly that environment is asked for its list.  A run with its own copy (RUN/code) is asked with that copy."""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

RUN = next((Path(x) for x in sys.argv[1:] if not x.startswith("-")), None)
HERE = Path(__file__).resolve().parent
if RUN and (RUN / "code/rua/rl_lab/fleet.py").is_file():       # the run's own copy: which list is the plan's hangs on its start script too, and the repo's may say something else by now
    HERE = (RUN / "code/rua/rl_lab").resolve()
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]
import fleet as FL  # noqa: E402

ASK = "import json, sys; from rua.host2.labtask import places as P; x = P.of_task(sys.argv[1], log=lambda m: print(m, file=sys.stderr)); print(json.dumps(x.verbs if x else None))"


def driver_env(plan, s) -> dict:
    """The environment fleet.driver_up gives the driver of slot s."""
    got = {}

    def popen(cmd, env=None, **_):
        got.update(cmd=cmd, env=env)
        return types.SimpleNamespace(pid=0)

    real = FL.subprocess
    FL.subprocess = types.SimpleNamespace(Popen=popen, DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT)
    try:
        with tempfile.TemporaryDirectory() as t:
            FL.driver_up(Path(t), s, plan["slots"][s], plan)
    finally:
        FL.subprocess = real
    return got["env"]


def drivers_list(plan, s, task) -> list | None:
    p = subprocess.run([FL.PY, "-B", "-c", ASK, task], cwd=str(REPO), env=driver_env(plan, s), capture_output=True, text=True, timeout=300)
    if p.returncode or not p.stdout.strip():
        raise RuntimeError(f"{task}: the driver's process does not say its list: {p.stderr[-400:]}")
    x = json.loads(p.stdout.strip().splitlines()[-1])
    return x if x is None else [tuple(v) for v in x]


def plans_list(plan, task) -> tuple:
    f = Path(FL.verbs_file(task, plan.get("host_env")))
    from rua.host2.labtask import places as PL
    return f.name, PL.Places.of(f).verbs


def task_of(plan, s) -> str:
    return {**(plan.get("driver") or {}), **(plan["slots"][s].get("driver") or {})}.get("task") or FL.TASK


def check(plan) -> dict:
    """{task: "" | what does not agree}"""
    out, seen = {}, set()
    for s in sorted(plan["slots"], key=int):
        task = task_of(plan, s)
        who = (task, json.dumps((plan["slots"][s].get("driver") or {}).get("env") or {}, sort_keys=True))      # a slot may have settings of its own
        if task not in FL.VERBS or who in seen or out.get(task):
            continue
        seen.add(who)
        name, want = plans_list(plan, task)
        have = drivers_list(plan, s, task)
        d = next((i for i, (a, b) in enumerate(zip(want, have or [])) if a != b), min(len(want), len(have or [])))
        out[task] = "" if have == want else f"the plan's {name} has {len(want)} verbs, the driver's list {len(have or [])}; they part at verb {d + 1}"
        far = [(q, k, v) for q, x in plan["slots"].items() if task_of(plan, q) == task for k in ("start_verb", "stop_verb")
               for v in [x.get(k, (x.get("driver") or {}).get(k))] if v and int(v) > len(want) + (k == "stop_verb")]
        if far and not out[task]:
            out[task] = f"slot {far[0][0]}: {far[0][1]} {far[0][2]} is behind the end of the list ({len(want)})"
    return out


def records(run, plan) -> dict:
    """{task: (rows with a number, how many of them carry the number of another verb, the first of these)}"""
    want, out = {}, collections.defaultdict(lambda: [0, 0, None])
    for d in sorted((Path(run) / "drivers").glob("slot*")):
        s = d.name[4:]
        if s not in plan["slots"] or not (d / "verbs.jsonl").is_file() or task_of(plan, s) not in FL.VERBS:
            continue
        task = task_of(plan, s)
        vs = want.setdefault(task, plans_list(plan, task)[1])
        for x in (d / "verbs.jsonl").read_text().splitlines():
            try:
                r = json.loads(x)
            except ValueError:                             # the line that is being written
                continue
            n = r.get("n")
            if not isinstance(n, int) or n <= 0 or not r.get("instruction"):
                continue
            o = out[task]
            o[0] += 1
            if n > len(vs) or vs[n - 1][1] != r["instruction"]:
                o[1] += 1
                o[2] = o[2] or f"slot {s}, round {r.get('round')}, n {n}: {r['instruction']} | the list: {vs[n - 1][1] if n <= len(vs) else 'ends before'}"
    return {k: tuple(v) for k, v in out.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--records", action="store_true")
    a = ap.parse_args(argv)
    plan = json.loads((Path(a.run) / "fleet.json").read_text())
    bad = 0
    for t, why in check(plan).items():
        bad += bool(why)
        print(f"{t}: {why or 'the driver numbers by the plan' + chr(39) + 's list'}")
    if a.records:
        for t, (n, wrong, first) in sorted(records(a.run, plan).items()):
            bad += bool(wrong)
            print(f"{t}: {wrong} of {n} rows carry the number of another verb" + (f"; {first}" if first else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
