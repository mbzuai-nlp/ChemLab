"""Start scenes of the L4/L5 world tasks and their grouping into DISTINCT start scenes (rua/physcheck).

Two parts:
  * ``start_steps()`` (stdlib): every indexed task (rua/isaac/data/step_tasks.jsonl) -> its first step id (the step whose reset holds the
    first physical call = the scene as built, before any robot motion), split, template.  Test-split tasks are listed but never reset.
  * ``python -m rua.physcheck.scenes --chemlab <tree>/chemsim/chemlab --out scenes.json`` (run with the matterix python, NO Isaac): builds
    each task's text world (chemlab Episode, sandbox off, no robot) and writes its scene fingerprint: the instruments of the task's lab,
    the containers (catalog type + start location), the robot's start station.  The scene builder (Matterix scene_builder.WorldSpec) spawns
    exactly these: stations (their furniture and pads) follow from the locations and instruments, so equal fingerprints = the same start
    scene.  ``group()`` then gives the distinct scenes and one representative task each (the first train task).
The Isaac-side inventory (/rua/x/phys/inventory) records the scene as really built; run.py re-groups on that fingerprint and reports any
difference from the offline grouping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "rua" / "isaac" / "data" / "step_tasks.jsonl"


_CACHE = {}


def start_steps(path=DATA) -> dict:
    """Cached _start_steps (the index is 30 MB)."""
    k = str(path)
    if k not in _CACHE:
        _CACHE[k] = _start_steps(path)
    return _CACHE[k]


def _start_steps(path=DATA) -> dict:
    """{task: {first, n, verb_class, split, template, level}} from the step index."""
    out, touched, picks = {}, {}, {}
    with open(path) as f:
        for ln in f:
            r = json.loads(ln)
            if r.get("container"):
                touched.setdefault(r["task"], set()).add(r["container"])
            if r.get("verb_class") == "pick" and r.get("container"):
                pk = picks.setdefault(r["task"], {})
                if r["container"] not in pk or r["n"] < pk[r["container"]]:
                    pk[r["container"]] = r["n"]
            t = out.get(r["task"])
            if t is None or r["n"] < t["n"]:
                out[r["task"]] = {"first": r["id"], "n": r["n"], "verb_class": r["verb_class"], "split": r["split"],
                                  "template": r.get("template"), "level": r.get("level")}
    for t, e in out.items():
        e["touched"] = sorted(touched.get(t, ()))
        e["picks"] = [c for c, _n in sorted((picks.get(t) or {}).items(), key=lambda kv: kv[1])]   # picked containers, first pick first
    return out


def fingerprint(fp: dict) -> str:
    """Stable key of a scene fingerprint {instruments, containers: [[cid, type, loc]], station, touched}.  The scene spawns the
    containers the task's trace touches (WorldSpec spawn set) plus the stations of every location / instrument: 'touched' (the containers
    the task's steps handle, from the step index) stands in for the trace's set, which is not readable offline."""
    key = json.dumps({"i": sorted(fp.get("instruments") or []), "c": sorted(json.dumps(c, sort_keys=True) for c in fp.get("containers") or []),
                      "s": fp.get("station"), "t": sorted(fp.get("touched") or [])}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def group(fps: dict, steps: dict) -> dict:
    """fps {task: fingerprint dict} -> {key: {tasks, representative, n_train, template(s)}} (representative = first train task)."""
    g = {}
    for task in sorted(fps):
        fp = dict(fps[task], touched=(steps.get(task) or {}).get("touched"))
        if fp.get("error"):
            continue
        k = fingerprint(fp)
        e = g.setdefault(k, {"tasks": [], "representative": None, "templates": set(), "instruments": sorted(fp.get("instruments") or []),
                             "n_containers": len(fp.get("containers") or [])})
        e["tasks"].append(task)
        e["templates"].add((steps.get(task) or {}).get("template"))
        if e["representative"] is None and (steps.get(task) or {}).get("split") == "train":
            e["representative"] = task
    for e in g.values():
        e["templates"] = sorted(x for x in e["templates"] if x)
        e["n_train"] = sum(1 for t in e["tasks"] if (steps.get(t) or {}).get("split") == "train")
    return g


def _world_fp(task_id: str) -> dict:
    from chemlab.rl.episode import Episode
    from chemlab.rl.tasks import resolve

    task = resolve(task_id)
    with tempfile.TemporaryDirectory(prefix="physcheck_fp_") as d:
        ep = Episode(task, Path(d) / "run", sandbox=False, intro=(), budget_guard=False, poll_guard=False)
        try:
            ep.start()
            w = ep.lab.backend.world
            inst = sorted(getattr(w.backend, "instruments", {}) or {}) if w is not None else []
            cont = []
            for cid, c in sorted((getattr(w, "containers", {}) or {}).items()):
                cont.append([cid, getattr(c, "type", None) or getattr(c, "catalog", None) or (getattr(c, "info", {}) or {}).get("type"),
                             dict(getattr(c, "location", {}) or {})])
            st = getattr(getattr(w, "robot", None), "station", None)
        finally:
            try:
                ep.close()
            except Exception:  # noqa: BLE001
                pass
    return {"instruments": inst, "containers": cont, "station": st, "lab_instruments": list(task.get("instruments") or [])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chemlab", required=True, help="a chemlab tree (<snapshot>/chemsim/chemlab) whose assets resolve")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="", help="comma list (default: every indexed task)")
    a = ap.parse_args(argv)
    os.environ["CHEMLAB_ROOT"] = a.chemlab
    sys.path.insert(0, a.chemlab)
    steps = start_steps()
    tasks = [t for t in a.tasks.split(",") if t] or sorted(steps)
    out = Path(a.out)
    fps = json.loads(out.read_text()).get("fingerprints", {}) if out.exists() else {}
    for i, t in enumerate(tasks):
        if t in fps and not fps[t].get("error"):
            continue
        try:
            fps[t] = _world_fp(t)
        except Exception as exc:  # noqa: BLE001
            fps[t] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        print(f"[{i + 1}/{len(tasks)}] {t}: {fps[t].get('error') or (len(fps[t]['instruments']), len(fps[t]['containers']))}", flush=True)
        if i % 10 == 0:
            out.write_text(json.dumps({"chemlab": a.chemlab, "fingerprints": fps}, indent=0, default=str))
    g = group(fps, steps)
    out.write_text(json.dumps({"chemlab": a.chemlab, "fingerprints": fps,
                               "groups": {k: dict(v) for k, v in g.items()},
                               "summary": {"tasks": len(fps), "errors": sum(1 for v in fps.values() if v.get("error")),
                                           "distinct_scenes": len(g), "distinct_with_train": sum(1 for v in g.values() if v["n_train"]),
                                           "templates": len({(steps.get(t) or {}).get("template") for t in fps})}}, indent=0, default=str))
    print(json.dumps({"distinct_scenes": len(g), "tasks": len(fps)}))


if __name__ == "__main__":
    main()
