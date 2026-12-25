"""Re-apply the current verdict rules to rows already written (no simulator): build rows from the saved inventories, settle_joint
rows from their stored measurements, settle body rows from their stored numbers.  The originals are kept as <test>.jsonl.orig.

    python3 -m rua.physcheck.rejudge rua/results/1214_physsweep/dyn/full
    python3 -m rua.physcheck.rejudge --summary OUT.json DIR [DIR ...]      # counts per test / verdict over several sweep dirs
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
from pathlib import Path

from rua.physcheck import verdict as V


def _load(p: Path) -> list:
    return [json.loads(x) for x in p.open()] if p.exists() else []


def _save(p: Path, rows: list) -> None:
    if p.exists() and not Path(str(p) + ".orig").exists():
        shutil.copy(p, str(p) + ".orig")
    with p.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def rejudge(d: Path) -> dict:
    d = Path(d)
    out = {}
    kinds = {r.get("task"): r.get("scene_kind") for r in _load(d / "scenes.jsonl")}
    rows = []
    for inv in sorted((d / "inventory").glob("*.json")):
        rows += V.build_rows(inv.stem, json.loads(inv.read_text()))
    for r in rows:
        if kinds.get(r["scene"]):
            r["scene_kind"] = kinds[r["scene"]]
    if rows or (d / "build.jsonl").exists():
        _save(d / "build.jsonl", rows)
        out["build"] = len(rows)
    src = Path(str(d / "settle.jsonl") + ".orig")
    S = _load(src if src.exists() else d / "settle.jsonl")
    new = []
    for r in S:
        if r.get("test") == "settle_joint":
            res = {"joints": [{"articulation": r["object"].split(":")[0], "joint": r["object"].split(":", 1)[1], "drift": r.get("drift"),
                               "peak_drift": r.get("peak_drift"), "runtime": r.get("runtime"), "q": r.get("q"), "q0": r.get("q0"),
                               "state": r.get("state"), "writers": r.get("writers")}],
                   "seconds": r.get("seconds"), "env_steps": r.get("env_steps"), "substeps": r.get("substeps")}
            x = V.settle_rows(r["scene"], res)[0]
        elif r.get("test") == "settle":
            b = dict(r, body=r["object"])
            res = {"bodies": [b], "seconds": r.get("seconds"), "env_steps": r.get("env_steps"), "substeps": r.get("substeps")}
            judged = "visible surface" in (r.get("why") or "")        # the flat-place filter applied when the row was written
            x = V.settle_rows(r["scene"], res, flat={r.get("container")} if judged else set())[0]
        else:
            x = r
        if r.get("scene_kind") or kinds.get(r.get("scene")):
            x["scene_kind"] = r.get("scene_kind") or kinds.get(r.get("scene"))
        new.append(x)
    if S:
        _save(d / "settle.jsonl", new)
        out["settle"] = len(new)
    return out


def summary(dirs: list) -> dict:
    tests = collections.defaultdict(collections.Counter)
    scenes, wall = 0, 0.0
    for d in dirs:
        d = Path(d)
        for f in sorted(d.glob("*.jsonl")):
            if f.stem in ("scenes", "errors", "compare"):
                continue
            for r in _load(f):
                tests[r.get("test", f.stem)][r.get("verdict")] += 1
        sc = _load(d / "scenes.jsonl")
        scenes += len(sc)
        wall += sum(float(s.get("wall_s") or 0) for s in sc)
    return {"scenes": scenes, "scene_wall_s_total": round(wall, 1), "per_test": {k: dict(v) for k, v in sorted(tests.items())},
            "thresholds": V.THR}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--summary", default="")
    a = ap.parse_args(argv)
    if a.summary:
        s = summary(a.dirs)
        Path(a.summary).write_text(json.dumps(s, indent=1))
        print(json.dumps(s["per_test"]))
        return
    for d in a.dirs:
        print(d, rejudge(Path(d)))


if __name__ == "__main__":
    main()
