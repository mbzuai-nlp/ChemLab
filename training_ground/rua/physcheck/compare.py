"""Before / after comparison of two rua/physcheck output folders (flag off vs on, or pt1213 baseline vs pt1214phys), stdlib.

    python3 -m rua.physcheck.compare BEFORE_DIR[,DIR2] AFTER_DIR[,DIR2] [--out diff.jsonl]

Rows are matched on (test, scene, object, phase / frac); each pair is classed better (fail -> pass), worse (pass -> fail, or a new
fail / error), same, only_before, only_after.  Every 'worse' row is a defect until explained (ENGINEERING.txt section 6).
Prints counts per test and writes every non-'same' pair with both rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TESTS = ("build", "settle", "record", "surface", "joint", "drop", "slot", "cycle", "grip", "errors")
ONCE = ("joint_hold", "joint_nudge", "slot", "cycle_part", "cycle_body")      # tested once per run, in whichever scene came first
RANK = {"pass": 0, "skip": 0, "info": 0, "warn": 1, "fail": 2, "error": 3}


def key(r):
    return (r.get("test"), None if r.get("test") in ONCE else r.get("scene"), r.get("object"), r.get("phase"), r.get("frac"))


def load(dirs):
    """dirs: one folder or several joined by commas (a sweep and its rerun folder); later folders win."""
    out = {}
    for d in str(dirs).split(","):
        out.update(_load(d))
    return out


def scenes(dirs) -> dict:
    """{task: scenes.jsonl row} of the scenes a run measured (no duplicate, no error)."""
    out = {}
    for d in str(dirs).split(","):
        f = Path(d) / "scenes.jsonl"
        if f.exists():
            for ln in f.read_text().splitlines():
                m = json.loads(ln)
                if not m.get("error") and not m.get("duplicate_of"):
                    out[m["task"]] = m
    return out


def missing(before, after) -> dict:
    """Rows one side has and the other does not, per test: {test: {side: {"rows", "scene not measured", "objects": [...]}}}.  A fail that
    has no partner row is listed by name: it is neither repaired nor still there, it was not looked at."""
    b, a, sb, sa = load(before), load(after), scenes(before), scenes(after)
    out = {}
    for side, have, lack, sl in (("missing_after", b, a, sa), ("missing_before", a, b, sb)):
        for k in sorted(set(have) - set(lack), key=str):
            e = out.setdefault(k[0], {}).setdefault(side, {"rows": 0, "scene_not_measured": 0, "fails": []})
            e["rows"] += 1
            if k[1] is not None and k[1] not in sl:
                e["scene_not_measured"] += 1
            if have[k]["verdict"] in ("fail", "error"):
                e["fails"].append([have[k].get("scene"), k[2], k[4]])
    return out


def _load(d):
    out = {}
    for t in TESTS:
        f = Path(d) / f"{t}.jsonl"
        if f.exists():
            with open(f) as fh:
                hold = None
                for ln in fh:
                    r = json.loads(ln)
                    if r.get("test") == "joint_hold":
                        hold = r
                    elif r.get("test") == "joint_nudge" and r.get("frac") is None and hold and hold["object"] == r["object"]:
                        r["frac"] = hold.get("frac")          # older runs: the push row follows its hold row and carries no point
                    k = key(r)
                    if k not in out or RANK[r["verdict"]] >= RANK[out[k]["verdict"]] or k[1] is not None:
                        out[k] = r
    return out


def compare(before, after) -> tuple:
    b, a = load(before), load(after)
    rows, counts = [], {}
    for k in sorted(set(b) | set(a), key=str):
        rb, ra = b.get(k), a.get(k)
        if rb is None:
            cls = "only_after" if ra["verdict"] not in ("fail", "error") else "worse"
        elif ra is None:
            cls = "only_before"
        else:
            d = RANK[ra["verdict"]] - RANK[rb["verdict"]]
            cls = "worse" if d > 0 else ("better" if d < 0 else "same")
        c = counts.setdefault(k[0], {})
        c[cls] = c.get(cls, 0) + 1
        if cls != "same":
            rows.append({"class": cls, "key": list(k), "before": rb, "after": ra})
    return counts, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    counts, rows = compare(a.before, a.after)
    out = Path(a.out or Path(a.after) / "compare.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(json.dumps({"counts": counts, "worse": sum(1 for r in rows if r["class"] == "worse"), "missing": missing(a.before, a.after),
                      "scenes": {"before": len(scenes(a.before)), "after": len(scenes(a.after))}, "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
