"""progress.py - is the policy learning?  The same verbs, tried again and again over the rounds, against themselves.

    progress.py RUN [--split K] [--last N] [--json FILE]

A round's own score goes up and down with the verbs it happened to hold (in run1 S swung between 0.02 and 0.09 with the number of key presses in
the round), so only the same verb of the same task at different times is compared:
  slope   change per 10 rounds inside a verb (every verb has its own level; least squares over all its tries; +- one standard error, verbs as units)
  early / late   mean of the tries before / from round K on (default: the middle of the rounds seen), over the verbs that have both
for R (what the verb is worth: 1 done, else half its progress), best (the furthest gain of phi in the try) and done (share).  Per class, per task,
per task and class.  `sure`: |slope| at least twice its error.
--carry-base BASE.json: one line more, how far the model's own steps carry in the last three rounds, beside the run BASE was made from (carry.py).
--habits [KEEP]: one line more, what the newest policy versions do differently from the start policy (habits.py; KEEP: a file that holds what was read)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reward as R  # noqa: E402
import bodybook as BB  # noqa: E402

WHAT = ("R", "best", "done")


def tries(run, last=None, near=False) -> list:
    """Every try of a hand verb the model was asked for: {task, key, cls, round, R, best, done, turns}; near: also those that began near the goal ("start" says where)."""
    run, out = Path(run), []
    f = run / "fleet.json"
    plan = json.loads(f.read_text()) if f.is_file() else {}
    of = {f"slot{s}": ((v or {}).get("driver") or {}).get("task") for s, v in (plan.get("slots") or {}).items() if isinstance(v, dict)}
    for d in sorted((run / "drivers").glob("*")):
        task = of.get(d.name) or (plan.get("driver") or {}).get("task")
        for row in R.read_jsonl(d / "verbs.jsonl"):
            if row.get("round") is None or not row.get("verb_class") or row.get("kind") == "episode":
                continue
            v = R.verb_of(row)
            if v["asked"] and v["w"] > 0 and not v["infra"] and v["turns"] and (near or v["start"] == "far"):            # (near starts: nearstart.py show)
                out.append({"task": BB.book(task, row.get("body")), "key": v["key"], "n": v["n"], "cls": v["cls"], "round": int(row["round"]), "R": v["R"], "best": max(v["phi"]) - v["phi"][0], "done": v["counts"],
                            "end": v["phi"][-1] - v["phi"][0], "turns": v["turns"], "driver": d.name, **({"start": v["start"]} if near else {})})
    if last and out:
        k = max(t["round"] for t in out)
        out = [t for t in out if t["round"] > k - last]
    return out


def slope(ts, what) -> tuple:
    """(change per 10 rounds within a verb, its standard error with verbs as units, verbs that count)."""
    by = defaultdict(list)
    for t in ts:
        by[(t["task"], t["key"], t["n"])].append((t["round"], t[what]))
    xx, parts = 0.0, []
    for vs in by.values():
        mx, my = sum(x for x, _ in vs) / len(vs), sum(y for _, y in vs) / len(vs)
        a, b = sum((x - mx) ** 2 for x, _ in vs), sum((x - mx) * (y - my) for x, y in vs)
        if a > 0:
            xx += a
            parts.append((a, b))
    if not xx or len(parts) < 2:
        return None, None, len(parts)
    s = sum(b for _, b in parts) / xx
    se = math.sqrt(sum((b - s * a) ** 2 for a, b in parts) * len(parts) / (len(parts) - 1)) / xx
    return round(10 * s, 4), round(10 * se, 4), len(parts)


def pairs(ts, split) -> dict:
    by = defaultdict(lambda: ([], []))
    for t in ts:
        by[(t["task"], t["key"], t["n"])][t["round"] >= split].append(t)
    both = [x for x in by.values() if x[0] and x[1]]
    mean = lambda xs: sum(xs) / len(xs)
    return {"verbs": len(both), "tries": [sum(len(a) for a, _ in both), sum(len(b) for _, b in both)],
            **{w: [round(mean([mean([t[w] for t in x[i]]) for x in both]), 4) for i in (0, 1)] if both else None for w in WHAT}}


def report(run, split=None, last=None) -> dict:
    ts = tries(run, last)
    if not ts:
        return {"tries": 0}
    ks = sorted({t["round"] for t in ts})
    split = split if split is not None else ks[len(ks) // 2]
    groups, many, robots = {"all": ts}, len({t["task"] for t in ts}) > 1, any(BB.body_in(t["task"]) for t in ts)
    for t in ts:
        groups.setdefault(f"class {t['cls']}", []).append(t)
        if many:
            groups.setdefault(f"task {t['task']}", []).append(t)
            groups.setdefault(f"task {t['task']} / {t['cls']}", []).append(t)
        if robots:                                                      # a run with several robots (bodybook.py): each by itself
            groups.setdefault(f"body {BB.body_in(t['task']) or 'own'}", []).append(t)
            groups.setdefault(f"body {BB.body_in(t['task']) or 'own'} / {t['cls']}", []).append(t)
    out = {"rounds": [ks[0], ks[-1]], "split": split, "tries": len(ts), "groups": {}}
    for g, xs in sorted(groups.items()):
        r = {"tries": len(xs), "verbs": len({(t["task"], t["key"], t["n"]) for t in xs}), "now": {w: round(sum(t[w] for t in xs if t["round"] >= ks[-1] - 1) / max(1, sum(t["round"] >= ks[-1] - 1 for t in xs)), 4) for w in WHAT}}
        for w in WHAT:
            s, e, n = slope(xs, w)
            r[w] = {"per_10_rounds": s, "err": e, "repeated": n, "sure": bool(s is not None and e and abs(s) >= 2 * e)}
        r["early_late"] = pairs(xs, split)
        out["groups"][g] = r
    return out


def lines(rep, prefix="") -> list:
    out = []
    for g, r in (rep.get("groups") or {}).items():
        if prefix and not (g == "all" or g.startswith(prefix)):
            continue
        s = lambda w: "-" if r[w]["per_10_rounds"] is None else f"{r[w]['per_10_rounds']:+.3f} +- {r[w]['err']:.3f}{' *' if r[w]['sure'] else ''}"
        p = r["early_late"]
        q = lambda w: "-" if not p[w] else f"{p[w][0]:.3f} -> {p[w][1]:.3f}"
        out.append(f"{g[:52]:52s} tries {r['tries']:5d} verbs {r['verbs']:4d} (repeated {r['R']['repeated']:3d}) | per 10 rounds: R {s('R')}, best {s('best')}, done {s('done')} | early -> late: R {q('R')}, best {q('best')}, done {q('done')}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--split", type=int)
    ap.add_argument("--last", type=int, help="only the last N rounds")
    ap.add_argument("--only", default="", help="groups that begin so, e.g. class")
    ap.add_argument("--json")
    ap.add_argument("--carry-base", help="a file of `carry.py base RUN`")
    ap.add_argument("--habits", nargs="?", const="", metavar="KEEP", help="what the newest versions do differently from the start policy (habits.py)")
    a = ap.parse_args(argv)
    rep = report(a.run, a.split, a.last)
    if a.carry_base:                                                    # 12-23; without it nothing here changes
        import carry
        rep["carry"] = carry.said(a.run, a.carry_base)
    if a.habits is not None:                                            # 12-23; the same
        import habits
        rep["habits"] = habits.said(a.run, a.habits or None)
    if a.json:
        tmp = Path(a.json).with_suffix(".part")
        tmp.write_text(json.dumps(rep, indent=1))
        tmp.replace(a.json)
    print("\n".join(lines(rep, a.only)) or "no tries yet")
    if rep.get("carry"):
        print(rep["carry"])
    if rep.get("habits"):
        print(rep["habits"])


if __name__ == "__main__":
    main()
