"""alone.py - how far a policy gets through a whole task ALONE: how many hand verbs in a row it does itself before the first one it does not.

    alone.py EXAM/NAME [EXAM/NAME2 ...] [--json]        the reading of any exam's folder (or a training run's), nothing is written

In a skill exam and in training a helper finishes what the policy failed or was not asked, so "56 % of the verbs done" says nothing of how
long it goes on without help.  Here a chain is counted: hand verbs one after the other, each done by the policy itself, from what its own
verbs left behind.  A chain ends at the first hand verb that
    was asked and not judged done within its turns (why = the judge's code),
    was not asked, because the body is known not to do it, it rests, or its thing is with the helper (why = "not asked: ..."),
    began with something done for it (a near start; why = "near start"),
or where a thing was lost on the way to a station and the helper set it into the hand again (why = "lost on the walk": the walk is the driver's, the grip the policy's).
What is nobody's doing counts neither way: a walk that found no way (put right by the driver), a verb that was done already when it began, a verb the simulator broke at (it is asked again).
After a break the helper puts the verb's finished state into the scene (a counted RESCUE) and the next chain begins there.

evaluate.py --alone N plays it on purpose (its own head says how); result.json "alone" = summary() of these."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))


def judge_row(row):
    """A row of verbs.jsonl -> None (counts neither way) | "" (done by the policy itself) | why the chain ends here."""
    from rua.rl_lab import reward as RW
    if row.get("kind") == "episode":
        return None
    if row.get("verb_class") == "base":
        return "lost on the walk" if row.get("event") == "item_dropped" else None
    v = RW.verb_of(row)
    if row.get("because") == "already there" or v["given"]:
        return None
    if not v["asked"]:
        because = str(row.get("because"))
        return None if because == "start_command" else "not asked: " + (because if not because.isdigit() else "its thing was with the helper")
    vd = row.get("verdict") or {}
    if not v["ok"] and (vd.get("infra") or vd.get("code") == "DIVERGED"):
        return None
    if not v["ok"] and v["gone"]:
        return "the scene lacks its thing"
    if v["start"] != "far":
        return "near start"
    return "" if v["ok"] else str(v["code"] or "SKILL_FAILED")


def walk_through(rows) -> dict:
    """The rows of one simulator in their order -> its chains.  A verb the simulator broke at comes twice: only the try with an outcome counts."""
    chains, at, first = [], {"in_a_row": 0}, None
    own = rescued = put_right = broke = 0
    for r in rows:
        why = judge_row(r)
        put_right += r.get("event") == "walk_failed"
        broke += bool((r.get("verdict") or {}).get("infra") or (r.get("verdict") or {}).get("code") == "DIVERGED")
        if why is None:
            continue
        where = {"n": r.get("n"), "key": r.get("key"), "verb_class": r.get("verb_class")}
        first = first or where
        at.setdefault("from", where)
        if why == "":
            at["in_a_row"] += 1
            own += 1
            continue
        rescued += r.get("verb_class") != "base"
        chains.append({**at, "ended_by": {**where, "why": why}})
        at = {"in_a_row": 0}
    if at["in_a_row"]:
        chains.append({**at, "ended_by": None})                     # the simulator's part of the task was over: it might have gone on
    return {"from": first, "in_a_row": chains[0]["in_a_row"] if chains else 0, "ended_by": chains[0]["ended_by"] if chains else None,
            "own": own, "rescued": rescued, "chains": chains, "walks_put_right": put_right, "simulator_broke": broke}


def of_numbers(xs) -> dict:
    xs = sorted(xs)
    return {"tries": len(xs), "median": statistics.median(xs), "mean": round(statistics.mean(xs), 2), "best": xs[-1], "how_often": dict(sorted(Counter(xs).items()))} if xs else {"tries": 0}


def summary(parts, first_n=None) -> dict:
    """parts: [walk_through(), with "slot"] of one task (or of several) -> the numbers.
    first       hand verbs in a row before the first break, one number a simulator (its start: where its part of the task begins)
    from_verb_1 the same, only of the simulators that began at the task's first hand verb (first_n)
    chains      all chains, also those that begin after a rescue
    from_any    what one may expect from a start drawn evenly over the verbs played: for every one of them the number done in a row from it on, itself included
    own, rescued: hand verbs the policy did itself, hand verbs the helper did; ended_by: what ends the chains, by kind of verb"""
    chains = [c for p in parts for c in p["chains"]]
    every = [n for c in chains for n in range(c["in_a_row"], 0, -1)] + [0] * sum(1 for c in chains if c["ended_by"] and c["ended_by"]["verb_class"] != "base")
    ends, why = Counter(c["ended_by"]["verb_class"] for c in chains if c["ended_by"]), Counter(c["ended_by"]["why"].split(":")[0] for c in chains if c["ended_by"])
    return {"first": of_numbers([p["in_a_row"] for p in parts if p["from"]]), "first_not_ended": sum(1 for p in parts if p["from"] and p["ended_by"] is None),
            **({"from_verb_1": of_numbers([p["in_a_row"] for p in parts if p["from"] and p["from"]["n"] == first_n])} if first_n is not None else {}),
            "chains": of_numbers([c["in_a_row"] for c in chains]), "from_any": of_numbers(every), "hand_verbs": sum(p["own"] + p["rescued"] for p in parts),
            "own": sum(p["own"] for p in parts), "rescued": sum(p["rescued"] for p in parts), "ended_by": dict(ends.most_common()), "why": dict(why.most_common()),
            "walks_put_right": sum(p["walks_put_right"] for p in parts), "simulator_broke": sum(p["simulator_broke"] for p in parts)}


def read(folder) -> dict:
    """{task: [walk_through() + slot]} of an exam's (a run's) folder."""
    from rua.rl_lab import fleet as FL, reward as RW
    R = Path(folder)
    plan, out = FL.read(R / "fleet.json"), {}
    for s, v in sorted((plan.get("slots") or {}).items(), key=lambda kv: int(kv[0])):
        rows = [r for r in RW.read_jsonl(R / "drivers" / f"slot{s}" / "verbs.jsonl") if not r.get("frozen")]
        if rows:
            t = (v.get("driver") or {}).get("task") or (plan.get("driver") or {}).get("task") or FL.TASK
            out.setdefault(t, []).append({"slot": int(s), **walk_through(rows)})
    return out


def first_verb(folder, task):
    """The number of the task's first hand verb in the list this exam went by; None = the list is not known."""
    from rua.rl_lab import fleet as FL
    try:
        return next(v["n"] for v in FL.verb_list(task, FL.verbs_file(task, FL.read(Path(folder) / "fleet.json").get("host_env"))) if v["verb_class"] != "base")
    except (KeyError, OSError, TypeError, StopIteration):
        return None


def line(name, s) -> str:
    f, c, a = s["first"], s["chains"], s["from_any"]
    if not f["tries"]:
        return f"{name[:30]:<30} nothing played"
    one = s.get("from_verb_1") or {"tries": 0}
    return (f"{name[:30]:<30} {f['median']:>6g} {f['mean']:>6.2f} {f['best']:>5} {'-' if not one['tries'] else format(one['mean'], '.1f'):>9} {a['mean']:>9.2f} {c['best']:>8} "
            f"{str(s['own']) + ' + ' + str(s['rescued']):>13}  {', '.join(f'{k} {n}' for k, n in list(s['ended_by'].items())[:6])}")


HEAD = f"{'alone, hand verbs in a row':<30} {'median':>6} {'mean':>6} {'best':>5} {'from no 1':>9} {'from any':>9} {'longest':>8} {'own + rescued':>13}  chains ended by"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="+", help="an exam's folder EVAL/NAME (fleet.json, drivers/)")
    ap.add_argument("--json", action="store_true", help="every chain of every simulator")
    a = ap.parse_args(argv)
    out = {f: read(f) for f in a.folder}
    if a.json:
        print(json.dumps({f: {t: {"summary": summary(p, first_verb(f, t)), "simulators": p} for t, p in d.items()} for f, d in out.items()}, indent=1))
        return 0
    print(HEAD)
    for f, d in out.items():
        if len(d) > 1:
            print(line(Path(f).name + ", all tasks", summary([p for ps in d.values() for p in ps])))
        for t, p in d.items():
            print(line("  " + t if len(d) > 1 else f"{Path(f).name} {t}", summary(p, first_verb(f, t))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
