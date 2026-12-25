"""Table of an evaluation: how many tasks passed, per kind of start, with 95 % intervals.

    python eval_report.py RESULTS_DIR                -> every validation episode as one round ("all"; evaluate.sh does this)
    python eval_report.py RESULTS_DIR TRAIN_LOG      -> one row a validation round of a training that validates in between

Kinds of start: dev_l4 = L4 from scratch, dev_l4_half = L4 from the 0.5 expert start, dev_l13 = L1 to L3 (is anything
forgotten?).  Columns: pass@1 (mean over a task's episodes), pass@k (any of them passed), the checker's score, progress,
progress gained since the start, mean grade q, safety events, loops, repeated queries, turns, how episodes ended.  The intervals
are a bootstrap over tasks (a task's episodes are drawn together).  Episodes that broke for a reason of the machine (a hang, a
generation that timed out, an error of the environment) are left out and counted.  Also writes RESULTS_DIR/eval.json and
RESULTS_DIR/eval_failed_checks.json.
"""
import collections
import json
import os
import random
import sys

from train_report import step_ends


def boot(vals, n=4000, seed=0):
    rng = random.Random(seed)
    k = len(vals)
    means = sorted(sum(vals[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def end_reason(e):
    st = e.get("stats") or {}
    s = st.get("stop")
    if s and s != "env":
        return {"turn_cap": "turn cap", "hang_guard": "hang guard", "gen_timeout": "hang guard", "no_tool_call": "no tool call",
                "time_cap": "time cap"}.get(s, "other")
    return {"submit": "submit", "time_budget": "lab-time budget", "turn_cap": "turn cap", "loop": "loop",
            "stall": "stall (training only)"}.get(e.get("done_reason"), "other")


def graded_cols(eps):
    """Episode metrics: mean q, safety-event share, loop terminations, repeat-query share, mean turns."""
    qs = [float((e.get("rb") or {}).get("q")) for e in eps if (e.get("rb") or {}).get("q") is not None]
    cmds = sum(int((e.get("q") or {}).get("cmds") or 0) for e in eps)
    rep = sum(int(((e.get("rb") or {}).get("rep_kinds") or {}).get("ro", (e.get("q") or {}).get("rep", 0)) or 0) for e in eps)
    return {"q_mean": round(sum(qs) / len(qs), 3) if qs else None,
            "safety_share": round(sum(1 for e in eps if (e.get("parts") or {}).get("safety")) / max(1, len(eps)), 3),
            "loop_ends": sum(1 for e in eps if e.get("done_reason") == "loop"),
            "repeat_query_share": round(rep / max(1, cmds), 4),
            "turns_mean": round(sum(int(e.get("env_turns") or 0) for e in eps) / max(1, len(eps)), 1),
            "infra_excluded": 0}


TAGS = (("dev_l4", "scratch"), ("dev_l4_half", "0.5"), ("dev_l13", "L1-L3 forgetting"))


def main(d, log=None):
    """pass@1 (mean over a task's samples) and pass@k (any of them passed), both with 95 % CIs over tasks, per
    start and for the dev_l13 forgetting check; infra episodes (hang guard, generation timeout, env error) are left out."""
    ends = sorted(step_ends(log).items()) if log else []
    rounds = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    infra = collections.Counter()
    for l in open(os.path.join(d, "episodes.jsonl")):
        e = json.loads(l)
        if e.get("tag") not in dict(TAGS):
            continue
        st = next((n for n, t in ends if e.get("t_end", 0) <= t), "running" if log else "all")
        if e.get("infra"):
            infra[(st, e["tag"])] += 1
            continue
        rounds[st][e["tag"]][e["task_id"]].append(e)
    out = {}
    print("| step | start | tasks / eps | pass@1 [95 % CI] | pass@k [95 % CI] | partial | milestone progress | progress gain "
          "| mean q | safety share | loop ends | repeat-query share | turns mean / p50 | infra excl. | end reasons |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for st in sorted(rounds, key=lambda x: (isinstance(x, str), x)):
        for tag, label in TAGS:
            tasks = rounds[st].get(tag)
            if not tasks:
                continue
            eps = [x for v in tasks.values() for x in v]

            def tm(f):
                return [sum(f(x) for x in v) / len(v) for v in tasks.values()]
            cols = {"pass": tm(lambda x: float(bool(x.get("passed")))),
                    "pass_at_k": [float(any(bool(x.get("passed")) for x in v)) for v in tasks.values()],
                    "partial": tm(lambda x: float((x.get("parts") or {}).get("partial") or 0)),
                    "progress": tm(lambda x: float((x.get("parts") or {}).get("progress") or 0)),
                    "progress_gain": tm(lambda x: float((x.get("parts") or {}).get("progress_gain") or 0))}
            res = {k: (round(sum(v) / len(v), 3), [round(c, 3) for c in boot(v, seed=i)]) for i, (k, v) in enumerate(cols.items())}
            reasons = collections.Counter(end_reason(x) for x in eps)
            turns = sorted(x.get("env_turns") or 0 for x in eps)
            k = max(len(v) for v in tasks.values())
            res.update({"tasks": len(tasks), "episodes": len(eps), "k": k, "end_reasons": dict(reasons),
                        "turns_p50": turns[len(turns) // 2], **graded_cols(eps)})
            res["infra_excluded"] = infra[(st, tag)]
            out["%s %s" % (st, tag)] = res
            f = lambda v: "-" if v is None else v
            print("| %s | %s | %d / %d | %.3f [%.3f, %.3f] | %.3f [%.3f, %.3f] (k=%d) | %.3f | %.3f | %.3f | %s | %.3f | %d | %.4f | %.1f / %d | %d | %s |" % (
                st, label, len(tasks), len(eps), res["pass"][0], *res["pass"][1], res["pass_at_k"][0], *res["pass_at_k"][1], k,
                res["partial"][0], res["progress"][0], res["progress_gain"][0], f(res["q_mean"]), res["safety_share"],
                res["loop_ends"], res["repeat_query_share"], res["turns_mean"], res["turns_p50"], res["infra_excluded"],
                ", ".join("%s %d" % kv for kv in reasons.most_common())))
    json.dump(out, open(os.path.join(d, "eval.json"), "w"), indent=1)
    failed_checks_section(d, rounds)


def failed_checks_section(d, rounds, top=8):
    """Per eval round and start, the checks that failed most often among the episodes that submitted (their own
    submit) and did not pass (episodes.jsonl failed_checks; episodes without it are counted
    as 'no record').  Each check counts once per episode.  Also RESULTS_DIR/eval_failed_checks.json."""
    out = {}
    print()
    print("failed checks (episodes that submitted and failed; count = episodes)")
    for st in sorted(rounds, key=lambda x: (isinstance(x, str), x)):
        for tag, label in TAGS:
            tasks = rounds[st].get(tag)
            if not tasks:
                continue
            eps = [x for v in tasks.values() for x in v if end_reason(x) == "submit" and not x.get("passed")]
            rec = [x for x in eps if isinstance(x.get("failed_checks"), list)]
            cnt = collections.Counter()
            for x in rec:
                cnt.update({str(c.get("check")) for c in x["failed_checks"] if isinstance(c, dict)})
            out["%s %s" % (st, tag)] = {"submitted_failed": len(eps), "no_record": len(eps) - len(rec),
                                        "top": cnt.most_common(top)}
            print("  %s | %s | submitted+failed %d (no record %d) | %s" % (
                st, label, len(eps), len(eps) - len(rec),
                "; ".join("%s %d" % kv for kv in cnt.most_common(top)) or "-"))
    json.dump(out, open(os.path.join(d, "eval_failed_checks.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
