"""Table of a training, one row a step: time, memory, rows and tokens, and for the training episodes that ended in that step the
parts of the reward (outcome = 0.5 q + 0.5 pass, process, penalties), the mean grade q, passes, episodes ended from outside,
loops, episodes that broke for a reason of the machine, safety notices, repeated commands, L4 episodes with the progress reward off;
then what the curriculum did (easy tasks retired, earlier starts unlocked, tasks that failed three times in a row).

    python train_report.py RESULTS_DIR TRAIN_LOG [--json OUT]

An episode belongs to the first step that was logged after it ended.
"""
import collections
import datetime
import json
import os
import re
import sys

MEM_KEYS = ("perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb")


def step_ends(log):
    """{step: unix time the trainer logged its metrics}, from the last timestamped line before each 'step:N - '."""
    ends, last = {}, None
    for l in open(log, errors="replace"):
        m = re.search(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+", l)
        if m:
            last = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
        m = re.search(r"step:(\d+) - ", l)
        if m and last is not None and int(m.group(1)) not in ends:
            ends[int(m.group(1))] = last
    return ends


def mean(v):
    return sum(v) / len(v) if v else None


def episode_stats(eps):
    """Parts of the reward and counters of a list of training episodes (episodes.jsonl rows)."""
    c = collections.Counter()
    q, outc, proc, pen = [], [], [], []
    for e in eps:
        rb = e.get("rb") or {}
        if e.get("infra"):
            c["infra"] += 1
            continue
        c["eps"] += 1
        c["passed"] += bool(e.get("passed"))
        c["forced"] += bool(e.get("forced"))
        c["loop"] += e.get("done_reason") == "loop"
        c["stall"] += e.get("done_reason") == "stall"          # --stall-turns
        c["notices"] += int(rb.get("notices") or 0)
        c["eps_with_notice"] += bool(rb.get("notices"))
        for k, v in (rb.get("rep_kinds") or {}).items():
            c["rep_" + k] += int(v)
        c["cmds"] += int((e.get("q") or {}).get("cmds") or 0)
        if e.get("level") == 4:
            c["l4"] += 1
            c["l4_annealed"] += rb.get("w_proc") == 0.0
            if rb.get("q") is not None:
                q.append(float(rb["q"]))
            if rb.get("outcome") is not None:
                outc.append(float(rb["outcome"]))
            if rb.get("process") is not None:
                proc.append(float(rb["process"]))
        if rb.get("penalties") is not None:
            pen.append(float(rb["penalties"]))
    return c, {"q_mean": mean(q), "outcome_mean": mean(outc), "process_mean": mean(proc), "penalties_mean": mean(pen)}


def main(d, log, *rest):
    metrics = {}
    for l in open(os.path.join(d, "metrics.jsonl")):
        r = json.loads(l)
        metrics[r["step"]] = r["data"]
    ends = sorted(step_ends(log).items())
    by_step = collections.defaultdict(list)
    for l in open(os.path.join(d, "episodes.jsonl")):
        e = json.loads(l)
        if not str(e.get("tag", "")).startswith("train"):
            continue
        st = next((n for n, t in ends if e.get("t_end", 0) <= t), None)
        if st is not None:
            by_step[st].append(e)
    rows = {}
    f = lambda v, k=0: ("%.*f" % (k, v)) if isinstance(v, (int, float)) else "-"
    print("| step | step s (gen / update) | mem GB alloc / reserved | rows | tokens M | L4 groups | eps (L4) | passed | q | outcome "
          "| process | penalties | forced | loop | stall | infra | notices (eps) | repeats ro / refused (% of cmds) | annealed L4 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for st in sorted(set(metrics) | set(by_step)):
        m = metrics.get(st, {})
        c, r = episode_stats(by_step.get(st, []))
        row = {"step_s": m.get("timing_s/step"), "gen_s": m.get("timing_s/gen"), "update_s": m.get("timing_s/update_actor"),
               "mem_alloc": m.get(MEM_KEYS[0]), "mem_reserved": m.get(MEM_KEYS[1]),
               "rows": m.get("training/sampler/rows", m.get("actor/real_rows")), "tokens_M": m.get("training/sampler/tokens_M"),
               "l4_groups": m.get("training/sampler/l4_groups"), **dict(c), **r}
        rows[st] = row
        rep = c["rep_ro"] + c["rep_refused"]
        print("| %d | %s (%s / %s) | %s / %s | %s | %s | %s | %d (%d) | %d | %s | %s | %s | %s | %d | %d | %d | %d | %d (%d) | %d / %d (%s) | %d / %d |" % (
            st, f(row["step_s"]), f(row["gen_s"]), f(row["update_s"]), f(row["mem_alloc"], 1), f(row["mem_reserved"], 1),
            f(row["rows"]), f(row["tokens_M"], 2), f(row["l4_groups"]), c["eps"], c["l4"], c["passed"], f(r["q_mean"], 3),
            f(r["outcome_mean"], 3), f(r["process_mean"], 3), f(r["penalties_mean"], 3), c["forced"], c["loop"], c["stall"], c["infra"],
            c["notices"], c["eps_with_notice"], c["rep_ro"], c["rep_refused"], f(100.0 * rep / max(1, c["cmds"]), 1),
            c["l4_annealed"], c["l4"]))
    cl = os.path.join(d, "curriculum.jsonl")
    if os.path.exists(cl):
        ev = collections.Counter()
        for l in open(cl):
            x = json.loads(l)
            ev["groups"] += 1
            ev["retired"] += "retired" in x
            ev["unlocked"] += "unlocked" in x
            ev["all_fail_x3"] += bool(x.get("all_fail_x3"))
        print("\ncurriculum: %d groups recorded, %d L1-L3 tasks retired, %d L4 unlocks, %d all-fail x3 events"
              % (ev["groups"], ev["retired"], ev["unlocked"], ev["all_fail_x3"]))
    if "--json" in rest:
        json.dump(rows, open(rest[rest.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
