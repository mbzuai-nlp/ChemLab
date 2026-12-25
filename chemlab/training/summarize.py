"""Summary of a run folder: episodes.jsonl (env server, one line per episode) + metrics.jsonl (veRL file logger).

    python summarize.py RESULTS_DIR      -> RESULTS_DIR/summary.json and summary.md
"""
import collections
import json
import os
import sys


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def group_stats(rows):
    st = [r.get("stats") or {} for r in rows]
    env_turns = sum(r.get("env_turns") or 0 for r in rows)
    return {
        "n": len(rows),
        "reward": mean([r.get("reward") for r in rows]),
        "pass_rate": mean([1.0 if r.get("passed") else 0.0 for r in rows]),
        "env_turns": mean([r.get("env_turns") for r in rows]),
        "model_tokens": mean([s.get("model_tokens") for s in st]),
        "context_tokens": mean([(s.get("prompt_len") or 0) + (s.get("response_len") or 0) for s in st]),
        "invalid_rate": round(sum(r.get("invalid") or 0 for r in rows) / env_turns, 4) if env_turns else None,
        "no_tool_call_per_ep": mean([s.get("no_tool_calls") for s in st]),
        "submitted": mean([1.0 if r.get("done_reason") == "submit" else 0.0 for r in rows]),
        "forced_submit": mean([1.0 if r.get("forced") else 0.0 for r in rows]),
        "hit_response_cap": mean([1.0 if s.get("hit_response_cap") else 0.0 for s in st]),
        "episode_wall_s": mean([r.get("wall_s") for r in rows]),
        "done_reasons": dict(collections.Counter(r.get("done_reason") for r in rows)),
    }


def main(d):
    eps = [json.loads(l) for l in open(os.path.join(d, "episodes.jsonl"))] if os.path.exists(os.path.join(d, "episodes.jsonl")) else []
    out = {"groups": {}}
    by_tag = collections.defaultdict(list)
    # a train run logs: dev eval (before step 1), training episodes, dev eval (after the last step); split the val tag by phase
    first_train = next((i for i, r in enumerate(eps) if (r.get("tag") or "").startswith("train")), None)
    last_train = max((i for i, r in enumerate(eps) if (r.get("tag") or "").startswith("train")), default=None)
    for i, r in enumerate(eps):
        tag = r.get("tag") or "?"
        if first_train is not None and not tag.startswith("train"):
            tag += "@before" if i < first_train else "@after" if i > last_train else "@during"
        by_tag[tag].append(r)
    for tag, rows in by_tag.items():
        g = {"all": group_stats(rows)}
        for lv in sorted({r.get("level") for r in rows}):
            g["L%s" % lv] = group_stats([r for r in rows if r.get("level") == lv])
        out["groups"][tag] = g
    mp = os.path.join(d, "metrics.jsonl")
    steps = []
    if os.path.exists(mp):
        keep = ("actor/perf/max_memory_allocated_gb", "actor/perf/max_memory_reserved_gb", "actor/perf/cpu_memory_used_gb",
                "timing_s/old_log_prob", "timing_s/ref", "timing_s/update_weights", "timing_s/save_checkpoint", "timing_s/testing",
                "perf/total_num_tokens", "prompt_length/mean","actor/pg_loss", "actor/kl_loss", "actor/grad_norm", "actor/entropy", "critic/score/mean", "critic/rewards/mean",
                "response_length/mean", "num_turns/mean", "timing_s/gen", "timing_s/update_actor", "timing_s/step",
                "perf/throughput", "perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb", "perf/cpu_memory_used_gb")
        for l in open(mp):
            m = json.loads(l)
            data = m.get("data", m)
            row = {"step": m.get("step")}
            row.update({k: data[k] for k in keep if k in data})
            row.update({k: data[k] for k in data if k.startswith("val-") or "filter_groups" in k})
            steps.append(row)
    out["steps"] = steps
    # GRPO groups (rollouts of one task in one batch: consecutive occurrences of a task id, chunks of n) with reward spread
    n = int(os.environ.get("GROUP_N", "0") or 0) or None
    trows = [r for r in eps if (r.get("tag") or "").startswith("train")]
    if trows:
        if n is None:
            cnt = collections.Counter(r["task_id"] for r in trows)
            n = min(cnt.values())
        by_task = collections.defaultdict(list)
        for r in trows:
            by_task[r["task_id"]].append(r)
        groups = []
        for tid, rs in by_task.items():
            for i in range(0, len(rs) - n + 1, n):
                g = rs[i:i + n]
                groups.append((g[0].get("level"), len({round(x.get("reward") or 0, 6) for x in g}) > 1))
        gs = {"group_size": n, "groups": len(groups), "with_signal": sum(1 for _, v in groups if v)}
        for lv in sorted({l for l, _ in groups}):
            sel = [v for l, v in groups if l == lv]
            gs["L%s" % lv] = "%d/%d" % (sum(sel), len(sel))
        out["groups_with_signal"] = gs
        half = len(trows) // 2
        trend = {}
        for name, rs in (("first_half", trows[:half]), ("second_half", trows[half:])):
            trend[name] = {"L%s" % lv: mean([r.get("reward") for r in rs if r.get("level") == lv]) for lv in sorted({r.get("level") for r in trows})}
        out["train_reward_trend"] = trend
        cf = [r for r in trows if (r.get("start_frac") or 0) > 0]
        if cf:
            out["curriculum_starts"] = {"episodes": len(cf), "reward": mean([r.get("reward") for r in cf]),
                                        "pass": mean([1.0 if r.get("passed") else 0.0 for r in cf]),
                                        "fracs": dict(collections.Counter(r.get("start_frac") for r in cf))}
    tr = [r for r in eps if (r.get("tag") or "").startswith("train")]
    gens = [st.get("timing_s/gen") for st in steps if st.get("timing_s/gen")]
    step_s = [st.get("timing_s/step") for st in steps if st.get("timing_s/step")]
    if tr and gens:
        n_steps = len(gens)
        mtok = sum((r.get("stats") or {}).get("model_tokens") or 0 for r in tr)
        out["throughput"] = {"train_episodes": len(tr), "steps": n_steps,
                             "episodes_per_h_rollout_only": round(len(tr) / sum(gens) * 3600),
                             "episodes_per_h_end_to_end": round(len(tr) / sum(step_s) * 3600) if step_s else None,
                             "generated_tokens_per_s_rollout": round(mtok / sum(gens)),
                             "mean_step_s": round(sum(step_s) / len(step_s), 1) if step_s else None,
                             "mean_gen_s": round(sum(gens) / n_steps, 1)}
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)
    lines = ["| tag | group | n | reward | pass | env turns | model tok | ctx tok | invalid/turn | no-call/ep | submitted | forced | wall s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, g in out["groups"].items():
        for k, s in g.items():
            lines.append("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                tag, k, s["n"], s["reward"], s["pass_rate"], s["env_turns"], s["model_tokens"], s["context_tokens"], s["invalid_rate"],
                s["no_tool_call_per_ep"], s["submitted"], s["forced_submit"], s["episode_wall_s"]))
    for k in ("groups_with_signal", "train_reward_trend", "curriculum_starts"):
        if out.get(k):
            lines += ["", "%s: %s" % (k, json.dumps(out[k]))]
    if out.get("throughput"):
        lines += ["", "throughput: " + json.dumps(out["throughput"])]
    if steps:
        lines += ["", "```"] + [json.dumps(s) for s in steps] + ["```"]
    open(os.path.join(d, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main(sys.argv[1])
